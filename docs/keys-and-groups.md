# Several keys per endpoint, and weighted endpoint groups

Two config shapes spread load and rate-limit headroom across more than
one credential or more than one endpoint. Both are off unless written.

- `keys:` on an endpoint: several credentials (optionally several bases)
  behind **one** endpoint. Use it when the accounts are interchangeable
  and the endpoint should stay one thing to route, price and report on.
- `groups:` at the top level: a weighted set of **sibling endpoints**
  usable as a tier side. Use it when each target should keep its own
  identity (its own model, price, tags, metrics, cost).

They combine: a group member may itself list `keys:`.

## Keys on an endpoint

```yaml
endpoints:
  cloud:
    model: openai/gpt-4o
    tags: [cloud]
    keys:
      - {api_key_env: OPENAI_KEY_A, weight: 3}
      - {api_key_env: OPENAI_KEY_B}              # weight defaults to 1
      - {name: azure, api_key_env: AZURE_KEY, api_base: https://example.invalid/v1}
      - {credential: openai/prod}                # a unit from top-level `credentials:`
```

Shorthand when every key is a named credential (see [access.md](access.md)):

```yaml
endpoints:
  cloud:
    model: openai/gpt-4o
    tags: [cloud]
    credentials: [openai/prod, openai/sandbox]   # expands to keys: [{credential: ...}, ...]
```

Each entry takes exactly these fields; anything else fails the load:

| Field | Meaning |
|-------|---------|
| `api_key_env` | Name of the environment variable holding the key, read at call time. One of `api_key_env` or `credential` is required. |
| `credential` | ID of a unit under top-level `credentials:`; its `api_key_env`, `api_base`, provider and tags apply. |
| `name` | What the key is called wherever it is recorded. Defaults to `api_key_env`, or a sanitized form of the credential ID (neither is a secret). `[A-Za-z0-9_]+`, unique within the endpoint. |
| `weight` | Positive number, default 1: the key's share of the first pick. |
| `api_base` | Base URL for calls made with this key; the endpoint's otherwise. |
| `provider`, `tags` | Facts `access:` rules match on (`allow.providers`, `allow.credentials`); keys an `access:` rule denies are dropped before the draw. |

Rules checked at load:

- `keys`, `credentials`, `credential` and a top-level `api_key_env` on the same endpoint are
  mutually exclusive; the error names both. List every credential one way.
- The list may not be empty, and names may not repeat.
- A per-key `api_base` is held to the same rules as the endpoint's:
  - On an endpoint tagged `local`, every key's base (its own, else the
    endpoint's) must exist and name a loopback, private, link-local,
    `.local`, `.internal` or `.localhost` host, unless the endpoint sets
    `allow_public_base: true`.
  - On a `pay: true` endpoint a per-key `api_base` is refused. The x402
    payment scope and the per-base `max_payment` caps are keyed on the
    endpoint's one base URL; a second base would be outside that scope.
    The keys of a payable endpoint share its `api_base`.
  - Egress gates and class policy judge the endpoint (its tags and
    model), so they apply to every key unchanged.

### Which key a call uses

The endpoint is still one routing identity: tiers, selectors,
capabilities, price, tags, policy checks, the cost ledger and metrics
labels all use the endpoint name. Only the call itself changes.

When the fallback walk reaches the endpoint, its keys are ordered for
this request (`target_walk.key_order`):

1. Keys usable now (not cooling, breaker not open) first: one drawn at
   random by weight, then the others in the order written.
2. Keys that are cooling or behind an open breaker last, in the order
   written, so the walk still records them.

A session bound by session affinity (below) puts its bound key first
instead of drawing, when that key is usable.

What happens after a call fails depends on its failure class
(see [resilience.md](resilience.md)):

| Class | What happens |
|-------|--------------|
| `rate_limit` | With `resilience.rate_limit_cooldown` on, that **key** cools (until the reset the upstream stated, else the default) and the next key of the same endpoint is tried. With cooldown off, the 429 is retried in place as `retry_on_codes` says, then the next key is tried. |
| `credential`, `quota`, `model_access` | Not retried; the key is skipped for the rest of this request and the next key is tried. Nothing is remembered for the next request. |
| `transient`, `timeout`, anything else | Retried on the **same key** as before; once it gives up, the walk leaves the endpoint (pool, then sibling), as it would for an endpoint without keys. |

Cooldown and the circuit breaker are tracked per (endpoint, key). The
endpoint counts as cooling only when **every** key is cooling; then a
request whose candidates all cool gets 503 with a `Retry-After` taken
from the soonest key. One cooling key never makes the endpoint cool.

An endpoint with a single entry under `keys:` behaves as one with
`api_key_env`: its one key cooling is the endpoint cooling.

Calls made outside the fallback walk (the decision step, the embedding
endpoint, the intent detector, hosted routers, comparison shadows) pick
a key by weight without regard to cooldown.

## Groups of endpoints

```yaml
groups:
  cloud_pool:
    members: {cloud_a: 3, cloud_b: 1}     # endpoint name -> weight

tiers:
  default: {strong: cloud_pool, weak: local}
```

Rules checked at load:

- `members` maps endpoint names to positive weights; it may not be
  empty; unknown fields fail the load.
- A group name matches `[A-Za-z0-9_]+` and shares the namespace of
  endpoints and tiers: a collision is a load error.
- Members must be configured endpoints: not tiers, not other groups.
- A group may appear wherever an endpoint name may as a **tier side**.
  It is not a request model, a flat `--strong-model`/`--weak-model`
  pair, a traffic-rule pair or a comparison target.

### Which member a request uses

When routing lands on a group side (`target_walk.group_order`):

1. Members that cannot serve this request are dropped first: each one is
   checked on its own by the same check every candidate passes (data
   class reach and jurisdiction, egress gates, routing-policy deny tags,
   capabilities). A member the request's class may not use is never
   tried.
2. Among the rest that are not cooling, one is drawn at random by
   weight. That is the pick.
3. The other servable members follow in the order written, then the
   cooling ones, all before the walk moves to the other side.

A group on the sibling side is walked the same way when the pick fails.
The group side as a whole can serve a request when any member can.

Each member keeps its own identity for cost, metrics, cooldown, breaker
and audit. The path records the group as well.

### Startup checks

Every check that walks the endpoints a tier can reach treats a group as
its members:

- class-to-tier reachability under a `policy:` (a member outside a
  class's reach or jurisdiction fails startup, naming the group);
- egress-gate and routing-policy judgement of a tier;
- the strict registry (a group side is a declared name; it is never
  resolved as a raw model);
- the capability index behind tier capabilities, `GET /v1/models` and
  the `--capabilities` matrix (a group's capabilities are the union of
  its members');
- the local-only tier rule for transcription, video and comparison
  shadows;
- session-affinity reach.

## What is recorded

Names only. A key's **value** never appears in a response, the decision
path, the audit file, logs, metrics or traces.

| Where | Keys | Groups |
|-------|------|--------|
| Decision path, last entry | `key`: the key that answered | `group` (pick side), `fallback_group` (sibling side) |
| Each `walk` entry | `key` | `group` |
| Audit event, `routing` | `key`, and `key` on each `walk` step | `group`, `fallback_group`, and `group` on each `walk` step |
| Trace attempt span | `routellm.key` | `routellm.group` |
| Trace request span | `routellm.key` | `routellm.group` |
| Metrics | endpoint label only; `routellm_endpoint_cooling` is 1 only when every key cools; the breaker gauge shows the most usable key's state | each member under its own endpoint label |

## Session affinity

A session bound to an endpoint that lists several keys is also bound to
the key that served it, since provider prompt caches are per account.
The next turn tries that key first; when it is cooling or behind an open
breaker, the key is drawn as usual. A session bound to a group member is
steered back to that member.

## Limits

- State is per process: cooldowns, breakers and session bindings are
  not shared between workers and are lost on restart (see [state.md](state.md)).
- The draw is independent per request; there is no round-robin or
  smoothing across requests.
- The cost baseline (what the strong side would have cost) is not
  computed when the strong side is a group.

## Relation to the Python `LoadBalancer`

`routellm.traffic.LoadBalancer` (weighted or round-robin targets,
reachable only through `Controller(traffic_manager=...)`) is unchanged.
A balancer registered under an endpoint's name still overrides that
endpoint's model, base and key, and carries no cooldown or breaker of
its own per target. `keys:` and `groups:` are the config-file way to do
the same and are aware of cooldown, breakers, class checks and audit;
do not register a balancer under an endpoint that also lists `keys:`.

---

**Next:** [traffic.md](traffic.md) to route by rule or canary; [sessions.md](sessions.md) to keep
a conversation on one key or member. · [Docs index](README.md)
