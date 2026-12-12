# Request fallbacks

A request may name its own fallbacks: tiers or endpoints to try, in
order, when the routed choice cannot serve. They come after everything
the gateway already does by itself, and every one is held to the same
checks as a routed candidate. Off unless the caller's principal is
allowed to use them.

## Sending them

Either of, the same pair as the session id and the data class:

- header `X-RouteLLM-Fallbacks: backup, local-small`;
- body `metadata.fallbacks`: a list (`["backup", "local-small"]`) or the
  same comma-separated string.

With the OpenAI SDKs the body form goes through `extra_body`:

```python
client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "hi"}],
    extra_body={"metadata": {"fallbacks": ["backup", "local-small"]}},
)
```

or the header through `extra_headers={"X-RouteLLM-Fallbacks": "backup"}`.
Header and field both present with different lists is a `400`. Neither
is forwarded upstream.

Each name is a configured tier, endpoint or group. A provider model name
(`openai/gpt-4o`) is never accepted. At most 4 names, none twice.

## Order of trying

1. The routed pick and the gateway's own fallbacks for it, exactly as
   without request fallbacks: the pick's keys, its group or pool
   members, then the sibling side of the decision with its own.
2. Then each request fallback in order, with its own keys, group
   members, pool members and sibling, as if it had been routed to.

A request fallback follows the gateway's sibling, never replaces it. A
tier named as a fallback is entered and walked like any tier: each
level's router runs on the original prompt, its sides are checked for
the request's needs first, and the walk lands on one endpoint whose
sibling comes next. The walk happens only when the fallback is reached,
so a request the routed pick serves pays for no extra router call.
Traffic rules, middleware and the session's binding are not consulted
for a fallback: the caller named it. An endpoint already tried earlier
in the walk is not called again.

A stream can be taken over by a request fallback only before its first
chunk, as by any fallback; after it, a failure ends the stream with an
`error` event and nothing else is called.

## Checks

Settled before any router or upstream call, in this order:

| Check | Refusal |
|---|---|
| The caller's policy principal allows request fallbacks, and lists this name when it gives a list | `403` |
| At most 4 names; none empty, longer than 128 characters or repeated; each a configured tier, endpoint or group | `400`, naming the entry |
| Once the request's class is final: a tier must be an entry tier of the class and allowed by the selected routing policy; an endpoint (or every member of a group) must be reachable by the class, pass the routing policy's tag denials and the egress gates | `403`, naming the fallback and the reason |

A refusal refuses the whole request: nothing is called, the routed pick
included. A request never runs part-way and then meets a fallback it was
never allowed to name. The audit reason is `fallback_denied` (403) or
`fallback_invalid` (400).

What is only unavailable at the time is skipped and recorded on the
walk, as for a routed candidate: a cooling endpoint or key, an open
breaker, a saturated `max_concurrency`, the time-to-first-token cutoff,
or a capability this request needs (`outcome: unfit` with its `reason`).
When nothing serves, the request ends as any exhausted walk does (`503`
cooling or saturated, else the last upstream error).

## Permission

Per principal in the policy file:

```yaml
principals:
  batch:
    classes: [public]
    fallbacks: true              # any configured tier or endpoint
  web:
    classes: [public]
    fallbacks: [backup, small]   # only these
  analyst:
    classes: [public]            # fallbacks: false, the default
```

`false` (the default) refuses any request that names fallbacks, with
`403`; the list is never silently ignored. A name in the list that is not
a configured tier, endpoint or group stops startup. With no policy
loaded, or with auth off (no principal), no request may name fallbacks.

## What is recorded

- Decision path: the routed path, then the entries of the fallback that
  served; the first of these carries `request_fallback: <name>`. The
  `x-routellm-path` response header carries the same list. An
  endpoint fallback is one entry `{tier: null, request_fallback, picked}`.
  `fallback_from` still names a sibling that served inside the fallback.
- Walk: every entry of a fallback's stretch carries `request_fallback`.
- Audit event: `routing.request_fallback` and the walk's
  `request_fallback` and `reason` fields.
- Trace: `routellm.request_fallback` on the request span and on each
  attempt span of a fallback.
- Metrics: `routellm_request_fallbacks_total{outcome}`, `served` when one
  answered, `tried` when the walk reached them and none did.

## With other features

- **Session affinity**: a session never binds to a request fallback; its
  binding stays as it was. The fallback answered this request only.
- **Response cache**: the lookup is the routed pick's, as before; an
  answer from a fallback is stored under the endpoint that served, as
  for the sibling. A cache hit serves without reaching any fallback, but
  the list is still checked first.
- **Quotas and cost**: the request is admitted once, before routing, and
  charged at the price of the endpoint that served.
- **Canary**: never applied to a fallback's stretch.

---

**Next:** [traffic.md](traffic.md) for rule-based pairs and canary; [sessions.md](sessions.md)
for sticky multi-turn routing. · [Docs index](README.md)
