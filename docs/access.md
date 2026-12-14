# Access Control, Caller Identity, and Admin CLI

RouteLLM separates **who is calling** (`auth:`), **which upstream credentials
exist** (`credentials:`), and **what each caller may reach and spend**
(`access:`). All three sections are optional; leaving them out keeps the server
in its default unauthenticated mode. When a system `policy:` file is loaded,
`auth`, `access`, `credentials`, and `quota` are pinned to the system config
layer so project or user configs cannot weaken them.

## Start small

One static key is enough to close the server to anonymous callers:

```yaml
# config.yaml
auth:
  keys_file: keys.yaml
```

```yaml
# keys.yaml (mode 0600); digest: printf %s "$KEY" | shasum -a 256
keys:
  - key_sha256: "<sha256 of the key>"
    principal: alice
    kind: user          # required: user | service
```

Every route but `/health` now needs `Authorization: Bearer <key>`. Add the rest as needed, in
this order:

1. More callers: rotatable service keys (`service_keys_db`) or employee OIDC tokens (`oidc`).
2. Upstream credentials callers may or may not use: `credentials:`.
3. Per-group allow/deny, parameters, budgets and rate limits: `access:`.
4. Spend reports and key rotation from the shell: `python -m routellm.admin`.

## Caller identity (`auth:`)

`auth:` enables bearer authentication on every route except `/health`
(which answers liveness to anyone and adds the reload record only for a
known key; see [deploy.md](deploy.md#reloading-the-config)) and
accepts any combination of `keys_file`, `service_keys_db`, and `oidc`:

```yaml
auth:
  keys_file: keys.yaml
  service_keys_db: /var/lib/routellm/service_keys.db
  oidc:
    issuer: https://idp.example.internal/
    audience: routellm-gateway
    jwks_url: https://idp.example.internal/.well-known/jwks.json
    jwks_ttl_s: 3600
    algorithms: [RS256, ES256]
    oid_claim: oid
    fallback_sub: false
    groups_claim: groups
    group_ids:
      "8c9e-eng-uuid": engineering
      "4a1f-sales-uuid": sales
    unmapped_groups: drop         # drop (default when group_ids set) | keep
    user_groups:
      "user-oid-overage": [engineering]
    on_groups_overflow: deny      # deny (403) | fallback (empty groups)
    allowed_classes: [public, internal]
```

### Static keys (`auth.keys_file`)

`keys_file` stores SHA-256 digests (`key_sha256`), never clear-text keys. Each
entry sets `principal`, a mandatory `kind` (`user` or `service`), and optional
`profile`, `allowed_classes`, and `groups`. An entry without `kind` refuses to
load; the message names the entry and its principal. `kind` picks the identity
layer (`access.users` for `user`, `access.services` for `service`); a caller of
unknown kind takes neither. An entry may also opt into trusted-proxy
sub-clients via `client_header` and `clients`, producing `<principal>/<client>`
principals that inherit `kind` and inherit or override `profile`,
`allowed_classes`, and `groups`.

### Rotatable service keys (`auth.service_keys_db`)

`service_keys_db` points to a private (`0600` in a `0700` directory) SQLite WAL
database storing only SHA-256 digests alongside `key_id`, `service`, `profile`,
`allowed_classes`, `status`, timestamps, and `rotated_from`. Keys are verified
in constant time and always resolve with `kind: "service"`. Manage them with
`python -m routellm.admin keys` (below).

### OIDC ID tokens (`auth.oidc`)

OIDC verifies signed JWT ID tokens locally against `jwks_file`, a cached
`jwks_url`, or both (plain `http://` is allowed only for loopback/private/local
hosts). Only asymmetric algorithms (`RS256`, `RS384`, `RS512`, `ES256`,
`ES384`, `ES512`, `PS256`) are accepted; `none` and `HS*` are refused at load.

- **Caller ID (`oid`)**: read from `oid_claim` (default `oid`), falling back to
  `sub` only when `fallback_sub: true`. Resolved principals carry `kind: "user"`
  and `oid`.
- **Group mapping**: raw values in `groups_claim` (default `groups`) map through
  `group_ids`. Unmapped claims drop by default when `group_ids` is non-empty
  (or stay when `unmapped_groups: keep`). Per-user entries in `user_groups` are
  merged in.
- **Group overage (`on_groups_overflow`)**: if a token signals group overflow
  (`hasgroups: true` or `_claim_names` naming `groups_claim`) and the caller's
  `oid` is present in `user_groups`, those mapped groups apply. Otherwise
  `deny` (default) refuses with `403` (error code `auth_groups_overflow`, audit
  reason `auth:groups_overflow`) and
  `fallback` resolves with empty groups (triggering `access.fallback`).

### Composite token routing

When multiple sources are enabled, tokens shaped like a JWT (`eyJ...` with two
dots) go **only** to `oidc` with no fallthrough to static or service keys.
Opaque bearer tokens check `keys_file` first, then `service_keys_db`.

## Selectable provider credentials (`credentials:`)

Top-level `credentials:` declares reusable upstream credential units that name
an environment variable (`api_key_env`), never a clear-text secret:

```yaml
credentials:
  openai/prod:
    provider: openai            # optional when ID has <provider>/<name> prefix
    api_key_env: OPENAI_PROD_KEY
    tags: [team:platform]
    weight: 2
  openai/sandbox:
    api_key_env: OPENAI_SANDBOX_KEY
    api_base: https://sandbox.example.invalid/v1

endpoints:
  gpt4:
    model: openai/gpt-4o
    tags: [cloud]
    credentials: [openai/prod, openai/sandbox]
```

Endpoints attach credentials in one of three ways:

- `credential: <id>` — single credential on the endpoint.
- `credentials: [<id>, ...]` — shorthand expanding into multi-key entries.
- `keys: [{credential: <id>, weight: ..., tags: ...}]` — explicit per-key
  overrides (see [keys-and-groups.md](keys-and-groups.md)).

For every endpoint/key pair, RouteLLM derives canonical `(provider, credential,
aliases, tags)` facts. Multi-key endpoints filter out keys denied by `access:`
before weighted selection and cooldown tracking, and completed calls record
`provider` and `credential` in `spend_ledger`.

## Hierarchical access layers (`access:`)

`access:` resolves a caller's effective policy across three vertical tiers:

```text
1. default  ──▶  2. groups (peer merge) OR fallback  ──▶  3. user OR service
```

- **Tier 1 (`default`)**: baseline applied to every caller.
- **Tier 2 (`groups` or `fallback`)**: all configured `groups` the caller
  belongs to merge horizontally as peers. If the caller matches no configured
  group, `fallback` applies instead.
- **Tier 3 (`user` or `service`)**: identity-specific overrides matched by
  caller `kind` (`users` and `services` cannot share a name). A caller is
  matched against `users` only when its kind is `user`, against `services` only
  when it is `service`.

```yaml
access:
  group_order: [security, engineering, interns]
  default:
    deny:
      providers: ["*"]
      price_over: {input: 15.0, output: 60.0}
    params: {temperature: 0.2}
    final: [deny.price_over]
  fallback:
    allow: {providers: [ollama], models: [local_weak]}
    budget: {usd: 5, period: month}
  groups:
    engineering:
      allow: {providers: [openai, anthropic], credentials: [openai/prod]}
      params: {max_tokens: 4096}
      budget: {usd: 500, period: month, final: true}
      rate_limit: {rpm: 120, tpm: 200000}
    interns:
      deny: {credentials: [openai/prod]}
      allow: {credentials: [openai/sandbox]}
      params: {max_tokens: 1024}
  users:
    alice:
      budget: {usd: 50, requests: 1000, period: month}
  services:
    ocr-worker:
      allow: {providers: [ollama], models: [local_ocr]}
      rate_limit: {rpm: 300, final: true}
```

### Rule dimensions and allow-wins merge

Each layer supports `allow:` and `deny:` across four dimensions: `providers`,
`credentials`, `models` (matches addressed tier/model, endpoint name, and
underlying model ID), and `classes`. Wildcard `"*"` matches all values in that
dimension.

- **Horizontal peer merge (multiple groups)**: `allow` beats non-final `deny`
  (allow-wins across peer groups). A `final` deny beats any peer allow.
- **Vertical merge (`default` -> `groups|fallback` -> `user|service`)**: lower
  tiers override upper tiers unless the upper tier locked that path with
  `final`.

### Locking rules with `final`

A layer locks fields with `final: true` (locks every populated field in that
layer), a list of paths (`final: [deny.providers, deny.price_over, params.seed,
budget]`), or inline `budget.final: true` / `rate_limit.final: true`. Valid
`final` paths are `allow.<dim>`, `deny.<dim>`, `deny.price_over`, `params`,
`params.<key>`, `budget`, and `rate_limit`.

A single list entry locks itself with the mapping form `{id: <name>, final:
true}`, mixed freely with plain names. Only that entry is locked; its siblings
stay overridable by lower layers and peer groups:

```yaml
access:
  default:
    deny:
      credentials:
        - {id: openrouter/evals, final: true}   # no lower layer can re-allow it
        - openrouter/other                      # a group may still allow this one
  groups:
    engineering:
      allow: {credentials: [openrouter/evals, openrouter/other]}
```

Here `engineering` reaches `openrouter/other` but never `openrouter/evals`. A
final entry in `deny` beats every lower or peer `allow` of that name; a final
entry in `allow` survives every lower `deny` of it. `final: false` is the same
as a plain name. Entry `final` works beside path-level `final`; a dimension
locked by path locks all its entries. Deny lists accumulate across layers: a
lower layer's `deny` adds to the upper one, it does not replace it.

### `group_order` and `params`

`params` injects default request parameters. Standard OpenAI chat parameters
(`temperature`, `max_tokens`, `max_completion_tokens`, `top_p`, `seed`, `stop`,
`top_k`, `reasoning_effort`, etc.) apply at the top level; any other key merges
into `extra_body`.

- Client-supplied values win unless the parameter is locked `final`.
- Across multiple peer groups, `group_order` breaks ties (first listed wins,
  falling back to YAML declaration order); any `final` parameter beats
  non-final peers.

### Price ceilings (`deny.price_over`)

`deny.price_over` caps endpoint unit pricing across `input`, `output`, `total`,
`per_image`, `per_second`, `per_1m_chars`, and `per_page`. Endpoints marked
`free: true` always pass; unpriced endpoints are denied when a ceiling is set
(fail-closed).
Across peer groups, `final` ceilings take `min` and non-final ceilings take
`max` when all peer groups constrain the field. Vertical `final` ceilings clamp
lower tiers via `min`.

### Budgets and rate limits (`budget`, `rate_limit`)

- `budget` accepts any combination of `usd`, `requests`, and `tokens` over
  `period: month` (default) or `day`, plus `final: true|false`. Group budgets
  act as shared pools (see [quotas.md](quotas.md#group-pools-and-access-budgets)).
- **`usd` needs a price.** A budget with `usd` and no `requests` cannot count a
  request the gateway cannot price. Under such a budget (the caller's own, or
  any group pool it belongs to) an endpoint with no `price`, no catalog price,
  and no `free: true` is refused: `403`, reason `access:budget_unpriced`, and a
  tier skips such leaves like a price ceiling does. A request already recorded
  with no usage (an upstream that reported none) makes the next admission
  `429` (`quota_budget` or `quota_group_budget`) for the rest of the period,
  unless `on_missing_usage` says otherwise (below).
  Add `requests` to the same budget and unpriced traffic counts against it
  instead (see [quotas.md](quotas.md#unpriced-endpoints-and-the-cache)).
- `rate_limit` sets `rpm` and/or `tpm`, enforced atomically in SQLite across
  worker processes. Across peer groups, non-final limits take `max` and `final`
  limits take `min`; vertical `final` limits clamp via `min`.

### Missing usage (`on_missing_usage`, `usage_estimator`)

An answer from a priced endpoint can carry no usage (a stream whose upstream
ignores `stream_options`, a server that omits the object; litellm's zero fill
on an answer with text counts as missing). `access.on_missing_usage` says what
the gateway does:

```yaml
access:
  on_missing_usage: estimate     # estimate (default) | block | allow
  usage_estimator:               # default for every endpoint
    type: tiktoken               # tiktoken (default) | hf | provider_api | chars
    encoding: o200k_base         # tiktoken only; o200k_base (default) | cl100k_base
```

- `estimate`: count the tokens locally and charge price x estimated tokens.
- `block`: record the request as unpriced; a `usd`-only budget refuses the
  caller's next request until the period ends.
- `allow`: count the request, charge nothing, mark nothing unpriced.

A `free: true` endpoint is always 0 and never triggers any of this. An endpoint
with no price at all is unchanged: refused up front under a `usd`-only budget.
Partial usage (one side missing) estimates only the missing side under
`estimate`, and keeps what was reported otherwise. Without an `access:` section
nothing changes.

An endpoint overrides the estimator with the same shape, or a bare type name:

```yaml
endpoints:
  local_llm:
    model: openai/local
    usage_estimator: {type: hf, tokenizer: /models/local/tokenizer.json}
  cheap:
    model: openai/cheap
    usage_estimator: chars
```

| `type` | Counts with | Keys |
|---|---|---|
| `tiktoken` | OpenAI BPE. The `o200k_base` and `cl100k_base` files ship in the package (`routellm/data/tiktoken`, source and sha256 in its `NOTICE`); no network, no cache directory | `encoding` |
| `hf` | Hugging Face `tokenizers` from a local file; startup refuses a missing or unreadable path (relative to the config file) | `tokenizer` (required) |
| `provider_api` | Anthropic `POST /v1/messages/count_tokens` for the prompt, with the endpoint's own credential and `api_base`, sent as the request's own shape (`system`, role-preserving `messages`, `tools`; media left out); the answer is counted locally. Any other provider stops startup. The request is charged at once with the local estimate; a background worker (bounded queue, full means dropped and logged) then asks the provider and, when the count differs, adds a correction (token and cost delta, may be negative, no extra request, same principal, endpoint, pools and period; the ledger's `estimators` then list `provider_api`). A failure or `timeout_ms` (default 2000) leaves the local estimate, logged once per endpoint | `encoding` (the local fallback), `timeout_ms` |
| `chars` | `ceil(len(text) / 4)`; also the fallback when a tokenizer raises at runtime, logged once | none |

Input tokens come from the request's text parts (images and audio count for
nothing; `provider_api` sends the request's text structure, see below), output tokens from the
answer's text, a stream's text accumulated as it passes. A media route with a
unit price keeps it; one without text output is charged for its input only.
The `provider_api` call never runs on the request path. Media routes keep the local estimate.
It also sends the endpoint's `extra.extra_headers` (for example `anthropic-workspace-id`, which a
key not scoped to a workspace needs); they never replace the credential or the protocol headers.

The spend ledger and the `usage` counters record `estimated` (a count of
requests) and, on the ledger, `estimator` (the name actually used). `report`
shows an `ESTIMATED` column.

## Startup checks

Names that look like configuration but match nothing are caught at startup, so
a typo never leaves a policy silently absent. Two refuse startup; one warns:

- **Top-level sections (refused).** Every top-level key must be a section the
  server or registry reads (`endpoints`, `tiers`, `access`, `auth`, `quota`, ...)
  or the name of a registered router, whose mapping is that router's own
  settings (`mf:`, an extension's entry-point name). Anything else (`acces:`) is
  refused, naming the key, its file, and the nearest known section.
- **`group_order` (refused).** Every entry must be a key of `access.groups`.
- **Group membership (warned).** With `access:` on, a group named by a static key
  (or one of its `clients`), by `auth.oidc.group_ids` (the mapped names) or by
  `auth.oidc.user_groups` that is not a key of `access.groups` does not refuse
  startup. Startup logs one warning per undefined name, giving where it is
  referenced. At request time an undefined name is ignored: a caller whose
  groups match no defined layer resolves as a caller with no group
  (`default` -> `fallback` -> `users|services.<id>`), and a caller with some
  defined and some undefined groups uses only the defined ones. An empty layer
  (`groups: {support: {}}`) declares a group that only carries membership
  (reports, pools). Without `access:` group names are not checked.

## Class ceiling dominance

Data-class governance (`policy.yaml`, `ClassPolicy`) **always dominates**
`access:`. Reach (`local`, `vpn`, `cloud`), jurisdiction (`jur`), and `vault`
refusals are enforced independently and can never be widened by any `access:`
layer, even with `final` allow rules. An `access:` rule can only narrow what
the caller's class policy already permits.

## Non-chat routes

Access layers, caller identity, class ceilings, budgets, rate limits, and
`spend_ledger` attribution apply consistently beyond `/v1/chat/completions`:

- **Embeddings**: `/v1/embeddings` and native embedding dialects (Cohere,
  Gemini, Ollama) enforce caller auth, `access:` rules, and quota/spend
  charging.
- **Comparison**: `/v1/compare` checks every target candidate against `access:`
  and records per-model spend rows in `spend_ledger`.
- **Media and non-chat endpoints**: image, audio/transcription, speech, and
  OCR/document routes apply the same caller identity, class ceiling, access
  gating (including `per_image`, `per_second`, `per_1m_chars`, and `per_page`
  price ceilings), and budget/ledger tracking.
- **Decision path header (`x-routellm-path`)**: every routed HTTP response —
  `/v1/chat/completions` (both JSON and `stream=true` SSE), `/v1/embeddings`,
  non-chat media/OCR routes (including `text`/`srt`/`vtt` transcriptions and
  binary `/v1/audio/speech`), and native dialects — returns the compact JSON
  decision path in the `x-routellm-path` response header. Refused requests omit
  it.

## Gateway admin CLI (`python -m routellm.admin`)

Manage rotatable service keys and inspect spend/budget reports from the command
line. Shared flags work **before or after** any subcommand:

| Flag | Purpose |
|------|---------|
| `--config <path>` | Explicit config file (highest precedence layer) |
| `--no-user-config` | Skip the user (XDG) config layer |
| `--keys-db <path>` | Override `auth.service_keys_db` |
| `--quota-db <path>` | Override `quota.path` |
| `--format table\|json` | Output format (default `table`) |

Exit code is `0` on success and `1` on invalid/missing config, missing DB,
invalid duration/period, or unmatched target (errors go to `stderr`). Only
`keys issue` creates a missing DB (private `0600` in a `0700` directory);
`keys list`, `keys rotate`, `keys revoke`, and `report` never create absent
files.

### Service key commands (`keys`)

```sh
# Issue a new key (token is printed ONCE; only its SHA-256 digest is stored)
python -m routellm.admin keys issue ocr-worker \
  --allowed-class public --allowed-class internal \
  --profile batch --expires-in 30d

# Rotate immediately by key_id, or by service with a grace window (seconds or s/m/h/d)
python -m routellm.admin keys rotate sk_0123456789ab
python -m routellm.admin keys rotate ocr-worker --grace 15m

# Revoke one key_id or every active key of a service (exits 1 if 0 matched)
python -m routellm.admin keys revoke ocr-worker

# List key metadata (never prints raw tokens or SHA-256 digests)
python -m routellm.admin keys list --service ocr-worker --include-revoked --format json
```

### Spend and budget reports (`report`)

```sh
# Per-user spend with attached access:/policy: budgets (default: current UTC month)
python -m routellm.admin report --period 2026-05 --by user

# Per-group pool spend, utilization %, and final cap flag
python -m routellm.admin report --period 2026-05 --by group --group engineering

# Spend aggregated by upstream provider or provider credential
python -m routellm.admin report --period 2026-05 --by provider --group engineering
python -m routellm.admin report --period 2026-05 --by credential --principal alice --format json
```

Reports sort deterministically by `cost_usd` descending, then key ascending.
When a config is loaded, `--by user` and `--by group` include configured
budgeted principals and group pools with zero spend for the requested period
granularity (`YYYY-MM` for monthly budgets, `YYYY-MM-DD` for daily budgets).

---

**Next:** [quotas.md](quotas.md) for how budgets and rate limits refuse and charge;
[redact.md](redact.md) for data that must not leave the host. · [Docs index](README.md)
