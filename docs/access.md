# Access Control, Caller Identity, and Admin CLI

RouteLLM separates **who is calling** (`auth:`), **which upstream credentials
exist** (`credentials:`), and **what each caller may reach and spend**
(`access:`). All three sections are optional; leaving them out keeps the server
in its default unauthenticated mode. When a system `policy:` file is loaded,
`auth`, `access`, `credentials`, and `quota` are pinned to the system config
layer so project or user configs cannot weaken them.

## Caller identity (`auth:`)

`auth:` enables bearer authentication on every route except `/health` and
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
entry sets `principal`, optional `profile`, `allowed_classes`, `kind`
(`user` or `service`), and `groups`. An entry may also opt into trusted-proxy
sub-clients via `client_header` and `clients`, producing `<principal>/<client>`
principals that inherit or override `profile`, `allowed_classes`, and `groups`.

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
  `deny` (default) refuses with `403` (audit reason `oidc:groups_overflow`) and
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
  caller `kind` (`users` and `services` cannot share a name).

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
`free: true` always pass; unpriced endpoints are denied when a ceiling is set.
Across peer groups, `final` ceilings take `min` and non-final ceilings take
`max` when all peer groups constrain the field. Vertical `final` ceilings clamp
lower tiers via `min`.

### Budgets and rate limits (`budget`, `rate_limit`)

- `budget` accepts any combination of `usd`, `requests`, and `tokens` over
  `period: month` (default) or `day`, plus `final: true|false`. Group budgets
  act as shared pools (see [quotas.md](quotas.md#group-pools-and-access-budgets)).
- `rate_limit` sets `rpm` and/or `tpm`, enforced atomically in SQLite across
  worker processes. Across peer groups, non-final limits take `max` and `final`
  limits take `min`; vertical `final` limits clamp via `min`.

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
