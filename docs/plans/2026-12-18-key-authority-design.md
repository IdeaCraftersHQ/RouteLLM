# Key authority: app keys issued, approved and revoked by the gateway

Status: built; option D decided (section 3). Base: `next` at `3cf246b`. Reference: [app-keys.md](../app-keys.md).

**Goal.** The gateway is the one authority for application keys: who owns
a key, which models it reaches, when it expires, who approved what. A
self-service front end (an intranet page, a CLI) calls an admin API with
the signed-in employee's OIDC token. The front end never holds a
provider or upstream-proxy master key, and never sees a key again after
it is shown once.

**Non-goals.** Spend dashboards, a UI, billing. Budgets and rate limits
per role, group or department stay `access:` config, not code.

## 1. What `next` already provides

| Need | State on `next` | Gap |
|------|-----------------|-----|
| Key store, hash only | `service_keys.py`: SQLite WAL, 0600, SHA-256 digest, `rk-svc-` prefix, constant-time resolve | no last-4, no owner, no name/purpose/department |
| Expiry | `expires_at` column, enforced in `resolve` and `principals` | no policy (default/max), no renew; rotate with grace only |
| Revoke | `revoked_at`, status `active`/`revoked` | by key id or service; no owner scoping |
| Owner | none (`service` is a name shared by all keys of a service) | add `owner` (OIDC `oid` + display principal) |
| Metadata | none | add `name`, `purpose`, `department` |
| Groups | principals carry `groups` (static keys, OIDC mapping); `access:` merges group layers | service-key principals carry none; an app key should inherit the owner's groups or none |
| Per-key allowed models | `access:` `allow.models` per `service` name | key-level model list needed (many keys, one owner, different models) |
| Pending / approved / refused | none (keys are born active) | add state machine |
| Approver | none | add configured approver list |
| OIDC caller auth | `auth_oidc.py`: JWKS, issuer, audience, `oid`, group mapping, overage handling | works for `/v1/*`; no admin route uses it |
| Admin API | none; `python -m routellm.admin keys` is a local CLI on the store file | add scoped HTTP API |
| Admin audit | `audit.py` records request routing only; the admin CLI writes nothing | add admin events (no secret) |
| Data class gate, egress, redaction | `request_class.py`, policy, gates | unchanged; enforcement stays here |
| Request fallbacks | `X-RouteLLM-Fallbacks`, per principal | unchanged |

## 2. Admin API contract

Mounted under `/admin/v1`, enabled by a `key_authority:` section; absent
means the routes do not exist (404). Separate from `/v1/*`.

### 2.1 Auth

- `Authorization: Bearer <OIDC ID/access token>` only. Static keys and
  service keys are refused on these routes (`401 auth_oidc_required`).
- Verification is the existing `auth.oidc` resolver: signature (JWKS),
  `iss`, `aud`, expiry, algorithm allow-list. One audience for `/v1/*`
  and `/admin/v1` (no separate admin audience).
- Eligibility: the caller must belong to one of
  `key_authority.eligible_groups` (mapped group names), else `403
  not_eligible`.
- Approver: caller `oid` in `key_authority.approvers.oids`, or a member
  of `key_authority.approvers.groups`. A list, never hard-coded.
- Group overage follows `auth.oidc.on_groups_overflow`.
- Body size cap 16 KiB; JSON only.

### 2.2 Config shape

```yaml
key_authority:
  store: /var/lib/routellm/app_keys.db      # 0600, WAL
  eligible_groups: [employees]
  approvers: {oids: ["<oid>"], groups: []}
  key_prefix: rk-app-
  ttl_days: {default: 90, max: 90}
  base_models: [private]                    # every key reaches these; no approval
  approvable_models: [external-ca, external-any]   # need an approval and a reason
  departments: [finance, tax, sales]        # optional closed list
  base_classes: []                          # Principal.allowed_classes; the policy decides when loaded
  key_groups: [app-keys]                    # groups every app key carries (policy / access: match them)
  endpoint_hint: https://gateway.example/v1 # returned by /options for the front end
  limits: {max_active_per_owner: 20, max_pending_per_owner: 5}
```

`base_models` and `approvable_models` name configured tiers or
endpoints. Class enforcement is not duplicated here: the data class gate
and egress gates judge every call, so a key allowed an external model
still cannot send a class the gate refuses.

### 2.3 Resource

```json
{
  "id": "ak_7f3a9c21b04e",
  "name": "receipt-ocr",
  "purpose": "Read receipts for expense reports",
  "department": "finance",
  "owner": {"oid": "…"},
  "models": ["private"],
  "requested_models": ["external-ca"],
  "request_reason": "needs a larger context window",
  "ttl_days": 90,
  "state": "pending | approved | active | refused | revoked | expired",
  "last4": "k9Qz",
  "created_at": "2026-12-18T14:03:00Z",
  "expires_at": "2027-03-18T14:03:00Z",
  "decided_by": {"oid": "…"},
  "decided_at": "…",
  "decision_note": "…",
  "revoked_at": null
}
```

`expired` is derived (`active` and `expires_at <= now`), never stored.
`secret` appears only in the response that mints it, once.

### 2.4 Endpoints

| Method and path | Who | Effect |
|-----------------|-----|--------|
| `GET /admin/v1/options` | eligible | `{base_models, approvable_models, departments, ttl_days, endpoint_hint}` for the form |
| `GET /admin/v1/keys` | eligible: own keys; approver: `?scope=all`, `?state=pending` | `{keys: [resource…]}`, newest first |
| `GET /admin/v1/keys/{id}` | owner or approver | one resource |
| `POST /admin/v1/keys` | eligible | request a key (below) |
| `POST /admin/v1/keys/{id}/claim` | owner | `approved` to `active`; returns `secret` once |
| `POST /admin/v1/keys/{id}/approve` | approver, not the owner of the key | `pending` to `approved`; body `{models?: [...], note?}` (subset of requested) |
| `POST /admin/v1/keys/{id}/refuse` | approver | `pending` to `refused`; body `{reason}` required |
| `POST /admin/v1/keys/{id}/renew` | owner | body `{expires_in_days}`; new `expires_at = now + days`, never past `ttl_days.max` from now; same secret; `active` only (or expired within 30 days) |
| `POST /admin/v1/keys/{id}/revoke` | owner or approver | to `revoked`; immediate |

`POST /admin/v1/keys` body:

```json
{"name": "receipt-ocr", "purpose": "…", "department": "finance",
 "models": ["external-ca"], "reason": "…", "expires_in_days": 90}
```

- `models` lists only extra (approvable) models; base models are implied.
  Omitted or empty: no approval needed, response `201` with state
  `active` and `secret`.
- Extra models present: `reason` required; response `202`, state
  `pending`, no secret. After `approve`, the owner calls `claim`.
- `expires_in_days` default and cap from `ttl_days`; above the cap is a
  `422`, never silently clamped.
- `name` 1-64 chars `[A-Za-z0-9 ._-]`, unique per owner among live keys.

Mint response (`201`, or `200` from `claim`):

```json
{"key": { …resource… }, "secret": "rk-app-…", "shown_once": true}
```

### 2.5 Errors

`{"error": {"code": "…", "message": "…"}}`, no secret, no token content.

| Status | Code | When |
|--------|------|------|
| 401 | `auth_required`, `auth_invalid`, `auth_oidc_required` | missing, bad or non-OIDC token |
| 403 | `not_eligible`, `not_approver`, `not_owner`, `self_approval`, `auth_groups_overflow` | identity checks |
| 404 | `not_found` | unknown id, or a key the caller may not see |
| 409 | `bad_state`, `name_taken`, `too_many_active`, `too_many_pending` | state machine, limits |
| 422 | `invalid_request`, `ttl_exceeds_max`, `unknown_model`, `reason_required`, `unknown_department` | validation |
| 429 | `rate_limited` | per-owner admin rate limit |

Owners see only their keys; asking for another owner's id is `404`.

### 2.6 Data-plane behaviour of a key

A resolved app key yields a principal `app/<owner oid>/<key id>`,
`kind: service`, `groups` = `key_groups` plus `dept-<department>`, and a
key-level list of tier or endpoint names. The list limits the model the
request addresses (`model` field, `tier`); routing inside an allowed
tier is the tier's own business. A refused model is `403` with reason
`access:key_model`, before routing, and final: nothing is tried
elsewhere. Checked at each request: status, `expires_at`, revocation.
Tier and endpoint names allow letters, digits and `_` only. Data class and egress rules run
after, unchanged. Budgets and rate limits resolve through `access:`
groups (department as a group) so the config owner tunes them without code.

### 2.7 Audit

One event per admin action, same HMAC sink as request audit, metadata
only: `key.requested`, `key.issued`, `key.approved`, `key.refused`,
`key.claimed`, `key.renewed`, `key.revoked`, `key.denied` (failed
authorization, with code). Fields: actor `oid` and principal, key id,
name, owner, models, state change, expiry, source address, time. Never the
secret, the digest or the token. Failed OIDC verification is logged as
`key.denied` without the claim set.

### 2.8 Storage

New table in its own file (not `service_keys`): `app_keys(id, name,
purpose, department, owner_oid, owner_principal, models, requested_models,
request_reason, state, key_sha256 UNIQUE NULL, last4 NULL,
created_at, expires_at, decided_by, decided_at, decision_note, revoked_at)`
plus `app_key_events` (append-only, mirrors the audit event). The digest
and `last4` are written at mint time; `pending`, `approved` and `refused`
rows carry neither. Resolution is by digest, constant time, over active
non-expired rows.

## 3. How app traffic is authenticated end to end (decision needed)

Today: app, then the upstream proxy (LiteLLM v1.106.9 OSS) with one of its
virtual keys, then RouteLLM with a single gateway key plus a forwarded
actor header that RouteLLM trusts. RouteLLM never sees the app.

Requirements: key owner, expiry, model list and revocation enforced by the
authority; no master key outside the gateway; the actor never trusted
from a header an upstream hop can set; keyed traffic reaches the same data
class gate.

### Option A: gateway provisions matching virtual keys in the proxy

RouteLLM issues the key and calls the proxy's key API (it holds the proxy
master key) to create/delete a virtual key with the same secret, expiry and
model list.

- Two stores to keep equal. Partial failure (key created in one, not the
  other), clock drift on expiry, revoke races. Needs a reconcile loop.
- The master key moves from the intranet to the gateway: a smaller
  surface, but still an unscoped admin credential that can mint
  unrestricted keys.
- The gateway still sees only the proxy's own key. Per-app identity at the
  gateway needs a forwarded header, which is the trust problem we want to
  remove. Per-key enforcement of models lives in the proxy, not here.
- Needs probing on the pinned proxy version: key creation with a caller
  chosen secret, `duration`, `models`, and whether any per-key identity
  reaches the upstream as a header the gateway can verify.

### Option B: the proxy validates keys against the gateway

Needs a pluggable auth hook in the proxy. A custom auth module exists in
the OSS proxy but runs our code inside it, ties us to its internals, and
has to be re-verified on every upgrade. Not recommended on its own.

### Option C: gateway-issued key sent through the proxy, validated by the gateway

The proxy would have to accept an unknown bearer and pass the original
credential on. It replaces the `Authorization` header with its own
upstream key, so the secret does not travel without a custom header and a
proxy-side bypass of its own auth. Same hook problem as B.

### Option D (decided 2026-12-18): keyed app traffic goes straight to the gateway

The edge proxy routes `Authorization: Bearer rk-app-...` on the
OpenAI-compatible chat and models paths to the gateway; the gateway
resolves the key (section 2.6), builds the principal from it, and applies
class gate, egress, redaction and audit as for any caller. The upstream
proxy stays for humans, for non-chat routes (embeddings, OCR, vision) and
for existing virtual keys, until each is moved.

- One store, one hash, one identity: no master key to share, no sync, no
  actor header on this path. The pinned actor header can be dropped for it
  and, after the last proxied app moves, the trusted-client mechanism and
  its no-header fallback can be removed.
- Model alias (`private`) is an endpoint or tier name in the gateway
  config; there is no extra alias layer to maintain.
- Fallback to the private model after an external refusal: use
  request-level fallbacks pinned in the key's policy (the gateway already
  walks them) instead of the proxy's chain. Behaviour differs in detail
  (the refusal reaches the caller unless a fallback is configured).
- Losses for keys on this path: proxy spend log in its database (the gateway
  has its own spend ledger and audit), non-chat routes (use the proxy with
  a separate key), proxy-side model aliases other than the gateway names.
- Needs: edge routing rule by key prefix; the gateway reachable from the
  mesh and VPC sources only (same source allow-list as today).

**Decision:** D. A refusal is final (`403`, no fallback elsewhere);
non-chat routes stay on the upstream proxy's own keys for now (out of
scope). It is the only option where the authority also is the enforcer,
which removes the sync and the forwarded actor in one move.

## 4. Build order (done unless marked)

1. `app_keys` store: states, hash + last4, expiry, owner, models (tests: hash-only, show-once, expiry, revoke).
2. Key resolver wired into `CompositeResolver` and a key-level model check.
3. Admin routes + OIDC admin auth (issuer, audience, group, approver checks).
4. Admin audit events.
5. Docs: `docs/app-keys.md`, `config.example.yaml`, index.
6. Option-specific: A adds the provisioning client and reconcile; D adds nothing here (edge config only).

**Deferred:** per-owner admin rate limit (`429 rate_limited`); renew
for a key that was approved but never claimed; a CLI front end.
