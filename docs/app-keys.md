# Application keys

Self-service keys for applications, issued, approved, renewed and revoked
by the gateway itself. Off unless the config has a `key_authority:`
section. Design and reasoning: [plans/2026-12-18-key-authority-design.md](plans/2026-12-18-key-authority-design.md).

A key is `rk-app-...`. The gateway keeps its SHA-256 digest and its last
four characters, never the key. The key is returned once, by the call that
mints it.

## Configure

```yaml
auth:
  oidc: {issuer: ..., audience: ..., jwks_url: ..., group_ids: {<id>: staff}}

key_authority:
  store: /var/lib/routellm/app_keys.db      # 0600 file in a 0700 directory
  eligible_groups: [staff]                  # mapped group names that may request keys
  approvers: {oids: ["<oid>"], groups: []}  # who decides extra-model requests
  base_models: [private]                    # tier or endpoint names every key reaches
  approvable_models: [external_ca]          # need an approval and a reason
  departments: [finance, tax]               # optional closed list; group `dept-<name>`
  key_groups: [app-keys]                    # groups every app key carries
  base_classes: []                          # Principal.allowed_classes (policy decides when loaded)
  key_prefix: rk-app-
  ttl_days: {default: 90, max: 90}
  limits: {max_active_per_owner: 20, max_pending_per_owner: 5}
  endpoint_hint: https://gateway.example/v1
```

`auth.oidc` is required: requests are made with the caller's OIDC token,
and the section is pinned with `auth` under a system policy. Budgets,
rate limits and class access per department or role are `access:` groups
(`dept-finance`, `app-keys`) and `policy:` principals, not code. Tier and
endpoint names allow letters, digits and `_`.

## Data plane

`Authorization: Bearer rk-app-...` on the `/v1` routes resolves to the
principal `app/<owner oid>/<key id>` (`kind: service`). Status, expiry and
revocation are checked on every request. The `model` a request addresses
must be one of the key's models, else `403` (`access:key_model`), and
nothing is retried elsewhere. The data class gate, egress gates, redaction
and audit apply as for any caller.

## Admin API (`/admin/v1`)

OIDC token only (static and service keys get `401 auth_oidc_required`).
The caller must be in `eligible_groups` or an approver. Errors:
`{"error": {"code", "message"}}`. Bodies are JSON, at most 16 KiB.

| Request | Who | Result |
|---------|-----|--------|
| `GET /options` | eligible | models, departments, ttl, `endpoint_hint` |
| `GET /keys[?scope=all][&state=pending]` | owner; `scope=all` approvers | `{keys: [...]}` |
| `GET /keys/{id}` | owner or approver | `{key}` |
| `POST /keys` `{name, purpose, department?, models?, reason?, expires_in_days?}` | eligible | no extra models: `201` `{key, secret, shown_once}`; else `202` `{key}` pending |
| `POST /keys/{id}/approve` `{models?, note?}` | approver, never for own key | state `approved` |
| `POST /keys/{id}/refuse` `{reason}` | approver, never for own key | state `refused` |
| `POST /keys/{id}/claim` | owner | `200` `{key, secret, shown_once}`; expiry counts from the claim |
| `POST /keys/{id}/renew` `{expires_in_days?}` | owner | new expiry from now; over max is `422 ttl_exceeds_max` |
| `POST /keys/{id}/revoke` | owner or approver | state `revoked` |

States: `pending`, `approved`, `active`, `refused`, `revoked`; `expired`
shows for an active key past its expiry. A key may be renewed while active
or for 30 days after it expires. Another owner's key is `404`.

| Status | Codes |
|--------|-------|
| 401 | `auth_required`, `auth_oidc_required`, `auth_invalid` |
| 403 | `not_eligible`, `not_approver`, `self_approval`, `auth_groups_overflow` |
| 404 | `not_found` |
| 409 | `bad_state`, `name_taken`, `too_many_active`, `too_many_pending` |
| 413 | `payload_too_large` |
| 422 | `invalid_request`, `ttl_exceeds_max`, `unknown_model`, `reason_required`, `unknown_department` |

## Audit

Each action is stored in an append-only `app_key_events` table and written
to the audit sink as `{"type": "admin", "action", "key_id", "actor",
"detail", "ts"}`: `key.requested`, `key.issued`, `key.approved`,
`key.refused`, `key.claimed`, `key.renewed`, `key.revoked`, `key.denied`.
No event carries a key, a digest or a token. Failed token checks reach the
sink only; refusals of a known caller are stored too. A sink write that
fails is counted and logged; the stored event remains.
