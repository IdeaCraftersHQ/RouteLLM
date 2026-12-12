# Per-principal quotas

Read [access.md](access.md) first: quotas count per authenticated caller and per group.

Each authenticated caller (a principal, see [access.md](access.md)) can be
given request/token rate limits and spend, request, or token budgets, either
individually or through shared group pools. All limits are enforced before the
request is routed, and counters live in a SQLite file so restarts do not reset
them and multiple worker processes share them atomically.

Nothing changes for a server whose policy gives no principal `limits` and has
no `access:` section: no file is opened and no request does any quota work.

## Limits

Limits come from either `policy:` (`principals.<name>.limits`) or hierarchical
`access:` layers (`budget` and `rate_limit`; see [access.md](access.md)).

### Policy principal limits (`policy:`)

```yaml
principals:
  team-a:
    classes: [public]
    limits:
      budget_usd: 50          # refused once this period's recorded cost reaches it
      budget_period: month    # month (default) | day
      requests_per_minute: 60
  team-b:
    classes: [public]         # no limits: never counted, never refused
```

Every key is optional, but `limits:` must set `budget_usd`,
`requests_per_minute` or both. Unknown keys, a negative budget, a rate
below 1 or a period other than `month` / `day` stop startup, as for the
rest of the policy file.

A client of a trusted proxy key (`<principal>/<client>`, see the
`client_header` option of the auth keys file) is a principal of its own:
the policy keys its limits by that full name, exactly as it does its
classes. The proxy's own limits do not cover its clients.

### Group pools and `access:` budgets

Under `access:`, budgets accept any combination of `usd`, `requests`, and
`tokens` over `period: month` (default) or `day`, plus `final: true|false`,
and `rate_limit:` accepts `rpm` and/or `tpm`:

```yaml
access:
  groups:
    engineering:
      budget: {usd: 500, requests: 10000, period: month, final: true}
      rate_limit: {rpm: 120, tpm: 200000}
    shared-trial:
      budget: {usd: 100, period: month, final: false}
  users:
    alice:
      budget: {usd: 50, period: month}
```

Budget checks run in three stages at admission time:

1. **Final group pools (`final: true` or `final: [budget]`)**: if any `final`
   group pool the caller belongs to is exhausted, the request is refused
   immediately (`quota_group_budget`, audit reason `quota:group_budget`),
   even when the caller has remaining personal budget.
2. **Caller's own budget**: if the caller has an `own_budget` (from `user`,
   `service`, `fallback`, or `default`), an exhausted **non-final** group pool
   spills over onto the caller's own budget. Requests are refused
   (`quota_budget`) once the caller's own budget is reached.
3. **Non-final group pools without own budget**: if the caller has no own
   budget, the request is admitted as long as at least one non-final group pool
   still has headroom, and refused (`quota_group_budget`) once every non-final
   group pool the caller belongs to is exhausted.

### TPM rate limits

When `rate_limit.tpm` is configured alongside or instead of `rpm`, admission
checks and increments both counters in one atomic SQLite upsert on
`rate_window`. Before the upstream call, the gateway reserves a conservative
token estimate; once the call finishes, `reconcile_tokens` adjusts the
minute's token counter to the actual `tokens_in + tokens_out`. A request
refused for either RPM or TPM touches neither counter.

## The store

```yaml
quota:
  path: /var/lib/routellm/quota.db
```

`quota.path` is required as soon as one policy principal has `limits`, or when
`access:` defines budgets or rate limits under `--workers > 1` (single-worker
`access:` setups without `quota.path` fall back to an in-memory store);
without it the server refuses to start and names both keys. A relative
path resolves against the config file that sets it. The file is created
0600 in a 0700 directory; a symlink, a wider file or a wider directory
is refused rather than repaired. Like `audit:` and `auth:`, the `quota:`
section is pinned to the system config layer while a system policy is
loaded.

Four tables:

| Table | Key | Columns |
|-------|-----|---------|
| `usage` | `principal`, `period` | `requests`, `tokens_in`, `tokens_out`, `cost_usd`, `unpriced`, `estimated` |
| `group_usage` | `group_name`, `period` | `requests`, `tokens_in`, `tokens_out`, `cost_usd`, `unpriced`, `estimated` |
| `spend_ledger` | `period`, `principal`, `provider`, `credential`, `endpoint` | `kind`, `groups_csv`, `requests`, `tokens_in`, `tokens_out`, `cost_usd`, `unpriced`, `estimated`, `estimator` |
| `rate_window` | `principal` | `minute` (epoch minute), `requests`, `tokens` |

`period` is `YYYY-MM` for a monthly budget and `YYYY-MM-DD` for a daily
one. Under legacy `policy:` alone, only principals with `limits` get rows;
with `access:` enabled, `usage`, `group_usage`, and `spend_ledger` track
every answered request for spend reporting.

## Periods and resets

Periods are calendar periods in UTC: a monthly budget resets at
00:00 UTC on the first of the month, a daily one at 00:00 UTC. The rate
window is the current calendar minute (UTC), not a sliding 60 seconds.
Old periods are kept; nothing deletes them.

## What a refused caller sees

A refused request gets a `429` in the server's usual error shape, and a
`Retry-After` header in whole seconds:

```json
{"object": "error", "message": "Rate limit of 60 requests per minute reached (request id ...)",
 "type": "rate_limit_error", "code": "quota_rate", "request_id": "..."}
```

| `code` | When | `Retry-After` |
|--------|------|---------------|
| `quota_rate` | the minute reached `requests_per_minute` / `rpm` or `tpm` | seconds to the next minute |
| `quota_budget` | the caller's period usage reached its own `usd`, `requests`, or `tokens` budget, or its `usd`-only budget holds unpriced requests | seconds to the start of the next period |
| `quota_group_budget` | a `final` group pool (or every non-final pool with no own budget) is exhausted | seconds to the start of the next period |

The dialect adapters (`/v1/messages` and the rest) answer the same
refusal in their own error shape, with the same status and
`Retry-After`.

The audit trail gets one event per refusal, outcome `refused`, status
429, reason `quota:rate`, `quota:budget`, or `quota:group_budget`. Under a
policy the event is mandatory, as for every other request: if it cannot be
written the answer is a 503 instead. With `metrics:` enabled,
`routellm_quota_refusals_total{reason="rate"|"budget"|"group_budget"}` counts
them; no principal is ever a label.

A refused request reaches no upstream and is not charged. The budget is
checked first, so a request refused for budget does not use up the
minute; a request refused for rate is not counted into it either.

If the store cannot be read, the request is refused with a 503 (code
`quota_unavailable`, audit reason `quota:unavailable`): a limit that
cannot be checked is not waived.

## Charging and overshoot

A request is counted in the minute when it is admitted. Its tokens and
cost are added to the period when the server records them on its cost
ledger: once the answer is complete for a plain request, at the end of
the stream for a streamed one. The numbers are the ones in the response
and the audit event, so cached prompt tokens are charged at the
endpoint's cache-read and cache-write rates, or at its input price where
it states none ([prompt caching](prompt-caching.md#cost)).

Cost is only known after the answer, so the budget check can only look
at what is already recorded. Requests that were admitted before the
budget was crossed still complete and are charged: the budget can be
overshot by the cost of the requests in flight at that moment. A long
stream charges its whole cost at its end, to the period it ends in.

A request that fails upstream is not charged (it has no usage), but it
did count toward the minute.

## Unpriced endpoints and the cache

A USD budget can only count what has a price. A request served by an
endpoint with no `price`, no `free: true` and no catalog price, or whose
upstream reported no usage (a stream is asked for usage whether or not
its client asked), adds to `requests`, the token counts it has
and `unpriced`, but not to `cost_usd`.

Under `access:`, a budget with `usd` and no `requests` does not let such
traffic through:

- an endpoint that cannot be priced is refused before the call (`403`,
  `access:budget_unpriced`; a tier skips such leaves);
- a request already recorded as unpriced (upstream reported no usage, and
  `access.on_missing_usage` is `block`) makes the next admission `429` (`quota_budget`, or `quota_group_budget` for a pool) until
  the period ends, the message naming the count and asking for `requests`;
- with `requests` beside `usd` in the same budget, unpriced traffic is counted
  by `requests` and refused only when that limit is reached.

This applies to the caller's own budget and to every group pool it belongs to.
The legacy `policy:` `limits.budget_usd` is unchanged: such traffic is never
stopped by it; use `requests_per_minute` to bound it.

Under `access:` the default `on_missing_usage: estimate` does not leave a
priced endpoint's usage-less answer unpriced: the gateway counts the tokens and
charges the price times the estimate, flagged `estimated`. See
[access.md](access.md#missing-usage-on_missing_usage-usage_estimator).

A cache hit reached no upstream: it counts as a request at cost 0.

## `/v1/compare`

`POST /v1/compare` is admitted the same way (the rate and the budget),
and refused the same way. An answered comparison counts as one request:
its tokens are the sum over the compared models and its cost is the sum
of the costs the comparison priced; a model whose cost is unknown adds
its tokens only.

## `/v1/embeddings`

`POST /v1/embeddings` is admitted and refused the same way, and an
answered request counts as one request with the input tokens the
upstream reported, priced at the endpoint's input price.

## Several workers

Every update is one SQL statement (an upsert keyed by principal and
period, or by principal for the minute window), so any number of
worker processes on one host can share the file without losing a
count. The file is opened in WAL mode. Put it on a local disk: SQLite
locking over a network file system is not reliable.

## Inspecting spend and budgets

Use `python -m routellm.admin report` to aggregate spend and budget
utilization across users, group pools, upstream providers, and provider
credentials (see [access.md](access.md#spend-and-budget-reports-report)):

```sh
python -m routellm.admin report --period 2026-05 --by user
python -m routellm.admin report --period 2026-05 --by group
python -m routellm.admin report --period 2026-05 --by provider --group engineering
python -m routellm.admin report --period 2026-05 --by credential --format json
```

Direct SQLite inspection while the server runs is also safe:

```sh
sqlite3 /var/lib/routellm/quota.db \
  "SELECT principal, period, requests, tokens_in, tokens_out,
          printf('%.6f', cost_usd), unpriced
   FROM usage ORDER BY period DESC, principal"
```

```sh
sqlite3 /var/lib/routellm/quota.db "SELECT * FROM rate_window"
```

To reset a principal's or group's period by hand, delete its `usage` or
`group_usage` row; the next charge starts it again from zero.

---

**Next:** [metrics.md](metrics.md) to graph spend and refusals;
[cache.md](cache.md) to stop paying twice for the same answer. · [Docs index](README.md)
