# Per-principal quotas

Each authenticated caller (a principal, see `auth:`) can be given a
request rate and a spend budget. Both are enforced by the server before
the request is routed, and the counters behind them are kept in a SQLite
file, so a restart does not reset them and several worker processes
share them.

Nothing changes for a server whose policy gives no principal `limits`:
no file is opened and no request does any quota work.

## Limits

Limits sit on the principal in the policy file (`policy:`):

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

## The store

```yaml
quota:
  path: /var/lib/routellm/quota.db
```

`quota.path` is required as soon as one principal has `limits`;
without it the server refuses to start and names both keys. A relative
path resolves against the config file that sets it. The file is created
0600 in a 0700 directory; a symlink, a wider file or a wider directory
is refused rather than repaired. Like `audit:` and `auth:`, the `quota:`
section is pinned to the system config layer while a system policy is
loaded.

Two tables:

| Table | Key | Columns |
|-------|-----|---------|
| `usage` | `principal`, `period` | `requests`, `tokens_in`, `tokens_out`, `cost_usd`, `unpriced` |
| `rate_window` | `principal` | `minute` (epoch minute), `requests` |

`period` is `YYYY-MM` for a monthly budget and `YYYY-MM-DD` for a daily
one. Only principals with `limits` get rows.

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
| `quota_rate` | the minute already holds `requests_per_minute` requests | seconds to the next minute |
| `quota_budget` | the period's recorded cost is at or over `budget_usd` | seconds to the start of the next period |

The dialect adapters (`/v1/messages` and the rest) answer the same
refusal in their own error shape, with the same status and
`Retry-After`.

The audit trail gets one event per refusal, outcome `refused`, status
429, reason `quota:rate` or `quota:budget`. Under a policy the event is
mandatory, as for every other request: if it cannot be written the
answer is a 503 instead. With `metrics:` enabled,
`routellm_quota_refusals_total{reason="rate"|"budget"}` counts them; no
principal is ever a label.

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
and `unpriced`, but not to `cost_usd`. Such traffic is never stopped by
`budget_usd`; use `requests_per_minute` to bound it.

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

## Looking at the file

```sh
sqlite3 /var/lib/routellm/quota.db \
  "SELECT principal, period, requests, tokens_in, tokens_out,
          printf('%.6f', cost_usd), unpriced
   FROM usage ORDER BY period DESC, principal"
```

```sh
sqlite3 /var/lib/routellm/quota.db "SELECT * FROM rate_window"
```

Reading the file while the server runs is safe. To reset a principal's
period by hand, delete its `usage` row; the next charge starts it again
from zero.
