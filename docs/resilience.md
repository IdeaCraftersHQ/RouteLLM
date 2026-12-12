# Resilience: retries, failure classes, cutoffs and concurrency

What happens when an upstream is slow, refuses or fails. Start with the defaults below; each
later section is a knob to turn only when the defaults are wrong for an upstream. Fallbacks a
caller names on a request are in [request-fallbacks.md](request-fallbacks.md); several keys or
sibling endpoints behind one name, in [keys-and-groups.md](keys-and-groups.md).

## The `resilience:` section

Every key is optional; the defaults apply with no section at all. Unknown keys stop startup.

| Key | Default | Meaning |
|---|---|---|
| `timeout_ms` | `30000` | One attempt's time limit; an endpoint's own `timeout_ms` overrides it |
| `max_retries` | `3` | Retries in place, same endpoint and key |
| `retry_on_codes` | `[429, 500, 502, 503, 504]` | Statuses retried in place (classes below may override) |
| `initial_backoff_ms`, `backoff_factor` | `500`, `2.0` | Exponential backoff between retries |
| `retry_jitter` | `0.2` | Random spread on each backoff, 0 to 1 ([below](#retry-jitter)) |
| `retry_on_timeout` | `true` | Retry a timed-out attempt; it may still bill upstream |
| `cb_enabled` | `true` | Per-endpoint (per-key) circuit breaker |
| `cb_fail_max`, `cb_fail_rate` | `5`, `0.5` | Consecutive failures, or failure share in the window, that open it |
| `cb_fail_wait_ms` | `5000` | Open to half-open wait |
| `cb_rate_interval_ms`, `cb_rate_minimum` | `60000`, `10` | Window for the failure share, and calls needed before it applies |
| `rate_limit_cooldown` | `false` | On a 429, cool the endpoint (or key) and move on instead of retrying in place |
| `rate_limit_default_cooldown_s`, `rate_limit_daily_cooldown_s`, `rate_limit_max_cooldown_s` | `60`, `3600`, `86400` | Cooldown when the upstream states no reset; for daily-quota messages; ceiling |
| `rate_limit_reset_headers`, `rate_limit_daily_markers` | `[retry-after, x-ratelimit-reset]`, `[per-day, per day, daily]` | Where a reset is read from; what marks a daily quota |

Per endpoint: `timeout_ms`, `ttft_timeout_ms` ([below](#time-to-first-token-cutoff)) and
`max_concurrency` ([below](#concurrency-limit)). Breakers and cooldowns survive a config reload
for endpoints that remain.

This page then covers how an upstream failure is classed and what each class
does, the time-to-first-token cutoff for streams, the per-endpoint
concurrency limit, and the jitter on retry backoff.

## Failure classes

Every failed upstream attempt gets one class. It is read from the
exception litellm raises first, and from the HTTP status second.

| Class | Raised for | Retried on the same endpoint | Breaker failure |
|-------|------------|------------------------------|-----------------|
| `credential` | `AuthenticationError`, `PermissionDeniedError`; status 401, 403 | never | never |
| `quota` | `BudgetExceededError`; status 402; a 429 whose error body has `code` or `type` `insufficient_quota` | never | never |
| `model_access` | `NotFoundError`; status 404; error body `code` `model_not_found` | never | never |
| `payment_refused` | a payment this server declined to make: over the per-payment cap, over the cumulative budget, or an endpoint without `pay: true` | never | never |
| `rate_limit` | `RateLimitError`; status 429 | as `retry_on_codes` says, or cooled when `rate_limit_cooldown` is on | as before |
| `caller_fault` | `BadRequestError` and its subclasses (context window exceeded, content policy, unsupported params), `UnprocessableEntityError`; any other 4xx | as `retry_on_codes` says (no 4xx but 429 by default) | no (not in `retry_on_codes`) |
| `transient` | `InternalServerError`, `BadGatewayError`, `ServiceUnavailableError`, `APIConnectionError`, connection reset, refused or DNS failure; any 5xx; anything unrecognised | yes | yes |
| `timeout` | the per-attempt timeout; `Timeout` (litellm's, including a 408 or 504) | as before (`retry_on_timeout`, `retry_on_codes`) | as before |
| `first_token_timeout` | a stream past its `ttft_timeout_ms` (below) | as `timeout` (`retry_on_timeout`) | yes |
| `cancelled` | the caller went away | never | never |
| `saturated` | no free slot under the endpoint's `max_concurrency` within its wait (below); no call was made | never | never |

After an endpoint gives up, for any class but `cancelled`, the request
moves to the next candidate (the pool, then the sibling), as it always
has. What the caller receives does not change: an exhausted walk is
answered exactly as before, except that a walk whose last candidate
ended in `first_token_timeout` names it (below).

"Retried" above is the router's own retry, and the only one. litellm
and the provider SDK under it would retry a 408, 409, 429, 5xx or
connection error in place, sleeping for the upstream's `Retry-After`;
every call the router makes turns theirs off (`num_retries` and
`max_retries` set to 0, over any value in an endpoint's `extra` or a
request), so one attempt is one upstream call and a rate limit reaches
the cooldown and the next key at once. That covers the comparison calls
too: a shadow or a `/v1/compare` candidate is made once and never
retried, so one that fails reaches its upstream once and gives its
concurrency slot back at once instead of holding it through an in-SDK
wait.

A parameter litellm's own mapping will not send to a candidate's model
(`UnsupportedParamsError`, raised before any request) is not a failure
and has no class: that candidate cannot take the request as sent, which
says nothing about its health. The walk records it `unsupported` (with
`reason: params:<names>`), leaves the endpoint without trying its other
keys, and moves to the next candidate, which may be another provider
that takes the parameter. Nothing is retried, counted by the breaker,
cooled, or counted in `routellm_candidate_failures_total`. When no
candidate could take the request (and none failed, was saturated or
was denied), the client gets a 400 naming the endpoint, its model and
the parameter, with the hint to list it in the endpoint's
`extra.allowed_openai_params`; the audit reason is `routing_error`.
An endpoint's `drop_params:` still applies first: a dropped parameter
is never refused.

Message text is never matched to class a failure. The provider error
codes read from the body are structured fields. Two consequences:

- A 403 that means "no access to this model" is classed `credential`:
  litellm raises it as a bare 403 with no code to tell it apart. Both
  classes are handled the same way.
- A provider that reports exhausted credit only in the message of a 400
  is classed `caller_fault`, which is likewise not retried.

### Where the class is recorded

- The decision path: each failed endpoint on the walk carries
  `failure_class`, and a payment refusal also `refusal` (`cap`, `budget`
  or `scope`).
- The audit event: `routing.walk` keeps both fields.
- Tracing: the attempt span carries `routellm.attempt.failure_class`.
- Metrics: `routellm_candidate_failures_total{endpoint, failure_class}`
  counts each candidate the walk gave up on; both labels are bounded
  (configured endpoint names, the classes above).

A payment refused under litellm reaches the router as a connection
error; the router unwraps it, so the log line, the walk and the error an
exhausted walk raises name the refusal and its reason instead.

## Time-to-first-token cutoff

```yaml
endpoints:
  slow_local:
    model: ollama_chat/qwen3:8b
    ttft_timeout_ms: 4000
tiers:
  default:
    strong: cloud_strong
    weak: slow_local
    ttft_timeout_ms: 8000
```

A streamed request reads its first chunk before it commits to an
endpoint. `ttft_timeout_ms` bounds that wait: if the endpoint has not
sent a chunk with answer content within it, the attempt is abandoned and
fails as `first_token_timeout`, a failure before the first chunk like
any other.

- **Measured** from the start of the attempt (connect, request,
  headers) to the first chunk carrying text, reasoning text, a tool call
  or a finish reason. LiteLLM passes an OpenAI-compatible stream's
  role-only opening chunk (`{"role": "assistant", "content": ""}`)
  through as a chunk of its own; that one does not stop the clock. With
  a cutoff set, chunks before the first content-bearing one are held
  back and sent ahead of it, so a failure among them still hands over.
- **On expiry** the upstream stream is closed and its connection
  released, then the attempt is handled as a per-attempt timeout is: a
  circuit-breaker failure, retried in place unless `retry_on_timeout:
  false` (up to `max_retries`), never a cooldown, and with `keys:` the
  walk leaves the endpoint rather than trying its next key. Set
  `retry_on_timeout: false` to move to the next candidate at the first
  expiry.
- **Precedence**: the endpoint's own value; else the deepest tier the
  candidate was reached through that sets one (a nested tier over the
  tier above it); else no cutoff. Unset everywhere is today's behaviour.
  The value is a positive integer of milliseconds; anything else is
  refused at load.
- **Reached through**: the routed pick, its pool and group members and
  an endpoint sibling belong to the tiers on the request's decision
  path. A tier-valued sibling is descended by its `weak` sides; what it
  lands on (an endpoint, or each member of a group) belongs to the
  decision path's tiers and to every tier of that descent, so the
  deepest of those that sets a cutoff applies. A request fallback tier
  is resolved the same way from its own walk; a request fallback
  endpoint or group belongs to no tier.
- **Per attempt**: it sits inside `resilience.timeout_ms` (or the
  endpoint's `timeout_ms`), which keeps its meaning; a cutoff at or above
  that timeout never fires.
- **Non-streamed requests** are not affected.
- **Async path only**: the cutoff applies to `Controller.acompletion`,
  which the server uses. The synchronous `Controller.completion` with
  `stream=True` hands back the provider's stream as it is, with no
  first-chunk read, so it has no cutoff (and no fallback once the
  stream is returned). It ignores the concurrency limit too (below).
- **First call in a process**: litellm and the OpenAI SDK load most of
  their modules on first use, a few hundred milliseconds on a modest
  host (measured 0.2 to 0.6 s for a local upstream), enough to trip a
  short cutoff by itself. The server pays this at startup with one
  streamed completion through litellm's OpenAI-compatible path against
  an in-memory transport: no endpoint is called and nothing leaves the
  process. The first request's time to first token then matches later
  ones (about 10 ms against the same local upstream). Startup takes
  that much longer.
- **Other provider families**: the server then warms each family the
  configured endpoints use (`anthropic/`, `ollama_chat/`, `bedrock/`,
  ... as litellm resolves the model), once per process, in a worker
  thread, again with no socket opened and no endpoint called. The first
  call to any non-OpenAI family builds litellm's provider-config table
  (about 25 modules), and each family's own config; `bedrock/` loads boto3 and
  botocore's signing and event-stream code (about 150 modules) through
  one streamed Converse call per configured model, signed with
  placeholder keys and answered in memory. Measured through the server
  against a local upstream on a shared host, the first streamed
  request's time to first token over the second's (median of five
  fresh processes), unwarmed then warmed: `ollama_chat/` and `ollama/`
  100 ms then 5; `bedrock/` 320 then 8; `anthropic/` 22 then 14;
  `gemini/`, `cohere_chat/`, `groq/` about 11 then 6 to 8. Startup
  takes about 75 ms more with a `bedrock/` endpoint, 55 with
  `anthropic/`, `ollama_chat/` and `bedrock/` together, nothing more
  with OpenAI-compatible endpoints only. What remains on a first call
  is the family's own client and first connection, which no warm-up
  can open without calling the endpoint. Not warmed either: real AWS
  credential resolution (environment, profile, instance role) and a
  `bedrock/invoke/` route's own code. A configured Ollama model is
  never looked up over HTTP ([Endpoints](../README.md#endpoints)), so
  its first call needs nothing beyond its family's config. A family litellm does
  not know is skipped; a failed warm-up is logged and the server starts
  anyway.
- **After a config reload**: families the new config adds are warmed
  the same way, in a worker thread, after the new config is already
  serving; the reload does not wait for it.
- **Every candidate expiring**: the client gets the 502 an exhausted walk
  gets, with `"code": "first_token_timeout"` and a message naming the
  cutoff; the audit event's `reason` is `first_token_timeout`. The
  endpoint and the value stay in the server log.

## Concurrency limit

```yaml
endpoints:
  slow_local:
    model: ollama_chat/qwen3:8b
    max_concurrency: 2        # calls in flight at once; unset: unlimited
    concurrency_wait_ms: 1000 # wait for a free slot; 0: do not wait
    max_waiting: 2            # requests that may wait at once
```

`max_concurrency` caps the calls this process sends one endpoint at
once, for an upstream of finite capacity such as a local model. A
request that finds every slot taken waits for one. If none frees within
`concurrency_wait_ms`, or `max_waiting` requests are already waiting,
the endpoint is treated as unavailable for that request: the walk
records it `saturated` and moves to the next candidate, held to the same
checks as any fallback. Nothing ever waits unbounded.

- **Keys**: a positive integer; unset is unlimited, today's behaviour.
  `concurrency_wait_ms` (default 1000, 0 moves on at once) and
  `max_waiting` (default `max_concurrency`, 0 allows no wait) are
  integers of 0 or more, and are refused without `max_concurrency`.
  The line defaults to one waiter per slot: with a short wait, more
  waiters than slots could rarely be served before the wait ends, so a
  longer line would only add latency before the spill.
- **Holding a slot**: taken just before the upstream call, held until
  the response is complete. A non-streamed call gives it back when the
  answer arrives or the call fails; a stream when it ends, fails or is
  closed (a client that disconnects closes it); a cancelled request at
  once. A freed slot goes straight to the first waiter.
- **Retries**: the resilience layer's retries of the same endpoint keep
  the slot they started with; the wait is not part of the per-attempt
  timeout.
- **Not a failure**: saturation is this server's own bound, not the
  upstream's. It is never retried in place, never counted by the
  circuit breaker and never starts a cooldown.
- **Keys and groups**: with `keys:` the limit is the endpoint's, shared
  by its keys; a saturated endpoint is left without trying its next
  key. Each member of a group has its own limit, and a saturated
  member is skipped for the next one like any unavailable member.
- **Recorded** as `saturated` everywhere a failure class is: the walk
  entry's `outcome` and `failure_class`, the audit event's
  `routing.walk`, the attempt span (`routellm.attempt.outcome` and
  `failure_class`), and the `failure_class` label of
  `routellm_candidate_failures_total`. `routellm_endpoint_slots_in_use`
  and `routellm_endpoint_slots_waiting` show the slots of each limited
  endpoint (see [metrics.md](metrics.md)).
- **Every candidate saturated** (none failed; cooling ones may be among
  them): the client gets 503 with `Retry-After: 1` and
  `"code": "endpoints_saturated"`, as a walk of cooling endpoints gets
  503; the audit event's `reason` is `endpoints_saturated`. A walk where
  another candidate really failed is answered as that failure.
- **Comparison calls**: a shadow comparison call, and a `/v1/compare`
  candidate, takes a slot on the endpoint it calls, never waiting: when
  the endpoint is at its limit, or a request is waiting for a slot, the
  call is skipped and its result records `"error": "saturated"`. The
  slot goes back when the call ends, fails, times out or is cancelled.
  Comparisons count against the limit, so the upstream never sees more
  than `max_concurrency` calls from this process; the cost is that a
  user request arriving while a comparison holds the last slot waits
  for it (within `concurrency_wait_ms`) or spills like any other. Keep
  shadows off an endpoint whose users must never wait for one, or give
  it room in `max_concurrency`.
- **Per process**: slots are counted in each server process and are not
  shared, not even through the `state:` store (see
  [state.md](state.md) for what is and is not shared). With
  `--workers N` or several replicas, an endpoint may see up to N times
  `max_concurrency` calls; divide the upstream's capacity among them.
- **Async path only**: the limit applies to `Controller.acompletion`,
  and so to the server. The synchronous `Controller.completion` ignores
  it, and has no time-to-first-token cutoff either (above).

## Retry jitter

```yaml
resilience:
  retry_jitter: 0.2
```

Each backoff delay is multiplied by a factor drawn uniformly from
`[1 - retry_jitter, 1 + retry_jitter]`. With the defaults the first retry
waits 0.4 to 0.6 s instead of exactly 0.5 s, so many requests failing at
once do not all retry at the same moment. `retry_jitter` is a fraction
from 0 to 1; 0 keeps the exact exponential delay.

---

**Next:** [keys-and-groups.md](keys-and-groups.md) to spread load across credentials or
endpoints; [request-fallbacks.md](request-fallbacks.md) for caller-named fallbacks. ·
[Docs index](README.md)
