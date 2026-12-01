# Resilience: failure classes, first-token cutoff and retry jitter

This page covers how an upstream failure is classed and what each class
does, the time-to-first-token cutoff for streams, and the jitter on
retry backoff. The rest of the `resilience:`
section (retries, timeout, circuit breaker, rate-limit cooldown) is
described in `config.example.yaml`.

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

After an endpoint gives up, for any class but `cancelled`, the request
moves to the next candidate (the pool, then the sibling), as it always
has. What the caller receives does not change: an exhausted walk is
answered exactly as before, except that a walk whose last candidate
ended in `first_token_timeout` names it (below).

"Retried" above is the router's own retry. The provider SDK under
litellm has its own, which retries a 408, 409, 429, 5xx or connection
error itself unless `rate_limit_cooldown` is on or the endpoint sets
`extra: {max_retries: 0}`.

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
- **Precedence**: the endpoint's own value; else the deepest tier on the
  request's decision path that sets one (a nested tier over the tier
  above it); else no cutoff. Unset everywhere is today's behaviour.
  The value is a positive integer of milliseconds; anything else is
  refused at load.
- **Per attempt**: it sits inside `resilience.timeout_ms` (or the
  endpoint's `timeout_ms`), which keeps its meaning; a cutoff at or above
  that timeout never fires.
- **Non-streamed requests** are not affected.
- **Every candidate expiring**: the client gets the 502 an exhausted walk
  gets, with `"code": "first_token_timeout"` and a message naming the
  cutoff; the audit event's `reason` is `first_token_timeout`. The
  endpoint and the value stay in the server log.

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
