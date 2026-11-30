# Resilience: failure classes and retry jitter

This page covers how an upstream failure is classed and what each class
does, and the jitter on retry backoff. The rest of the `resilience:`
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
| `cancelled` | the caller went away | never | never |

After an endpoint gives up, for any class but `cancelled`, the request
moves to the next candidate (the pool, then the sibling), as it always
has. What the caller receives does not change: an exhausted walk is
answered exactly as before.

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

A payment refused under litellm reaches the router as a connection
error; the router unwraps it, so the log line, the walk and the error an
exhausted walk raises name the refusal and its reason instead.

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
