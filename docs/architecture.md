# How a request is routed

One chat request, end to end: every stage in the order the code runs it, what each
stage can refuse and with which status, and which config section or header drives it.
Covers `POST /v1/chat/completions` and every [dialect route](dialects.md), which share
one pipeline. `POST /v1/compare` has its own handler; see
[Comparison routing](../README.md#comparison-routing).

Main code: `routellm/openai_server.py` (`run_chat_completion`),
`routellm/controller.py` (`Controller.acompletion`, `_route_steps`, `_models_to_try`,
`_candidates`, `_can_serve`), `routellm/routing.py` (`resolve_tier`).

Contents: [Pipeline](#pipeline) · [Stages](#stages) · [Streamed responses](#streamed-responses)
· [Synchronous `Controller.completion`](#synchronous-controllercompletion) ·
[Per-process state](#per-process-state) · [Refusals by status](#refusals-by-status)

## Pipeline

```mermaid
flowchart TD
    A["1. Credential, auth, loop guard"] --> B["2. Body: validate, or dialect decode"]
    B --> C["3. Audit trail opened"]
    C --> D["4. Access resolved, request class declared, model checked"]
    D --> E["5. Fallbacks parsed, quota admitted"]
    E --> F["6. Fallbacks admitted, model name parsed"]
    F --> G["7. Video preprocess, then audio transcription"]
    G --> H["8. Requirements derived"]
    H --> I["9. Decision step"]
    I --> J["10. Policy routing: policy, class, tier"]
    J --> K["11. Class entry-tier check, fallback class check, session steer"]
    K --> L["12. Route: traffic rule, intent tier, tier walk"]
    L --> M["13. Candidate list: canary, pick, pool, sibling"]
    M --> N{"14. Cache hit?"}
    N -- hit --> T["Trace, path attached"]
    N -- miss --> O["15. Shadow comparison launched"]
    O --> P["16. Candidate walk"]
    P --> Q["Key and cooling skip, call params, concurrency slot"]
    Q --> R["Transforms forward"]
    R --> S["Resilience, payment, upstream call"]
    S -- failed --> P
    S -- ok --> V["17. Canary check, cache store, trace, inverse"]
    V --> U["18. Response, path, audit event"]
    T --> U
```

Stage numbers match the sections below. A refusal at any stage ends the request with
an audit event (when `audit:` is on) and an error body carrying the request id. Request
fallbacks (stage 16) are the one extra stretch of candidates, tried after the routed
ones.

## Stages

Each stage: **Does** · **Refuses** (status, audit `reason`) · **Driven by**.

### 1. Credential, auth, loop guard

- **Does.** Reads the key, resolves it to a principal, refuses a request that already
  went through a router. On `/v1/chat/completions` these are FastAPI dependencies
  (`require_principal`, then `refuse_loops`), so they run before the body is
  validated. On a dialect route `adapters/dispatch.py` `serve` runs the same two
  (`authenticate`, `refuse_loops`) with the dialect's credential header, before the
  body is read.
- **Refuses.** `401 unauthorized` (missing or unknown key); `403 client_not_listed`
  (valid key, its `client_header` names an unlisted client); `403 auth:groups_overflow`
  (an OIDC token signals group-claim overflow and no local group mapping exists); `508
  loop_detected` (request carries `X-RouteLLM-Hop`).
- **Driven by.** `auth:` (static keys file, service keys database, OIDC; see
  [access.md](access.md)); auth off: every caller accepted, no principal.
  `X-RouteLLM-Hop` is set on every outbound call (`outbound_headers`), fixed name.

### 2. Body

- **Does.** `/v1/chat/completions`: pydantic validates `ChatCompletionRequest`. Dialect
  route: JSON parsed, `adapter.decode` translates to the same chat request; a stream
  gets `stream_options.include_usage`. Then both call `run_chat_completion`.
- **Refuses.** `422 invalid_request` (chat route). Dialect: `400` (`invalid_json`,
  `invalid_request`, `malformed`, or the adapter's own code for a field it cannot
  carry), in the dialect's error shape.
- **Driven by.** Request body. See [dialects.md](dialects.md), [adapters.md](adapters.md).

### 3. Audit trail opened

- **Does.** `run_chat_completion` mints the request id and starts a `Trail`
  (`audit_http.py`); later stages add to it through `audit.note`. Model, messages,
  `metadata` and extension hints (`cache_slot`, `x_colibri_ignore_leading_stop`) are
  split off; only fields the client set are forwarded.
- **Refuses.** Nothing.
- **Driven by.** `audit:`. Off: no trail, no events.

### 4. Access, request class and addressed model

- **Does.** `resolve_request_access` resolves the caller's access layers (`access:`) to
  one set of rules. Then `_declare` (server). With `policy_routing:`, reads the routing attributes
  off the headers and selects the routing policy first, for its class floor. Then
  `request_class.declare` validates the declared class and operation. Last, the addressed
  `model` is checked against the caller's access rules.
- **Refuses.** `400 class_refused` (malformed, conflicting header vs metadata, unknown
  class, no class and no default); `403 class_refused` (class the caller may not send,
  vaulted class, routing policy the caller may not select: `policy_from: forbidden`);
  `403 policy_denied` (the access rules do not allow the addressed model).
- **Driven by.** Headers `X-Data-Class`, `X-Operation`, or body `metadata.data_class`,
  `metadata.operation`; `policy:` (classes, `default_class`, principals); `auth`
  `allowed_classes` when no policy; `policy_routing:` attributes and policies; `access:`
  ([access.md](access.md)). Never forwarded upstream.

### 5. Request fallbacks and quota

- **Does.** Reads the fallbacks the caller named (header `X-RouteLLM-Fallbacks`, or
  `metadata.fallbacks`; [request-fallbacks.md](request-fallbacks.md)). Estimates the prompt
  tokens and asks the quota whether the caller may proceed. Then the access rules' fixed
  request parameters are applied.
- **Refuses.** `400 fallback_invalid` (malformed list, header and metadata differ, unknown
  name); `429 quota:rate`, `429 quota:budget`, `429 quota:group_budget` (with `Retry-After`
  when known); `503 quota:unavailable` (the quota store cannot be read).
- **Driven by.** `quota:` with the `budget` and `rate_limit` of the caller's access layers
  ([quotas.md](quotas.md)). Absent: no check.

### 6. Fallbacks admitted, model name

- **Does.** `Controller.acompletion` first checks that the caller may name fallbacks at
  all, and that every name is a configured tier, endpoint or group
  (`request_fallbacks.admit`). It then parses `model` into tier, router, threshold
  (`_parse_model_name`): `<tier>:router-<r>-<thr>`, `router-<r>-<thr>`,
  `router-<tier>`, `<tier>`.
- **Refuses.** `403 fallback_denied` (no policy, no principal, or the principal's
  `fallbacks` permission does not cover a name); `400 fallback_invalid`; `400
  routing_error` (malformed name, threshold outside [0, 1], unknown tier).
- **Driven by.** Body `model` (or the dialect's URL path); `tiers:`; `policy:` principals
  `fallbacks`. See [Model names](../README.md#model-names).

### 7. Video preprocess, then audio transcription

- **Does.** Video first (`_video_for`, `video.preprocess`), then audio
  (`_transcriber_for`, `transcription.transcribe`). Both rewrite the messages, so the
  router, requirements and cache key see text. Config is the ADDRESSED tier's (or the
  global section), read before any intent or policy re-route. Class used: the declared
  one; the decision step has not run yet.
- **Refuses.** Video: `400 video` (`video_not_configured`, `video_refused`, part shape
  not accepted), `502`/`504` when the service fails. Audio: `400`/`413 transcription`
  for a bad part, `502`/`504` when the transcriber fails. `403 policy_denied`: class is
  `redact` or `block` and the processor is not `local`.
- **Driven by.** `video:`, `transcriber:` (global, per-tier override); header
  `X-RouteLLM-Transcribe-Language`. Mode `passthrough` or nothing configured for audio:
  parts stay, and stage 12 needs a leaf with the capability.

### 8. Requirements derived

- **Does.** `requirements.derive`: what the request needs (vision, audio, video, tools,
  context size, ...) from the messages and params. Prompt text for routers extracted.
- **Refuses.** Nothing (never raises). Refusal on unmet needs happens in stage 12.
- **Driven by.** The request itself; `audio_tokens_per_second`. See
  [Capabilities](../README.md#capabilities).

### 9. Decision step

- **Does.** `_decide` (`decision/classifier.py`): declared class, sticky floor, then
  recognizers over the whole conversation; a recognizer hit, or a known class already at
  the strictest level, answers without a model call. Else the classifier endpoint is
  asked, through the controller's resilience and its own timeout. Strictest source wins;
  no source lowers the class.
- **Refuses.** `400 routing_error` only with `on_error: refuse`. Otherwise a failure
  becomes the most restrictive class, recorded as `error` on the Decision.
- **Driven by.** `decision:`. Absent: skipped, no call.

### 10. Policy routing

- **Does.** `_policy_route` (`policy_routing.select`): routing policy from the key
  attribute (bound to the caller); effective class = strictest of policy floor,
  declared, decision; a request addressed to an `entry` tier moves to the first matching
  rule's tier, else `else`. Records `path[0]["policy_routing"]`.
- **Refuses.** `403 policy_denied`: policy the caller may not select; rule target outside
  the policy's `tiers` with no `fallback`; directly addressed tier outside `tiers`; class
  not in the policy file.
- **Driven by.** `policy_routing:`; headers per attribute (default `X-Route-<Name>`);
  `policy:` principals `projects`. Absent: skipped, tier unchanged.

### 11. Entry-tier check, fallback class check, session steer

- **Does.** `_check_entry_tier` (`class_tiers.check_entry_tier`): the tier about to be
  entered must be one of the effective class's tiers. Effective class then rides on the
  requirements, so every later candidate check holds to it. Then each fallback the
  request named is held to the now-final class (`request_fallbacks.check_policy`), so a
  refused one stops the request before any router or upstream call. Last, the session
  steer starts (`_steer`): it reads the session id and the caller and class it is keyed
  on.
- **Refuses.** `403 policy_denied` (class not in policy, or tier not allowed; a flat pair
  counts as no tier); `403 fallback_denied` (a named tier, endpoint or group the class,
  the routing policy's tags or an egress gate refuses).
- **Driven by.** `policy:` classes `tiers`; `session_affinity:` (absent: no steer;
  [sessions.md](sessions.md)); header `X-RouteLLM-Session` or `metadata.session_id`, and
  `X-RouteLLM-Session-Affinity` to opt one request out. No policy: the class checks are
  skipped.

### 12. Route

`_route`, in this order:

1. **Traffic rule** (`traffic_manager.match`): a matching rule hands a flat pair and skips
   steps 2-4. The server builds its rules from `traffic:` ([traffic.md](traffic.md)); the
   path records `pair_from: traffic_rule` and the rule's name or index.
2. **Intent tier** (`_apply_intent_tier`): an `intents:` middleware may name a tier.
   Honoured only when the addressed tier accepts intent routing (`default`, or
   `intent_routing: true`) and, under a policy, the class lists that tier; otherwise
   recorded as `intent_ignored`. A detector that cannot decide is recorded as
   `intent_unavailable` and the addressed tier stands. A detector whose endpoint the class
   or a gate refuses is not asked.
3. **Middleware pair** (`_get_model_pair_for_prompt`): a middleware returning a pair
   bypasses the tree (the server's intent middleware returns none); the path records
   `pair_from: middleware`.
4. **Tier walk** (`routing.resolve_tier`), per level:
   - router and threshold: first hit of tier's own, parent level's, request's (model
     name), controller default (`--routers` first entry, `--default-threshold`);
     recorded as `router_from` / `threshold_from`;
   - both sides checked (`_can_serve`: class reach and jurisdiction, routing policy
     `deny_tags`, egress gates, then capabilities) BEFORE the router runs; one side
     fails: other side taken, no router call, `capability_forced`;
   - otherwise router scores the prompt, strong side when win rate clears threshold; a
     router whose embedding endpoint or upstream the class may not reach is skipped, weak
     side taken (`gate: gate:router`);
   - a session bound to a side (`session_affinity:`) takes that side in place of the
     router, only when the side passes the same checks (`steer.wrap`);
   - a side that is a tier is recursed into. Depth is capped at load (`MAX_TIER_DEPTH`
     4, no cycles), not per request;
   - a side that is a weighted endpoint group resolves to one member drawn by weight
     (`group_order`), recorded as `group` on the path entry.

   No tier (flat form, no `default` tier) or a bypassing pair: same check and router
   call once over the pair.

- **Refuses.** `400 routing_error`: neither side can serve a capability, middleware
  names an unknown tier, no tier and no flat pair, unknown router. `403 policy_denied`:
  neither side passes the class or a gate (`policy:`/`gate:` reason).
- **Driven by.** `tiers:` (`router`, `threshold`, `strong`, `weak`, selectors,
  `intent_routing`), `endpoints:` (capabilities, tags, `reach`, `jur`), `intents:`,
  `egress_gates:`, `embeddings:`; `--routers`, `--default-threshold`.

### 13. Candidate list

- **Does.** `_models_to_try`: canary (when it fires and may serve), the pick, the rest of
  the pick's candidate pool or group, the sibling (other side of the final level; a tier
  sibling descended by `weak`, no router), then the sibling's pool or group. A session
  bound to a pool member moves it to the front of its side (`steer.settle`). Every fallback candidate is
  checked once here (`_walkable` -> `_can_serve`); a dropped one is noted
  (`egress_gate_denied` on the path). The canary comes from `canary:`
  ([traffic.md](traffic.md)).
- **Refuses.** Nothing here; the reasons feed the final error in stage 16.
- **Driven by.** `tiers:` selector pools ([Candidate pools](../README.md#candidate-pools)),
  endpoint groups ([keys-and-groups.md](keys-and-groups.md)), `canary:`, `policy:`,
  `egress_gates:`, `policy_routing` `deny_tags`.

### 14. Cache lookup

- **Does.** After routing, before any upstream call. Key: last message, routed name
  (canary or pick, not the endpoint that later answers), params plus conversation
  digest, namespace = digest of principal and effective class. Hit: trace written
  (`cached: true`), path attached, returned; no shadow, no upstream call.
- **Skipped.** Streams; class whose `cache:` is `none` or treatment not `raw`; a request a
  transform `selects`. Semantic match only when enabled and the class may reach the
  embedding endpoint.
- **Refuses.** Nothing.
- **Driven by.** `cache:` (absent: no cache); `policy:` class `cache`.

### 15. Shadow comparison

- **Does.** Cache miss only. `comparison.plan` picks shadow models (header, experiment,
  tier sampling), drops class-refused ones, launches background tasks BEFORE the primary
  call. They never touch the client response or the cache.
- **Refuses.** Nothing.
- **Driven by.** `comparison:`; header `X-RouteLLM-Compare` (unless `allow_header: false`).

### 16. Candidate walk

For each candidate, in order:

1. **Key and cooling skip** (`target_walk.attempts`): an endpoint with several `keys:` is
   walked key by key (a key the caller's access rules deny is left out); an endpoint or
   key in rate-limit cooldown is skipped with no call, noted on `walk`. A key-scoped
   failure moves to the next key, any other leaves the endpoint.
2. **Call params** (`_endpoint_call_params`): registry credentials; a load balancer on the
   name picks a target the class may use; extension hints only for endpoints listing
   them; **KV slot pinning**: the caller's session mapped to a `cache_slot` (LRU) on an
   endpoint with `kv_slots:`.
3. **Concurrency slot** (`_take_slot`): an endpoint at its `max_concurrency` is skipped,
   noted on `walk` as `saturated`. This is not an upstream failure: never retried, never
   counted by the breaker, never cools.
4. **Transforms forward** (`transform.forward_call`): redactor first, then `transforms:`;
   once per candidate, before resilience, so retries resend the same transformed call.
   A `redact` class with no redactor loaded may only reach a local-only leaf. Provider
   prompt-cache markers are then injected where `prompt_cache.auto_inject` asks
   ([prompt-caching.md](prompt-caching.md)).
5. **Upstream call** (`resilience.wrap_acompletion`): breaker check, per-attempt timeout
   (endpoint `timeout_ms` over `resilience.timeout_ms`), retries with backoff on
   `retry_on_codes`; with cooldown on a 429 starts cooling and moves to the next
   candidate. A credential, quota, model-access or refused-payment failure is never
   retried in place nor counted by the breaker ([resilience.md](resilience.md)). The
   provider SDK's own retries are switched off. A stream is also bounded by its
   time-to-first-token cutoff (`ttft_timeout_ms`). Inside each attempt `_request_with_payment` pays a 402 once and retries it
   (gateway configured and endpoint `pay: true`). Outbound headers end with the hop header.
   A stream's first chunk is read inside this same call (see
   [Streamed responses](#streamed-responses)).
6. Any failure but `TransformError`: next candidate; after the last routed one, the
   request's own named fallbacks, each walked as a routed tier or endpoint is, each
   candidate already tried skipped. A named fallback never binds a session.

- **Refuses.** `500 transform_failed` (a transform raised; no fallback, nothing sent);
  `403 policy_denied` (no load-balancer target allowed, or walk ended with candidates
  dropped for class or gate); `503 endpoints_cooling` with `Retry-After` (every
  candidate cooling); `503 endpoints_saturated` with `Retry-After` (every candidate cooling
  or at its concurrency limit, none failed); `502 first_token_timeout` (the last candidate
  ended on a stream's first-token cutoff); `400 routing_error` (every candidate refused a
  request parameter before anything was sent); `502 provider_error` (last upstream error,
  generic body).
- **Driven by.** `resilience:`, `endpoints:` (`timeout_ms`, `kv_slots`, `extensions`,
  `pay`, `max_payment`, `keys`, `max_concurrency`, `ttft_timeout_ms`), `redact:`,
  `transforms:`; flags `--payment-provider`, `--max-payment`, `--payment-budget`,
  `--wallet-key-env`; session from header `X-RouteLLM-Session` or `metadata.session_id`.

### 17. After a non-stream answer

Order in `acompletion`: canary validation (canary only; failure tries the next
candidate) -> cache store (when the lookup was allowed) -> trace (transformed prompt and
raw reply) -> a bound session recorded -> inverse transforms -> decision path attached
(`_hidden_params`). Cache and
trace hold the upstream's form; only the client copy is restored.

- **Driven by.** `cache:`, `traces:`, `transforms:` / `redact:`.

### 18. Response and audit

- **Does.** Server reads the path and sets `x-colibri-queue-wait-ms` when the upstream
  reported one. It prices the answer (`cost_usd`, `baseline_cost_usd`), charges the
  caller's quota with it, and puts the path in the `x-routellm-path` header on every
  routed response, streamed or not. A non-stream chat body also carries `routellm.path`
  and the two costs. Then it writes the audit event and returns.
- **Refuses.** `503` when the audit write fails and a `policy:` is loaded (answer
  withheld). No policy: failure logged, request served.
- **Driven by.** `audit:`; required under `policy:`.

## Streamed responses

- **Cache.** Never read, never stored.
- **First-chunk commit.** `RoutedStream.open` reads the first chunk inside the
  resilience-wrapped call. A failure before it is an ordinary candidate failure: retry,
  then next candidate or sibling. After it the leaf is committed: a later failure
  becomes an `error` event (SSE) or the dialect's stream error frame, no `[DONE]`, no
  fallback.
- **Breaker.** Success deferred to the stream's end (`record_stream_end`); a mid-stream
  rate limit starts cooldown there.
- **Transforms.** Restored per chunk (`applied.stream_restore()`).
- **Trace.** Written at stream end, off the event loop, from the chunks as sent; a
  failed stream records none.
- **Audit.** `decision` event once the route is final, before the first byte; a failed
  write under a policy closes the upstream and answers `503`. `outcome` event at the end
  (`served`, or `failed` with `stream_error` / `client_disconnect`); it can only be
  logged on failure.
- **Path.** `x-routellm-path` header on the chat route and the dialects alike; the chat
  body of a stream carries no `routellm` key.
- **Cost.** Priced at the stream's end from the usage the upstream reported (the gateway
  asks for usage on every streamed call); it goes to the audit `outcome` event, the
  quota and the trace.
- **Slot.** The endpoint's concurrency slot is held until the stream ends or closes.
- **Cutoff.** Without a first content chunk inside `ttft_timeout_ms` the attempt fails as
  `first_token_timeout` and the walk moves on.

## Synchronous `Controller.completion`

Same stages as the server path from 6 to 14 and 16 to 17, in the same order, except as
listed. Differences:

- No request fallbacks, no session steer, no shadow comparison, no payment retry, no
  concurrency slot, no extension hints or KV slot pinning, no first-token cutoff. The
  canary is validated as on the async path.
- Decision step runs on its own event loop (a worker thread when one is already
  running).
- `resilience.wrap_completion`: retries and breaker, no per-attempt timeout (litellm's
  own applies).
- Stream: provider stream returned as is, no first-chunk read, so no sibling takeover
  on a first-read failure; breaker counts the open as success; no trace.
- No server stages (1-5, 18): auth, request class, quota and audit belong to the server.
  Caller passes `declared_class`, `principal`, `attributes` itself. The access rules of the
  principal are still applied.

## Per-process state

In memory, one copy per server process (each `--workers` process its own); a restart
clears it:

- circuit breakers and rate-limit cooldowns (`Resilience`);
- KV slot assignments (`Extensions`, LRU per endpoint);
- decision sticky floors (`decision.sticky`);
- comparison budget and concurrency counts;
- payment budget (`--payment-budget`);
- session bindings (`session_affinity:`);
- per-endpoint concurrency slots;
- load-balancer rotation, per-model request counts.

The `state:` section names where some of this lives; with the default `memory` backend
nothing is shared between processes ([state.md](state.md)).

On disk, shared by whoever opens the same path: response cache (`cache.db_path`),
traces (`traces.trace_dir`), audit file (`audit.path`), quota counters (`quota.path`).

## Refusals by status

| Status | Audit `reason` | Stage | Cause |
|---|---|---|---|
| 400 | `class_refused` | 4 | malformed, conflicting or unknown class |
| 400 | `fallback_invalid` | 5, 6 | malformed request fallback list, or an unknown name |
| 400 | `routing_error` | 6, 9, 12, 16 | model name, decision `on_error: refuse`, no side can serve, unknown tier, every candidate refused a request parameter |
| 400 | `video`, `transcription` | 7 | bad media part, video not configured or refused |
| 401 | `unauthorized` | 1 | missing or unknown key |
| 403 | `client_not_listed` | 1 | client header names an unlisted client |
| 403 | `auth:groups_overflow` | 1 | OIDC group-claim overflow with no local group mapping |
| 403 | `class_refused` | 4 | class not allowed for caller, vaulted, routing policy forbidden |
| 403 | `policy_denied` | 4, 7, 10, 11, 12, 16 | addressed model not allowed, non-local processor, routing policy tier, class entry tier, class or gate on every side or candidate |
| 403 | `fallback_denied` | 6, 11 | request fallbacks not permitted, or a named fallback the class or a gate refuses |
| 413 | `transcription` | 7 | audio part too large |
| 422 | `invalid_request` | 2 | body validation (chat route) |
| 429 | `quota:rate`, `quota:budget`, `quota:group_budget` | 5 | rate limit or budget reached; `Retry-After` when known |
| 500 | `transform_failed` | 16 | a transform raised; nothing sent |
| 502 | `provider_error` | 16 | upstream failed on every candidate |
| 502 | `first_token_timeout` | 16 | the last candidate ended on a stream's first-token cutoff |
| 502, 504 | `video`, `transcription` | 7 | media service failed |
| 503 | `endpoints_cooling` | 16 | every candidate cooling; `Retry-After` set |
| 503 | `endpoints_saturated` | 16 | every candidate cooling or at its concurrency limit; `Retry-After` set |
| 503 | `quota:unavailable` | 5 | the quota store cannot be read |
| 503 | none (event not written) | 18 | audit write failed under a policy |
| 508 | `loop_detected` | 1 | `X-RouteLLM-Hop` present |
