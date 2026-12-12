# Tracing

Without tracing, the only record of how a request was routed is its
decision path: in the `x-routellm-path` response header, the response body,
the server log and the audit event. With `telemetry:` enabled, the server also
sends OpenTelemetry spans for each chat and embeddings request over OTLP/HTTP,
so the route, the router
scores, every upstream attempt and the fallback that served it show up
in your tracing backend next to the caller's own spans.

## Enable it

```sh
pip install 'routellm[telemetry]'
```

```yaml
telemetry:
  enabled: true
  service_name: routellm                        # resource `service.name`
  endpoint: http://collector:4318/v1/traces     # optional, see below
  headers_env: ROUTELLM_OTLP_HEADERS            # optional
  sample_ratio: 1.0
  capture_content: false
```

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `false` | Turn tracing on. |
| `service_name` | `routellm` | The `service.name` of every span. `OTEL_RESOURCE_ATTRIBUTES` adds to the resource. |
| `endpoint` | unset | The OTLP/HTTP traces URL, path included. Unset, the standard `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` / `OTEL_EXPORTER_OTLP_ENDPOINT` variables apply, else `http://localhost:4318/v1/traces`. |
| `headers_env` | unset | Name of an environment variable holding the OTLP headers as `key=value,key2=value2` (an auth token, say). The value never goes in the config. A name that is not set stops startup. Unset, `OTEL_EXPORTER_OTLP_HEADERS` applies. |
| `sample_ratio` | `1.0` | Share of new traces kept, 0 to 1. A request whose `traceparent` carries a sampling decision follows it. |
| `capture_content` | `false` | Record prompt and answer text on upstream spans. See [Content](#content). |

Only OTLP over HTTP (`http/protobuf`) is supported; there is no gRPC
exporter in the extra. Unknown keys are refused at startup, as for every
other section. With `enabled: true` and the extra not installed, the
server refuses to start and says what to install.

Without the section, or with `enabled: false`, nothing changes: the
server never imports OpenTelemetry and each instrumented step costs one
`None` check.

## The span tree

One trace per request. A request that fell back from `a` to `b`, under a
`decision:` section, looks like this:

```text
POST /v1/chat/completions            SERVER    http.response.status_code=200
│                                              routellm.endpoint=b  routellm.fallback_from=b
│                                              routellm.cost_usd=6e-06  gen_ai.usage.*=3
├── routellm.decide                  INTERNAL  routellm.decision.data_class=internal
├── routellm.route random            INTERNAL  routellm.tier=default  routellm.router.win_rate=0.81
│                                              routellm.router.picked=a  routellm.router.side=strong
├── chat openai/model-a              CLIENT    ERROR  routellm.attempt.outcome=failed
│                                              http.response.status_code=500  error.type=InternalServerError
└── chat openai/model-b              CLIENT    routellm.attempt.reason=fallback
                                               routellm.attempt.outcome=served  gen_ai.usage.*=3
```

- **Server span**: one per request, named `<method> <route>`. It ends
  when the response does; for a stream, when the stream does. A request
  carrying a W3C `traceparent` header joins the caller's trace. If
  something in front of the app has already opened a server span in the
  same process, this span is its `INTERNAL` child instead, so there is
  never more than one server span.
- **`routellm.decide`**: the decision step's classifier, when a
  `decision:` section is configured.
- **`routellm.route <router>`**: one per router call: each level of the
  tier walk that runs its router, and the flat pair. A level whose side
  was forced by a capability runs no router and has no span.
- **`chat <model>`**: one per upstream attempt, retries included. A
  stream's attempt span ends when the stream ends, with its final token
  counts. The attempt's trace context goes to the upstream in a
  `traceparent` header, so a RouteLLM behind this one (or any traced
  upstream) continues the trace.

A request refused before routing (a class the caller may not declare,
say) has the server span only.

`POST /v1/embeddings` has the same tree without a router span: the
server span, `routellm.decide` when configured, and one
`embeddings <model>` attempt span per upstream call. Both carry
`gen_ai.operation.name: embeddings`, and no input text is ever put on
them.

## Attributes

GenAI semantic-convention names where one exists, `routellm.*` for the
rest. An attribute with no value is left off.

Server span:

| Attribute | Value |
|-----------|-------|
| `http.request.method`, `http.route`, `http.response.status_code` | HTTP semantic conventions |
| `gen_ai.operation.name` | `chat`, or `embeddings` on `POST /v1/embeddings` |
| `gen_ai.request.model` | the model name the caller sent (a tier or router name) |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | the answer's token counts |
| `routellm.outcome` | `served`, `refused` (4xx) or `failed` (5xx) |
| `routellm.request_id` | the id the server logs and error bodies carry |
| `routellm.principal` | the authenticated principal, as in the audit event |
| `routellm.data_class`, `routellm.effective_class` | declared class; the class the request was held to |
| `routellm.entry_tier` | the tier routing entered |
| `routellm.endpoint` | the endpoint that answered |
| `routellm.cache.hit` | whether the answer came from the response cache |
| `routellm.sticky`, `routellm.sticky_reason` | session affinity outcome, when enabled |
| `routellm.capability_forced`, `routellm.capability_requirement` | a level's side was forced by what the request needs |
| `routellm.fallback_from` | set when the sibling, not the pick, answered |
| `routellm.request_fallback` | the request fallback that answered (request span) or that the attempt belongs to (attempt span); see [request-fallbacks.md](request-fallbacks.md) |
| `routellm.pair_from`, `routellm.traffic_rule` | a traffic rule (`traffic_rule`, with the rule's name or index) or a middleware chose the pair, not the tier tree |
| `routellm.canary` | the canary endpoint this request was sent to first |
| `routellm.cost_usd` | what the answer cost; 0 for a cache hit; absent when unpriced |
| `routellm.stream` | whether the response was streamed |

Status follows the HTTP conventions for a server span: `ERROR` for a 5xx
(with `error.type` set to the status code), unset otherwise, refusals
included; `routellm.outcome` tells a refusal apart.

Router span: `routellm.tier` (absent for a flat pair),
`routellm.router.name`, `routellm.router.threshold`,
`routellm.router.win_rate` (absent for a router that reports no score),
`routellm.router.picked`, `routellm.router.side` (`strong` or `weak`),
`routellm.router.gate` when a gate kept the router from seeing the
prompt, `routellm.router.sticky_side` when session affinity took the
side.

Decision span: `routellm.decision.data_class`, `.source`, `.intent`,
`.area`, `.confidence`. Never the classifier's free-text detail.

Attempt span:

| Attribute | Value |
|-----------|-------|
| `gen_ai.operation.name` | `chat`, or `embeddings` on `POST /v1/embeddings` |
| `gen_ai.request.model`, `gen_ai.provider.name` | the upstream model string, and its provider prefix |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | what the upstream reported |
| `routellm.endpoint` | the registry endpoint |
| `routellm.attempt.number` | 1 for the first call to this endpoint in the request, 2 for its first retry, ... |
| `routellm.attempt.reason` | `initial`, `retry` (same endpoint again) or `fallback` (another endpoint after a failure) |
| `routellm.attempt.after_error` | for a retry or fallback, the error type that caused it |
| `routellm.attempt.outcome` | `served`, `failed`, `timeout`, `cancelled` (the per-attempt timeout, or the caller went away, before an answer), `abandoned` (the caller left mid-stream), or `saturated` (no free slot under the endpoint's `max_concurrency`; no upstream call was made) |
| `routellm.attempt.failure_class` | on a failed attempt, its failure class (`timeout` for the per-attempt timeout, `cancelled` when the caller went away); see [resilience.md](resilience.md) |
| `http.response.status_code`, `error.type` | for a failed attempt: the upstream's status when it gave one, and the error type |

## Content

Spans carry no prompt or answer text by default. With
`capture_content: true`, an attempt span carries `gen_ai.input.messages`
(the messages as sent upstream, after any request transform such as
redaction) and `gen_ai.output.messages`, as JSON. The rule is the trace
store's (`traces.capture_content`): with a `policy:` loaded, text is
recorded only for a request whose effective class has treatment `raw`;
a `redact`, `block` or `vault` class, or a class the policy does not
know, never has text on a span.

Never on a span, whatever the setting: the session id, the `user` field,
API keys and bearer tokens, request headers, the decision step's detail.

## A collector

```yaml
# otel-collector.yaml
receivers:
  otlp:
    protocols:
      http:
        endpoint: 0.0.0.0:4318
processors:
  batch: {}
exporters:
  otlp:
    endpoint: tempo:4317
    tls:
      insecure: true
service:
  pipelines:
    traces:
      receivers: [otlp]
      processors: [batch]
      exporters: [otlp]
```

```yaml
# routellm config
telemetry:
  enabled: true
  endpoint: http://otel-collector:4318/v1/traces
```

## Not traced

- The synchronous `Controller.completion`; only the async path the
  server and every dialect adapter use (`Controller.acompletion`).
- `/v1/compare`, and the shadow calls of `comparison:`.
- The decision classifier's own upstream call, beyond its
  `routellm.decide` span; audio transcription and video preprocessing.
- Cache lookups as spans (the result is `routellm.cache.hit`), and
  endpoints skipped while rate-limit cooling (they make no call).

## Other instrumentation

Spans go to a tracer provider of the server's own, not the global one,
so enabling `telemetry:` switches on nothing else. LiteLLM emits no
spans and sends no `traceparent` unless its own `otel` callback is
configured; do not configure it alongside this section, or every
upstream call is reported twice. FastAPI releases that instrument
themselves do so only from a global tracer provider, which this server
never sets.

A `telemetry:` change takes effect on restart only: a config reload
(`SIGHUP`) logs that the section changed and keeps the running exporter
([deploy.md](deploy.md#reloading-the-config)).

---

**Next:** [performance.md](performance.md) for what each feature costs; [state.md](state.md)
for what is per process. · [Docs index](README.md)
