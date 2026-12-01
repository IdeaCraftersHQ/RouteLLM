# `POST /v1/embeddings`

The server answers the OpenAI embeddings request. The client names a
tier or an endpoint as `model`; the server sends the input to one
embedding model and applies everything a chat request gets around its
upstream call, except the router: an embedding has no strong/weak
decision, so no router runs.

```bash
curl -s http://127.0.0.1:6060/v1/embeddings \
  -H "Authorization: Bearer $ROUTELLM_KEY" \
  -H "X-Data-Class: internal" \
  -H "Content-Type: application/json" \
  -d '{"model": "embedder", "input": ["first text", "second text"]}'
```

Ollama clients reach the same pipeline through `POST /api/embed`
([dialects.md](dialects.md#ollama)).

## Declaring an embedding endpoint

An endpoint embeds when its `capabilities:` block says so:

```yaml
endpoints:
  embedder:
    model: openai/<your-embedding-model>
    api_base: http://127.0.0.1:11434/v1
    tags: [local]
    capabilities:
      embeddings: true
    price: {input: 0.02, output: 0}   # USD per 1M tokens; embeddings bill input only
```

Only the explicit block states it; the models.dev catalog does not. An
endpoint without it is refused with `400`, whatever its model is. A raw
model name that is not a registry endpoint is refused too.

The gateway's own embeddings (the `mf` and `sw_ranking` routers and the
semantic cache, see `embeddings.endpoint`) are a separate setting. The
same endpoint may serve both, but it is reachable on this route only
once it declares `embeddings: true`.

## Request and response

| Field | |
|---|---|
| `model` | an endpoint name, or a tier name (below) |
| `input` | a string, a list of strings, a token array, or a list of token arrays; never empty |
| `encoding_format` | `float` (default) or `base64` |
| `dimensions` | forwarded to the upstream |
| `user` | forwarded to the upstream |

Any other field is ignored and not forwarded. `dimensions` goes through
litellm, which refuses it for a model it does not know to take it (for
an `openai/` endpoint, any model but `text-embedding-3-*`). That refusal
happens before anything is sent: the request is answered `400`, naming
the parameter, the endpoint and its model, and no upstream or key is
called. An endpoint whose model does take it lists it in its `extra`:

```yaml
    extra: {allowed_openai_params: [dimensions]}
```

The answer is the OpenAI shape: `object: list`, one `data` entry per
input (`object: embedding`, `index`, `embedding`), the upstream's
`model`, and `usage` (`prompt_tokens`, `total_tokens`). The upstream is
always asked for floats; `encoding_format: base64` is encoded by the
server (little-endian float32, as OpenAI sends it), so every upstream
supports it. A top-level `routellm` key carries the path and the
`cost_usd`, as on a chat answer; OpenAI clients ignore it.

## A tier as `model`

A tier embeds through the one endpoint, among every endpoint it can
reach (both sides, nested tiers, pools, group members, the fallback
sibling), that declares `embeddings: true`. A tier reaching none, or
more than one, is refused with `400`: vectors of two models are not
comparable, so falling back from one to the other would change the
answer without saying so. Name the endpoint in that case.

The tier is still a policy scope: the request's class must be allowed
to enter it, exactly as on chat. The chosen endpoint is one of the
tier's own leaves, so a tier never sends input anywhere its own walk
could not.

`embeddings:true` is also a selector term, so a tier side can pick its
embedding endpoint by capability (`weak: {select: "embeddings:true
tag:local"}`). That is a startup choice among every configured
endpoint, the best ranked winning; the tier lookup above is a
per-request check among the tier's own leaves that refuses ambiguity.
The two do not replace each other.

## What applies

- **Authentication**: the bearer key, as on every route.
- **Data class**: `X-Data-Class` (or the policy's default) is
  validated as on chat; with a `decision:` section the decision step
  reads the input text (all inputs, one per line) and may make the
  class stricter. Token-array input has no text to read, so it is
  refused with `400` when a decision step is configured.
- **Class policy**: a named tier must be one of the class's `tiers`;
  the endpoint must be within the class's reach and jurisdiction, pass
  the routing policy's tag denials and every egress gate. A refusal is
  `403` with the same `policy:<class>:...`, `gate:<name>:...` or tier
  message chat gives, and nothing is sent upstream.
- **Redaction**: a class whose treatment is `redact` embeds on a
  `local` endpoint only, else `403 redact:<class>:aux_not_local`. The
  input is never redacted: the vector of redacted text is not the
  vector of the text, so a redacted embedding would be silently wrong.
  This is the rule every auxiliary call carrying a redact class's
  content already follows.
- **Quota**: the caller's rate and budget admit the request before
  anything else runs, and its cost is charged.
- **Cost**: the input tokens the upstream reports, at the endpoint's
  price; set `output: 0` in `price:`.
- **Audit**: one event with `route: embeddings`; the input appears only
  as `prompt_hmac`, the keyed digest of the inputs joined one per line
  (of the token ids as JSON for token input). `cache` is `bypass`.
- **Metrics and tracing**: the request series count it under its
  endpoint and tier; the request span and the upstream attempt span
  carry `gen_ai.operation.name: embeddings`. Input text is never put on
  a span.
- **Resilience**: retries, timeouts, the circuit breaker, rate-limit
  cooldown and the endpoint's `keys:` (a rate-limited or refused key
  hands over to the next) work as on chat. There is no fallback to
  another endpoint.

Not applied: response caching, session affinity, request transforms
and streaming. Embeddings are not cached, take no part in sessions, and
are answered in one body.
