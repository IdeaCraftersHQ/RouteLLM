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

Clients of other APIs reach the same pipeline through their own
routes ([dialects.md](dialects.md)): Ollama `POST /api/embed`, Cohere
`POST /v2/embed` and `/v1/embed`, Gemini `models/{model}:embedContent`
and `:batchEmbedContents`.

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

An Ollama embedding endpoint uses the `ollama/` prefix (or
`custom_llm_provider: ollama`): `model: ollama/nomic-embed-text` calls
the server's `/api/embed`. litellm's `ollama_chat/` provider has no
embeddings, so an endpoint on it that declares `embeddings: true`, or
is named as the gateway's own embedding endpoint, is refused when the
config loads, with an error naming the endpoint and the prefix to use.
A call whose model is known only when it is made (a library load
balancer's raw target) is refused the same way with `400`, before
anything is sent, and never counts against the endpoint.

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

Any other field is ignored and not forwarded (a client of this route
cannot send provider-specific parameters; see below for the dialect
routes). `dimensions` goes through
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
supports it. Every answer, on this route and the dialect routes, carries the
decision path in the `x-routellm-path` response header (JSON list). On
`/v1/embeddings` a top-level `routellm` key also carries `path`, `cost_usd` and
`baseline_cost_usd` (always null here); OpenAI clients ignore it.

## Provider parameters on the dialect routes

Some fields of a provider's own embeddings API change the vector and
have no OpenAI field: Cohere `input_type` and `max_tokens`, Gemini
`taskType` and `title`. The Cohere and Gemini routes never drop them.
They are sent to the endpoint when its model is of that provider
(litellm provider `cohere`, `gemini`; litellm carries them under the
provider's own names, see the table below for hosted models), and
otherwise the request is refused with `400`,
naming the field, the endpoint and its model, before anything is sent
(audited `routing_error`). A field that only matters for an input over
the model's limit (Cohere `truncate`) is sent to that provider and
dropped for any other: routellm never truncates, the upstream handles an
over-long input its own way.

A provider's model hosted by another platform is recognised only where
litellm sends the field to it unchanged:

| Endpoint model | Treated as | Why |
|---|---|---|
| `bedrock/cohere.embed-...` (any region prefix) | Cohere, without `max_tokens` | litellm sends Cohere's own body: `input_type`, `truncate`, `output_dimension` arrive as sent; `max_tokens` is dropped, so it is refused |
| `azure_ai/...`, `azure/...` (Cohere models) | not Cohere: fields refused | litellm sends the OpenAI embeddings body with the fields added as is; Azure's model inference API documents its own `input_type` values (`text`, `query`, `document`), so Cohere's would not mean the same |
| `vertex_ai/...` (Google text embedding models) | not Gemini: fields refused | litellm needs `google-auth`, which the base install does not carry, so what it sends was not verified |

A Cohere model on Bedrock reports no billed units in its answer, so
its usage is recorded as not reported (below).

```yaml
endpoints:
  cohere-embed:
    model: cohere/embed-v4.0
    api_key_env: COHERE_API_KEY
    capabilities: {embeddings: true}
```

A Cohere model needs `input_type` (Cohere's API reference requires it
for v3 and newer models). On the Cohere routes, a request to a Cohere
endpoint without it, or with it null, is refused with `400` naming
`input_type`: litellm would otherwise send `search_document` on the
client's behalf, which picks the vector's purpose for it. A plain
`/v1/embeddings` request has no such field; to a Cohere endpoint
litellm always sends `input_type: search_document`, so those vectors
are document-side vectors.

## A Gemini batch in groups

A `batchEmbedContents` request whose entries differ in `taskType`,
`title` or `outputDimensionality` cannot be one upstream call, which
takes one value of each. The route groups the entries that share all
three, and the pipeline makes one call per group on the same endpoint,
in order of each group's first entry, then answers the vectors in the
client's order. To the client it is one request:

- **Checks**: the class, tier, reach, gates and decision step run once
  over the whole input (every group goes to the same endpoint); every
  group's provider fields are checked before the first call, so a
  refusal sends nothing.
- **Failure**: when a call fails, the request fails with one error in
  Gemini's shape and no vectors, even if earlier groups were served;
  later groups are not sent.
- **Quota, cost, audit**: one admission, one ledger request and one
  audit event, whose tokens and cost are the sum over every call made,
  including calls already served when a later one failed (that spend is
  real). The answer's path (`x-routellm-path`) carries `parts`, the
  number of calls.
- **Bound**: at most 8 groups per request; more is refused with `400`
  naming the bound, before anything is sent.

## Usage the upstream did not report

Cost, quota and audit record the input tokens the upstream reported, and
nothing when it reported none: litellm's own count of the input is never
recorded in its place. Two cases reach that rule:

- a Gemini upstream (`gemini/`): litellm never reads the answer's
  `usageMetadata`, so routellm has no count from Gemini at all;
- a Cohere upstream (`cohere/`) whose answer has no
  `meta.billed_units`.

Such a request is recorded with `tokens_in` and `cost_usd` null in its
audit event and counts on the ledger and the quota as a request and as
`unpriced` ([quotas.md](quotas.md)). How that interacts with budgets:

- Legacy `policy:` `budget_usd` ignores unpriced requests: bound them with
  `requests_per_minute`.
- An `access:` budget with `usd` and no `requests` refuses the caller's next
  request with `429` once the period holds an unpriced one, and refuses an
  endpoint with no price at all up front (`403 access:budget_unpriced`). Add
  `requests` to that budget to count such traffic instead.
- `access.on_missing_usage` does not estimate embeddings (the route hands the
  estimator no text), so a priced endpoint's usage-less answer stays unpriced.
  A `free: true` endpoint, or a zero `price:`, settles it at `cost_usd: 0`.

The answer carries
no count: no `usageMetadata` on the Gemini routes, no `billed_units` on
the Cohere routes, and `usage` of 0 on `/v1/embeddings` (whose shape requires
the field). An OpenAI-compatible
upstream that leaves `usage` out of its answer reaches routellm as 0
tokens, which cannot be told from a reported 0; it is recorded as 0.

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

- **Authentication**: resolves through `auth:` (`keys_file`,
  `service_keys_db`, `oidc`): `Authorization: Bearer` on `/v1/embeddings`,
  Cohere and Ollama; `x-goog-api-key` or `?key=` on Gemini.
- **Data class**: `X-Data-Class` (or the policy's default) is
  validated as on chat; with a `decision:` section the decision step
  reads the input text (all inputs, one per line) and may make the
  class stricter. Token-array input has no text to read, so it is
  refused with `400` when a decision step is configured.
- **Class policy and `access:`**: a named tier must be one of the class's
  `tiers`; the addressed model and chosen endpoint (and key) must pass
  `access:` (`classes`, `models`, `providers`, `credentials`,
  `deny.price_over`), the class's reach and jurisdiction, the routing
  policy's tag denials and every egress gate. A refusal is `403` with the
  same `access:...`, `policy:<class>:...`, `gate:<name>:...` or tier message
  chat gives, and nothing is sent upstream.
- **Redaction**: a class whose treatment is `redact` embeds on a
  `local` endpoint only, else `403 redact:<class>:aux_not_local`. The
  input is never redacted: the vector of redacted text is not the
  vector of the text, so a redacted embedding would be silently wrong.
  This is the rule every auxiliary call carrying a redact class's
  content already follows.
- **Quota and spend ledger**: caller and group-pool budgets (`usd`,
  `requests`, `tokens`) and rate limits (RPM, and TPM with an input-token
  estimate reserved up front and reconciled on completion) admit the request
  before anything is sent; tokens and cost are charged to the quota store
  and the spend ledger ([access.md](access.md), [quotas.md](quotas.md)).
- **Cost**: the input tokens the upstream reports, at the endpoint's
  price; set `output: 0` in `price:`. Missing usage follows the rules
  above.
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

Not applied: response caching, session affinity, `access:` `params`, request
transforms and streaming. Embeddings are not cached, take no part in sessions,
and are answered in one body.

---

**Next:** [access.md](access.md) to scope who may embed what; [quotas.md](quotas.md) for
budgets on embedding traffic. · [Docs index](README.md)
