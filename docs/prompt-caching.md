# Provider prompt caching

Several providers cache a long prompt prefix and bill a repeat of it at a
lower rate. Some cache only what the request marks: an Anthropic-style
`cache_control: {"type": "ephemeral"}` on a system block, a content block, a
tool call, a tool result or a tool definition caches the prompt up to and
including that block. Others cache on their own and only report the cached
token count.

routellm sits between the client and the provider. It forwards a caller's
markers, can add one on endpoints that ask for it, and records the cache
token counts the provider reports.

What follows was measured against the litellm version `pyproject.toml`
pins (1.106.x), by capturing the body litellm sends to a loopback fake
upstream; `routellm/tests/test_prompt_cache.py` pins every row, so a
litellm upgrade that changes one fails there.

## What reaches the provider

### Client dialects

Every dialect that can carry a marker keeps it into the internal chat
request, as a `cache_control` key on the block it was on.

| Dialect | Marker | In the chat request |
|---------|--------|---------------------|
| `/v1/chat/completions` | `cache_control` on a message, a content part, a tool call or a tool | forwarded as sent (messages and tools are open dicts) |
| Anthropic Messages (`/v1/messages`) | `cache_control` on a system block, `text`, `image`, `document`, `tool_use`, `tool_result` block or a tool | on the system part, content part, tool call, `role: tool` message or tool |
| Bedrock InvokeModel, Anthropic body | as Anthropic Messages | as Anthropic Messages |
| Bedrock Converse | a `cachePoint` block in `system`, `messages` or `toolConfig.tools` | `cache_control` on the block before it; a `cachePoint` with nothing before it is ignored. System text with a point stays separate text parts instead of being joined |
| OpenAI Responses | none (`prompt_cache_key` is accepted and ignored) | |
| Gemini, Ollama, Cohere, completions | none | |

Anthropic's top-level `cache_control` (automatic caching) is not carried:
the chat request has no field for it.

Other layers between the dialect and litellm:

- Request validation keeps nested message and tool shapes as they are.
- `drop_params` acts on top-level params only; a marker is never dropped.
- Audio transcription and video preprocessing replace a part with text
  (and frames): a marker on the replaced part moves to its transcript part,
  or to the last part a video becomes.
- Redaction keeps markers on messages and content parts as they are, and
  shape-checks a marker on a tool or a tool call (`type: ephemeral`, an
  optional `ttl` of `5m` or `1h`); anything else there refuses the request.

### Provider families

| Family (litellm prefix) | Markers on system, parts, tool calls, tool results, tools | Usage reports |
|-------------------------|------------------------------------------------------------|---------------|
| `anthropic/` | forwarded | reads and writes |
| `bedrock/invoke/` (Claude) | forwarded | reads and writes |
| `bedrock/` Converse (Claude) | translated to `cachePoint` blocks, for models litellm's cost map lists with prompt caching (Claude 3.7, Sonnet 4, ...); dropped for others (Claude 3.5 Sonnet v1) | reads and writes |
| `openai/` on a non-OpenAI `api_base` (vLLM, llama.cpp, a gateway) | forwarded verbatim; whether the server uses them is the server's business | what the server sends |
| `openrouter/` | forwarded verbatim | what OpenRouter sends |
| `openai/` on OpenAI itself | stripped by litellm (OpenAI caches long prefixes on its own) | reads |
| `gemini/` | dropped from the request; on a prompt long enough for context caching litellm instead looks up and creates a `cachedContents` resource, extra API calls before the request | reads |
| `ollama_chat/` | message markers dropped (content is flattened to a string); a tool's marker is sent inside the tool | none |
| `ollama/` | dropped; tool definitions, marker included, are rendered into the prompt text | none |

litellm adds no marker of its own: its automatic injection
(`enable_anthropic_prompt_caching`) is off by default and routellm does not
turn it on.

## Adding a marker: `prompt_cache.auto_inject`

```yaml
endpoints:
  claude:
    model: anthropic/claude-sonnet-4-5
    api_key_env: ANTHROPIC_API_KEY
    prompt_cache:
      auto_inject: true      # default false; unknown keys are refused
```

On an endpoint with `auto_inject: true`, a call that carries no marker
anywhere gets one `cache_control: {"type": "ephemeral"}`:

1. on the last block of the leading run of system messages (a string system
   prompt becomes one marked text part); a system message later in the
   conversation is not part of the prefix and is not marked;
2. else, with no system prompt, on the last tool definition;
3. else nowhere.

The marker is added per attempt, where a routed request's call to each leaf
it tries is made, after the leaf is chosen and after the request transforms
ran (shadow and compare calls get none). A fallback to an endpoint without
the option goes out unmodified, and so does a call on the opted-in endpoint
when:

- the caller marked anything itself (its own caching strategy is kept);
- the request's effective class has the `redact` treatment (see below);
- the provider family takes no marker: only `anthropic/`, `bedrock/`,
  `openrouter/` and an `openai/` model on a non-OpenAI `api_base` get one.
  An `openai/` gateway that rejects unknown keys in content parts should not
  set the option.

The marker is added after the response-cache lookup, so it is not part of
the response cache key, and the trace records the prompt text, which the
marker does not change.

## Redaction

A redacted request goes upstream with placeholders (`[[PERSON_1]]`) in place
of personal data. By default a placeholder's number is never reused for the
same principal, so the same prefix redacts to different text on every
request: a provider cache built on one request is missed by the next as soon
as the prefix holds anything the redactor replaces. The Python
`Redactor(..., stable_across_requests=True)` keeps one placeholder per value
within a conversation; the server's `redact:` section does not accept that key
yet (a startup error), so server-redacted requests always use per-request
placeholders.

A caller's markers are forwarded under redaction as above. `auto_inject`
never adds one to a request whose class has the `redact` treatment: the
guard reads the effective class's treatment from the loaded policy (the
same one the redact transform reads), whatever the reach of the leaf.

## The response cache

routellm's own response cache is a different thing: a hit is answered
without calling any provider. Its key digests the whole conversation, the
caller's markers included, so two requests that differ only in their
markers do not share an answer. A request a transform rewrites (a redacted
one) is never served from it. On a hit, the token fields of the audit event
echo the stored response's usage and the event says `cache: hit`.

## Cache token counts

The counts the provider reports are read from litellm's usage: reads from
`prompt_tokens_details.cached_tokens` (else `cache_read_input_tokens`),
writes from `prompt_tokens_details.cache_write_tokens` (else
`prompt_tokens_details.cache_creation_tokens`, else
`cache_creation_input_tokens`). Each is null when the provider reported
none, 0 when it reported zero. Both are already counted inside
`prompt_tokens`.

| Where | Fields |
|-------|--------|
| Audit event, next to `tokens_in` / `tokens_out` (non-streamed `complete` event, and a stream's `outcome` event; null on its `decision` event) | `cache_read_tokens`, `cache_write_tokens` |
| Trace record, `routellm` block next to `cost_usd` | `cache_read_tokens`, `cache_write_tokens` |
| Anthropic Messages / Bedrock InvokeModel answers | `usage.cache_read_input_tokens`, `usage.cache_creation_input_tokens` (input tokens exclude both) |
| Bedrock Converse answers | `usage.cacheReadInputTokens` (`usage.inputTokens` excludes it) |
| OpenAI Responses answers | `usage.input_tokens_details.cached_tokens` |
| Cohere v2 Chat answers | `usage.cached_tokens`, when reported |
| `/v1/chat/completions` answers | the usage litellm returns, unchanged |

The gateway asks every streamed call for usage
(`stream_options.include_usage`), so a stream's cached tokens are
counted whether or not its client asked; a client that did not ask never
reads the usage chunk. A provider that sends no usage reports none.

## Cost

`cost_usd` and `baseline_cost_usd` price cached prompt tokens at their own
rates (USD per 1M tokens):

```
(prompt - reads - writes) * input + reads * cache_read
  + writes * cache_write + completion * output
```

Each side uses its own endpoint's rates: the endpoint that served for
`cost_usd`, the baseline endpoint for `baseline_cost_usd`. The same holds
for a stream (priced from the usage of its final chunk), the trace record,
comparison calls, the cost ledger, the spend ledger and quota budgets.

With `access:` (`on_missing_usage: estimate`, the default), an upstream that
omits `prompt_tokens` or `completion_tokens` has the missing side estimated
(see [access.md](access.md#missing-usage-on_missing_usage-usage_estimator)).
Cache counts are never estimated: reported ones keep their rates, and an
estimated `prompt_tokens` has no cache split, so all of it is priced at `input`.

Where the rates come from:

- the endpoint's `price:` block, keys `cache_read`, `cache_write` and
  `cache_write_1h`, beside `input` and `output` (same rules: non-negative
  numbers);
- else the models.dev catalog record of the endpoint
  (`cost.cache_read` / `cost.cache_write`).

The endpoint's `price` (or `free: true`) is the whole source when it is set:
its unstated cache rates are not taken from the catalog.

**An unknown cache price falls back to the input price.** A read or write
whose rate neither source states is priced as an ordinary input token, as
are all of them on an endpoint with `free: true` (that is, at 0).

Anthropic (and Bedrock) report 5-minute and 1-hour cache writes separately;
litellm carries the split as
`prompt_tokens_details.cache_creation_token_details.ephemeral_1h_input_tokens`.
The 1-hour writes are priced at `cache_write_1h`, falling back to
`cache_write`, then to `input`. models.dev lists no 1-hour rate, so set it
on the endpoint when it matters:

```yaml
endpoints:
  claude:
    model: anthropic/claude-sonnet-4-5
    price: {input: 3.0, output: 15.0, cache_read: 0.3, cache_write: 3.75, cache_write_1h: 6.0}
```

Reads and writes are counted inside `prompt_tokens` by every provider family
litellm maps (Anthropic, Bedrock and Gemini have them added in or counted in
the prompt total; OpenAI-compatible servers report `cached_tokens` as part of
`prompt_tokens`). A provider whose reads plus writes exceed `prompt_tokens`
reported them beside it; the whole of `prompt_tokens` is then priced as
uncached input and the reads and writes on top, never a negative count.

---

**Next:** [Traces to quality runbook](runbooks/traces-to-quality.md) to route on measured
quality; [metrics.md](metrics.md) to watch cost. · [Docs index](README.md)
