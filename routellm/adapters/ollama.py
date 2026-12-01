"""Ollama native API: chat, generate, embed, tags, show and version under `/api/`.

For tools that speak Ollama's own API rather than its OpenAI-compatible
one. Inbound only: whatever routellm routes to upstream (a real Ollama
included) is independent of this dialect.

The mapping inverts the outbound one litellm does for an Ollama upstream
(`litellm/llms/ollama`: `num_predict` <-> `max_tokens`, `format` <->
`response_format`, `think` <-> `reasoning_effort`, `images` <-> `image_url`
parts, object `arguments` <-> JSON string `arguments`); the wire shapes
follow Ollama's API docs.

Auth: the credential is the bearer token (clients that set a header, such
as `ollama.Client(headers=...)`). Errors are `{"error": "<message>"}`.

Requests
--------
`/api/chat`:
  mapped    model, messages (role, content, images, tool_calls, tool_name,
            tool_call_id), tools, format, options, stream, think
  ignored   keep_alive; per message `thinking` (earlier reasoning is not
            replayed upstream)
`/api/generate`:
  mapped    model, prompt, system, images, format, options, stream, think,
            raw (see below)
  ignored   keep_alive
Both: `stream` defaults to true, as in Ollama.
`options`:
  mapped    temperature, top_p, top_k, seed, stop (string or list),
            num_predict (> 0 is `max_tokens`; -1 and -2 mean no limit),
            plus frequency_penalty and presence_penalty
  ignored   resource knobs with no effect on the answer: num_ctx, num_batch,
            num_gpu, main_gpu, num_thread, num_keep, use_mmap, use_mlock,
            numa, low_vram, f16_kv, vocab_only
  refused   every other option, min_p and repeat_penalty included: chat
            completions has no such field, litellm maps them for Ollama
            leaves only, and dropping a sampling parameter changes the
            answer
`format`: "json" is `response_format` json_object; a JSON schema object is
  `response_format` json_schema. Anything else is refused.
`think`: true is `reasoning_effort: medium`, "low"/"medium"/"high" pass
  through, false sets nothing.
Model names: a trailing `:latest` is dropped before routing, and the
client's own spelling is echoed in answers.
Images: base64 strings (or data URLs) of png, jpeg, gif or webp; the type
is read from the bytes.
Tool calls: Ollama calls carry no id. A call with no `id` gets a stable
one (`call_<message>_<position>`); a `tool` message is paired with an
earlier unanswered call by `tool_call_id`, else by `tool_name`, else the
oldest unanswered call; one with no call to pair is refused.
`/api/embed`:
  mapped    model, input (a string or a list of strings), dimensions
  ignored   keep_alive; truncate (routellm never truncates: an input over
            the upstream model's context is handled as that upstream
            handles it); options that only tune the runner (num_ctx,
            num_batch, num_gpu, ... as above)
  refused   any other option or top-level field, an empty input (Ollama's
            "load the model" call)
  It runs the `/v1/embeddings` pipeline, so the model must be an endpoint
  or tier that embeds (`docs/embeddings.md`).
`raw: true` sends the prompt as the only user message and ignores
`system`, as Ollama does; the chat template still applies upstream, so
this is as close to raw as chat completions gets.
  refused   any other top-level field (generate: suffix, template, context;
            chat/generate: logprobs, ...), unknown message keys, an empty
            prompt or message list (Ollama's "load the model" call)

Responses
---------
Chat answers are `message` objects, generate answers a `response` string;
`done` and `done_reason` (`stop`, or `length`; tool calls end in `stop`,
as in Ollama). Streams are NDJSON: text, reasoning (`thinking`) and tool
calls as they arrive with `done: false`, then one `done: true` line with
the counts. Tool calls carry `id`. `prompt_eval_count` / `eval_count` are
the upstream's usage. Durations are best effort, measured by routellm:
`total_duration` and `eval_duration` are the wall time of the request,
`load_duration` and `prompt_eval_duration` are 0. A failure after the
stream started is a final `{"error": ...}` line, never a `done` line.

An embed answer is `model`, `embeddings` (one float list per input, in
input order) and `prompt_eval_count` (the upstream's prompt tokens), with
`total_duration` measured as above and `load_duration` 0.

`/api/tags` and `/api/show` list the server's tiers and routers as models;
`/api/show` of an unlisted model is a 404. `/api/version` reports the
Ollama API level this dialect follows, not routellm's own version.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from routellm.adapters import (
    EMBEDDINGS,
    Adapter,
    Call,
    ChatCompletionRequest,
    EmbeddingRequest,
    Reply,
    Route,
    refuse,
    refuse_unknown,
    register,
)
from routellm.adapters.ollama_request import (
    _CHAT_FIELDS,
    _COMMON_IGNORED,
    _EMBED_FIELDS,
    _EMBED_IGNORED,
    _GENERATE_FIELDS,
    _GENERATE_ONLY,
    _IGNORED_OPTIONS,
    CHAT_PATH,
    EMBED_PATH,
    GENERATE_PATH,
    _chat_messages,
    _format,
    _generate_messages,
    _model,
    _options,
    _think,
)
from routellm.adapters.stream import (
    End,
    Error,
    Finish,
    ReasoningDelta,
    TextDelta,
    ToolCallEnd,
    Usage,
)

__all__ = ["OLLAMA_API_VERSION", "OllamaAdapter"]

#: The Ollama release whose API this dialect follows.
OLLAMA_API_VERSION = "0.12.6"

_DETAILS = {
    "parent_model": "",
    "format": "routellm",
    "family": "routellm",
    "families": ["routellm"],
    "parameter_size": "",
    "quantization_level": "",
}


# -- response -----------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _line(obj: dict) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode() + b"\n"


def _done_reason(finish: str | None) -> str:
    return "length" if finish == "length" else "stop"


def _tool_call_out(call_id: str | None, name: str | None, arguments: Any) -> dict:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments else {}
        except ValueError:
            arguments = {"raw": arguments}
    if not isinstance(arguments, dict):
        arguments = {"value": arguments}
    call = {"function": {"name": name or "", "arguments": arguments}}
    return {"id": call_id, **call} if call_id else call


def _frame(call: Call, text: str = "", **extra: Any) -> dict:
    """One answer object (a whole answer or a stream line) of the call's endpoint."""
    base = {"model": call.state["model"], "created_at": _now()}
    if call.state["mode"] == "generate":
        thinking = extra.pop("thinking", None)
        tool_calls = extra.pop("tool_calls", None)  # generate has none to carry
        del tool_calls
        out = {**base, "response": text}
        if thinking:
            out["thinking"] = thinking
        return {**out, **extra}
    message: dict[str, Any] = {"role": "assistant", "content": text}
    for key in ("thinking", "tool_calls"):
        if extra.get(key):
            message[key] = extra[key]
        extra.pop(key, None)
    return {**base, "message": message, **extra}


def _elapsed_ns(call: Call) -> int:
    """Wall time since `decode` started, in nanoseconds, as Ollama reports durations."""
    return int((time.monotonic() - call.state["started"]) * 1e9)


def _final(call: Call, finish: str | None, prompt: int, completion: int, **content: Any) -> dict:
    elapsed = _elapsed_ns(call)
    return _frame(
        call,
        **content,
        done=True,
        done_reason=_done_reason(finish),
        total_duration=elapsed,
        load_duration=0,
        prompt_eval_count=prompt,
        prompt_eval_duration=0,
        eval_count=completion,
        eval_duration=elapsed,
    )


def _entry(model: dict) -> dict:
    name = model["id"]
    created = datetime.fromtimestamp(model.get("created") or 0, UTC)
    return {
        "name": name,
        "model": name,
        "modified_at": created.isoformat().replace("+00:00", "Z"),
        "size": 0,
        "digest": hashlib.sha256(name.encode()).hexdigest(),
        "details": dict(_DETAILS),
    }


@register
class OllamaAdapter(Adapter):
    name = "ollama"
    routes = (
        Route("POST", CHAT_PATH),
        Route("POST", GENERATE_PATH),
        Route("POST", EMBED_PATH, operation=EMBEDDINGS),
        Route("GET", "/api/tags", operation="tags", body="none"),
        Route("POST", "/api/show", operation="show"),
        Route("GET", "/api/version", operation="version", body="none"),
    )

    # -- request --------------------------------------------------------------

    def decode(self, call: Call) -> ChatCompletionRequest:
        body = call.body
        if not isinstance(body, dict):
            refuse("Request body must be a JSON object")
        generate = call.route.path == GENERATE_PATH
        supported = (_GENERATE_FIELDS | _GENERATE_ONLY) if generate else _CHAT_FIELDS
        refuse_unknown(
            body, supported, ignored=_COMMON_IGNORED, where="generate" if generate else "chat"
        )
        call.state.update(
            mode="generate" if generate else "chat",
            model=body.get("model"),
            started=time.monotonic(),
        )
        fields: dict[str, Any] = {
            "model": _model(body.get("model")),
            "messages": _generate_messages(body)
            if generate
            else _chat_messages(body.get("messages")),
            "stream": body.get("stream") is not False,
            **_options(body.get("options")),
        }
        if not generate and body.get("tools"):
            fields["tools"] = self._tools(body["tools"])
        if (response_format := _format(body.get("format"))) is not None:
            fields["response_format"] = response_format
        if (effort := _think(body.get("think"))) is not None:
            fields["reasoning_effort"] = effort
        return ChatCompletionRequest(**fields)

    def decode_embedding(self, call: Call) -> EmbeddingRequest:
        body = call.body
        if not isinstance(body, dict):
            refuse("Request body must be a JSON object")
        refuse_unknown(body, _EMBED_FIELDS, ignored=_EMBED_IGNORED, where="embed")
        call.state.update(model=body.get("model"), started=time.monotonic())
        model = _model(body.get("model"))
        raw = body.get("input")
        if isinstance(raw, str):
            inputs: Any = raw
        elif isinstance(raw, list) and all(isinstance(item, str) for item in raw):
            inputs = raw
        else:
            refuse("input must be a string or a list of strings", "input")
        if not inputs:
            refuse("input must not be empty", "input")
        options = body.get("options")
        if options is not None:
            if not isinstance(options, dict):
                refuse("options must be an object", "options")
            for key in options:
                if key not in _IGNORED_OPTIONS:
                    refuse(f"Unsupported option options.{key} for embed", f"options.{key}")
        dimensions = body.get("dimensions")
        if dimensions is not None and (
            isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0
        ):
            refuse("dimensions must be a positive whole number", "dimensions")
        return EmbeddingRequest(model=model, input=inputs, dimensions=dimensions)

    @staticmethod
    def _tools(raw: Any) -> list[dict]:
        if not isinstance(raw, list):
            refuse("tools must be a list", "tools")
        for i, tool in enumerate(raw):
            if (
                not isinstance(tool, dict)
                or tool.get("type", "function") != "function"
                or not isinstance(tool.get("function"), dict)
            ):
                refuse(f"tools[{i}] must be a function tool", f"tools[{i}]")
        return [{**tool, "type": "function"} for tool in raw]

    # -- custom routes --------------------------------------------------------

    async def handle(self, call: Call) -> Any:
        models = await call.models()
        if call.route.operation == "version":
            return {"version": OLLAMA_API_VERSION}
        if call.route.operation == "tags":
            return {"models": [_entry(m) for m in models]}
        refuse_unknown(call.body or {}, {"model", "name"}, ignored={"verbose"}, where="show")
        name = (call.body or {}).get("model") or (call.body or {}).get("name")
        if not isinstance(name, str) or not name:
            refuse("model is required", "model")
        wanted = _model(name)
        found = next((m for m in models if m["id"] == wanted), None)
        if found is None:
            return Reply({"error": f"model '{name}' not found"}, status=404)
        return {
            "license": "",
            "modelfile": f"# routellm\nFROM {found['id']}\n",
            "parameters": "",
            "template": "",
            "details": dict(_DETAILS),
            "model_info": {"general.architecture": "routellm", "routellm.id": found["id"]},
            "capabilities": ["completion", "tools", "vision"],
            "modified_at": _entry(found)["modified_at"],
        }

    # -- response -------------------------------------------------------------

    def encode(self, response: dict, call: Call) -> Any:
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = response.get("usage") or {}
        calls = [
            _tool_call_out(
                c.get("id"),
                (c.get("function") or {}).get("name"),
                (c.get("function") or {}).get("arguments"),
            )
            for c in message.get("tool_calls") or []
        ]
        return _final(
            call,
            choice.get("finish_reason"),
            usage.get("prompt_tokens") or 0,
            usage.get("completion_tokens") or 0,
            text=message.get("content") or "",
            thinking=message.get("reasoning_content") or message.get("reasoning"),
            tool_calls=calls,
        )

    def encode_embedding(self, response: dict, call: Call) -> Any:
        data = sorted(response.get("data") or [], key=lambda item: item.get("index", 0))
        return {
            "model": call.state.get("model"),
            "embeddings": [item.get("embedding") for item in data],
            "total_duration": _elapsed_ns(call),
            "load_duration": 0,
            "prompt_eval_count": (response.get("usage") or {}).get("prompt_tokens") or 0,
        }

    def stream_media_type(self, call: Call) -> str:
        return "application/x-ndjson"

    async def encode_events(self, events: AsyncIterator, call: Call) -> AsyncIterator[bytes]:
        finish: str | None = None
        prompt = completion = 0
        async for event in events:
            if isinstance(event, TextDelta):
                yield _line(_frame(call, event.text, done=False))
            elif isinstance(event, ReasoningDelta):
                yield _line(_frame(call, thinking=event.text, done=False))
            elif isinstance(event, ToolCallEnd):
                tool = _tool_call_out(event.id, event.name, event.arguments)
                yield _line(_frame(call, tool_calls=[tool], done=False))
            elif isinstance(event, Finish):
                finish = event.reason
            elif isinstance(event, Usage):
                prompt, completion = event.prompt_tokens, event.completion_tokens
            elif isinstance(event, Error):
                yield _line({"error": event.message})
                return
            elif isinstance(event, End):
                yield _line(_final(call, finish, prompt, completion))

    def encode_error(self, status: int, error: dict, call: Call) -> Any:
        return {"error": error["message"]}

    def encode_stream_error(self, error: dict, call: Call) -> bytes:
        return _line({"error": error["message"]})
