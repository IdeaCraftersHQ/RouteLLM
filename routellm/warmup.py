"""Pay litellm's one-time costs at startup instead of on the first request.

The first upstream call in a process loads the modules litellm and the
OpenAI SDK import lazily (provider config, the SDK's resource and type
modules, the tokenizer) and builds their first client. On a modest host
that is a few hundred milliseconds, enough for the first streamed
request to trip a short `ttft_timeout_ms` on its own.

`warm_up` makes one streamed completion through litellm's
OpenAI-compatible path against an in-memory transport: the same code
runs, nothing leaves the process and no endpoint is called. Later calls
build their own clients as before.

Given the configured endpoints' models, it then warms each other
provider family they use (`warm_providers`), at most once per process:

- every family: litellm's provider-config table, built on the first
  call to any non-OpenAI provider (two dozen modules), and the family's
  own config for each configured model;
- `bedrock`: one streamed Converse call with placeholder credentials
  against an in-memory transport, which loads boto3 and botocore's
  signing and event-stream code (about 150 modules).

Ollama needs nothing more: its model lookup was the only user of
litellm's synchronous HTTP client on a call, and a configured model is
never looked up (`routellm.ollama_models`).

No step opens a socket, and a family litellm does not know is skipped.
What stays on a family's first call is its own client and connection.
"""

import asyncio
import binascii
import json
import logging
import struct
import threading
import time
from collections.abc import Iterable

logger = logging.getLogger(__name__)

__all__ = ["endpoint_models", "warm_providers", "warm_up"]

_BASE = "http://warm-up.invalid/v1"

_CHUNKS = (
    {"delta": {"role": "assistant", "content": ""}, "finish_reason": None},
    {"delta": {"content": "ok"}, "finish_reason": "stop"},
)

_MESSAGES = [{"role": "user", "content": "warm-up"}]


def _answer(request):
    import httpx

    events = [
        {
            "id": "warm-up",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "warm-up",
            "choices": [{"index": 0, **choice}],
        }
        for choice in _CHUNKS
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def _event(kind: str, payload: dict) -> bytes:
    """One AWS event-stream message: prelude, its CRC, headers, payload, message CRC."""
    headers = b""
    fields = (
        (":event-type", kind),
        (":content-type", "application/json"),
        (":message-type", "event"),
    )
    for name, value in fields:
        headers += bytes([len(name)]) + name.encode() + b"\x07"
        headers += struct.pack(">H", len(value)) + value.encode()
    body = json.dumps(payload).encode()
    prelude = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + body
    return message + struct.pack(">I", binascii.crc32(message))


def _converse_answer(request):
    import httpx

    body = (
        _event("messageStart", {"role": "assistant"})
        + _event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "ok"}})
        + _event("contentBlockStop", {"contentBlockIndex": 0})
        + _event("messageStop", {"stopReason": "end_turn"})
        + _event("metadata", {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}})
    )
    return httpx.Response(
        200, headers={"content-type": "application/vnd.amazon.eventstream"}, content=body
    )


def _bedrock(models: list[str]) -> None:
    """One streamed Converse call per configured model, answered in memory.

    Signed with placeholder keys. Through each configured model, so its
    own request transformation runs too; a model named with another
    route (`invoke/...`, an ARN) is represented by a placeholder one.
    """
    import httpx
    import litellm
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    names = [m.removeprefix("converse/") for m in models if "/" not in m.removeprefix("converse/")]
    if len(names) < len(models):
        names.append("warm-up")
    with httpx.Client(transport=httpx.MockTransport(_converse_answer)) as http:
        for name in dict.fromkeys(names):
            stream = litellm.completion(
                model=f"bedrock/converse/{name}",
                messages=_MESSAGES,
                stream=True,
                client=HTTPHandler(client=http),
                api_base=_BASE,
                aws_access_key_id="warm-up",
                aws_secret_access_key="warm-up",
                aws_region_name="us-east-1",
            )
            for _ in stream:
                pass


#: What a family's first call loads beyond its provider config, and how
#: to load it here without a socket. Absent: the config is all there is.
_EXTRA = {"bedrock": _bedrock}

#: Families warmed in this process, whether or not that succeeded.
_warmed: set[str] = set()
_lock = threading.Lock()


def endpoint_models(registry) -> list[tuple[str, str | None]]:
    """The `(model, api_base)` of every endpoint in an `EndpointRegistry`."""
    return [(e.model, e.api_base) for e in map(registry.get, registry.names())]


def _families(models: Iterable[tuple[str, str | None]]) -> dict[str, list[str]]:
    """Group models by the provider litellm routes them to, named as litellm passes them on.

    `bedrock/anthropic.claude-...` is `anthropic.claude-...` of `bedrock`.
    A model litellm cannot route is left out.
    """
    import litellm

    found: dict[str, list[str]] = {}
    for model, api_base in models:
        try:
            name, family = litellm.get_llm_provider(model=model, api_base=api_base)[:2]
        except Exception:
            continue
        found.setdefault(family, [])
        if name not in found[family]:
            found[family].append(name)
    return found


def _configs(family: str, models: list[str]) -> bool:
    """Resolve litellm's chat config for each model; False for a family litellm does not know."""
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    try:
        provider = LlmProviders(family)
    except ValueError:
        return False
    for model in models:
        ProviderConfigManager.get_provider_chat_config(model=model, provider=provider)
    return True


def warm_providers(models: Iterable[tuple[str, str | None]]) -> float:
    """Warm the provider family of each `(model, api_base)`, each at most once per process.

    Synchronous and blocking: run it in a worker thread. Opens no socket
    and never raises; a failure is logged and leaves that family to its
    first request. OpenAI's family is `warm_up`'s own call. Returns the
    seconds it took.
    """
    started = time.monotonic()
    with _lock:
        try:
            todo = {
                f: m for f, m in _families(models).items() if f != "openai" and f not in _warmed
            }
        except Exception as exc:
            logger.warning("litellm warm-up skipped the configured providers: %s", exc)
            todo = {}
        for family, names in sorted(todo.items()):
            _warmed.add(family)
            begun = time.monotonic()
            try:
                if not _configs(family, names):
                    continue
                extra = _EXTRA.get(family)
                if extra is not None:
                    extra(names)
            except Exception as exc:
                logger.warning(
                    "litellm warm-up of %s failed; its first request pays it: %s", family, exc
                )
                continue
            logger.debug(
                "litellm warmed up %s in %.0f ms", family, (time.monotonic() - begun) * 1000
            )
    return time.monotonic() - started


async def warm_up(models: Iterable[tuple[str, str | None]] = ()) -> float | None:
    """Run one in-process streamed completion through litellm, then warm `models`' families.

    Each family, including OpenAI's path, is warmed at most once per
    process (failed or not). `models` are the configured endpoints'
    `(model, api_base)`; their families are warmed in a worker thread by
    `warm_providers`. Returns the seconds it took, or None when the
    OpenAI-path call failed. A failure is logged and never raised:
    warming is an optimisation, and a server without it still serves.
    """
    started = time.monotonic()
    ok = True
    with _lock:
        warm_openai = "openai" not in _warmed
        if warm_openai:
            _warmed.add("openai")
    if warm_openai:
        try:
            import httpx
            from litellm import acompletion
            from openai import AsyncOpenAI

            transport = httpx.MockTransport(_answer)
            async with httpx.AsyncClient(transport=transport) as http:
                client = AsyncOpenAI(api_key="warm-up", base_url=_BASE, http_client=http)
                stream = await acompletion(
                    model="openai/warm-up",
                    messages=_MESSAGES,
                    stream=True,
                    client=client,
                    api_key="warm-up",
                    api_base=_BASE,
                )
                async for _ in stream:
                    pass
        except Exception as exc:
            logger.warning("litellm warm-up failed; the first request pays it: %s", exc)
            ok = False
    models = list(models)
    if models:
        await asyncio.to_thread(warm_providers, models)
    elapsed = time.monotonic() - started
    logger.debug("litellm warmed up in %.0f ms", elapsed * 1000)
    return elapsed if ok else None
