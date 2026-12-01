"""Pay litellm's one-time costs at startup instead of on the first request.

The first upstream call in a process loads the modules litellm and the
OpenAI SDK import lazily (provider config, the SDK's resource and type
modules, the tokenizer) and builds their first client. On a modest host
that is a few hundred milliseconds, enough for the first streamed
request to trip a short `ttft_timeout_ms` on its own.

`warm_up` makes one streamed completion through litellm's
OpenAI-compatible path against an in-memory transport: the same code
runs, nothing leaves the process and no endpoint is called. Later calls
build their own clients as before. Other providers' own modules (an
`anthropic/` or `ollama_chat/` endpoint, say) still load on their first
call.
"""

import json
import logging
import time

logger = logging.getLogger(__name__)

__all__ = ["warm_up"]

_BASE = "http://warm-up.invalid/v1"

_CHUNKS = (
    {"delta": {"role": "assistant", "content": ""}, "finish_reason": None},
    {"delta": {"content": "ok"}, "finish_reason": "stop"},
)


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


async def warm_up() -> float | None:
    """Run one in-process streamed completion through litellm.

    Returns the seconds it took, or None when it failed. A failure is
    logged and never raised: warming is an optimisation, and a server
    without it still serves.
    """
    started = time.monotonic()
    try:
        import httpx
        from litellm import acompletion
        from openai import AsyncOpenAI

        transport = httpx.MockTransport(_answer)
        async with httpx.AsyncClient(transport=transport) as http:
            client = AsyncOpenAI(api_key="warm-up", base_url=_BASE, http_client=http)
            stream = await acompletion(
                model="openai/warm-up",
                messages=[{"role": "user", "content": "warm-up"}],
                stream=True,
                client=client,
                api_key="warm-up",
                api_base=_BASE,
            )
            async for _ in stream:
                pass
    except Exception as exc:
        logger.warning("litellm warm-up failed; the first request pays it: %s", exc)
        return None
    elapsed = time.monotonic() - started
    logger.debug("litellm warmed up in %.0f ms", elapsed * 1000)
    return elapsed
