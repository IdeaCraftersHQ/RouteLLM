"""A loopback OpenAI-compatible upstream with a fixed delay and a fixed answer.

Serves three routes, all on 127.0.0.1:

- `POST /v1/chat/completions`: waits `--delay-ms`, then answers with
  `--response-bytes` of content, as one JSON body or, when the request
  says `stream`, as `--stream-chunks` SSE events followed by `[DONE]`.
- `POST /v1/embeddings`: one fixed 1536-wide vector per input, after
  `--embed-delay-ms`.
- `POST /v1/traces`: accepts an OTLP/HTTP export and discards it.

Every answer is serialised once at startup, so the per-request cost is
the same on every call. Run as `python -m benchmarks.overhead.fake_upstream`;
it binds a free port and writes it to `--port-file`.
"""

import argparse
import asyncio
import json

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from benchmarks.overhead.serve import serve_on_free_port

EMBEDDING_WIDTH = 1536
#: Stands for the model in every pre-serialised answer; the requested name replaces it.
MODEL_SLOT = "@@model@@"
USAGE = {"prompt_tokens": 16, "completion_tokens": 256, "total_tokens": 272}


def _content(size: int) -> str:
    text = "lorem ipsum dolor sit amet "
    return (text * (size // len(text) + 1))[:size]


def _chunk(delta: dict, finish=None, usage=None) -> bytes:
    event = {
        "id": "bench-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": MODEL_SLOT,
        "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        event["usage"] = usage
    return f"data: {json.dumps(event)}\n\n".encode()


def build_app(
    delay_ms: float, response_bytes: int, stream_chunks: int, embed_delay_ms: float
) -> Starlette:
    """Return the fake upstream app with every answer pre-serialised."""
    content = _content(response_bytes)
    completion = json.dumps(
        {
            "id": "bench-1",
            "object": "chat.completion",
            "created": 1,
            "model": MODEL_SLOT,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": USAGE,
        }
    ).encode()
    step = max(1, -(-len(content) // max(1, stream_chunks)))
    pieces = [content[i : i + step] for i in range(0, len(content), step)]
    events = [_chunk({"role": "assistant", "content": pieces[0]})]
    events += [_chunk({"content": piece}) for piece in pieces[1:]]
    events.append(_chunk({}, finish="stop"))
    usage_event = _chunk({}, usage=USAGE)
    done = b"data: [DONE]\n\n"
    vector = [round(((i % 7) - 3) / 10, 1) for i in range(EMBEDDING_WIDTH)]
    delay = delay_ms / 1000
    embed_delay = embed_delay_ms / 1000

    slot = MODEL_SLOT.encode()

    async def chat(request: Request):
        body = await request.json()
        model = json.dumps(str(body.get("model", "bench")))[1:-1].encode()
        if delay:
            await asyncio.sleep(delay)
        if not body.get("stream"):
            return Response(completion.replace(slot, model), media_type="application/json")
        with_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        async def emit():
            for event in events:
                yield event.replace(slot, model)
            if with_usage:
                yield usage_event.replace(slot, model)
            yield done

        return StreamingResponse(emit(), media_type="text/event-stream")

    async def embeddings(request: Request):
        body = await request.json()
        inputs = body.get("input")
        count = len(inputs) if isinstance(inputs, list) else 1
        if embed_delay:
            await asyncio.sleep(embed_delay)
        return JSONResponse(
            {
                "object": "list",
                "model": body.get("model", "bench-embed"),
                "data": [
                    {"object": "embedding", "index": i, "embedding": vector} for i in range(count)
                ],
                "usage": {"prompt_tokens": 8, "total_tokens": 8},
            }
        )

    async def traces(request: Request):
        await request.body()
        return Response(b"", media_type="application/x-protobuf")

    async def health(_request: Request):
        return JSONResponse({"status": "online"})

    return Starlette(
        routes=[
            Route("/v1/chat/completions", chat, methods=["POST"]),
            Route("/v1/embeddings", embeddings, methods=["POST"]),
            Route("/v1/traces", traces, methods=["POST"]),
            Route("/health", health, methods=["GET"]),
        ]
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port-file", required=True)
    parser.add_argument("--delay-ms", type=float, default=10.0)
    parser.add_argument("--response-bytes", type=int, default=1024)
    parser.add_argument("--stream-chunks", type=int, default=16)
    parser.add_argument("--embed-delay-ms", type=float, default=0.0)
    args = parser.parse_args(argv)
    app = build_app(args.delay_ms, args.response_bytes, args.stream_chunks, args.embed_delay_ms)
    serve_on_free_port(app, args.port_file, access_log=False)


if __name__ == "__main__":
    main()
