"""A fake upstream on 127.0.0.1 that streams in several providers' own wire formats.

`fake_upstream.FakeUpstream` speaks the OpenAI shape only. This one
answers by path, so one instance serves every family at once:

- `.../v1/messages`: Anthropic Messages, server-sent events;
- `.../api/chat` and `.../api/generate`: Ollama, newline-delimited JSON;
- `.../converse-stream`: Bedrock Converse, AWS event stream;
- `.../chat/completions`: OpenAI chat completion chunks.

Every answer is a stream whose text is `ok`. Anything else (Ollama's
`/api/show` model lookup among them) is a 404. `hits` records each
request path. Nothing here leaves the loopback interface.
"""

import binascii
import json
import struct
import threading
from http.server import BaseHTTPRequestHandler

from routellm.tests.http_server import FakeHTTPServer


def _sse(events, named=False) -> bytes:
    out = ""
    for event in events:
        name = f"event: {event['type']}\n" if named else ""
        out += f"{name}data: {json.dumps(event)}\n\n"
    return out.encode()


def _ndjson(lines) -> bytes:
    return "".join(json.dumps(line) + "\n" for line in lines).encode()


def _openai():
    chunks = [
        {"delta": {"role": "assistant", "content": ""}, "finish_reason": None},
        {"delta": {"content": "ok"}, "finish_reason": "stop"},
    ]
    events = [
        {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m"}
        | {"choices": [{"index": 0, **c}]}
        for c in chunks
    ]
    return _sse(events) + b"data: [DONE]\n\n", "text/event-stream"


def _anthropic():
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 0},
    }
    events = [
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
        {"type": "message_stop"},
    ]
    return _sse(events, named=True), "text/event-stream"


def _ollama(key):
    def piece(text, done):
        out = {"model": "m", "created_at": "2024-01-01T00:00:00Z", "done": done}
        if key == "message":
            out["message"] = {"role": "assistant", "content": text}
        else:
            out["response"] = text
        if done:
            out |= {"done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1}
        return out

    return _ndjson([piece("ok", False), piece("", True)]), "application/x-ndjson"


def _header(name: str, value: str) -> bytes:
    n, v = name.encode(), value.encode()
    return struct.pack("B", len(n)) + n + b"\x07" + struct.pack(">H", len(v)) + v


def _event(kind: str, payload: dict) -> bytes:
    """One AWS event-stream message: prelude, its CRC, headers, payload, message CRC."""
    headers = (
        _header(":event-type", kind)
        + _header(":content-type", "application/json")
        + _header(":message-type", "event")
    )
    body = json.dumps(payload).encode()
    prelude = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + body
    return message + struct.pack(">I", binascii.crc32(message))


def _bedrock():
    body = (
        _event("messageStart", {"role": "assistant"})
        + _event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "ok"}})
        + _event("contentBlockStop", {"contentBlockIndex": 0})
        + _event("messageStop", {"stopReason": "end_turn"})
        + _event(
            "metadata",
            {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {}},
        )
    )
    return body, "application/vnd.amazon.eventstream"


_ROUTES = (
    ("/chat/completions", _openai),
    ("/v1/messages", _anthropic),
    ("/api/chat", lambda: _ollama("message")),
    ("/api/generate", lambda: _ollama("response")),
    ("/converse-stream", _bedrock),
)


class WireUpstream:
    """Serves every format above on one port; `base` is its root URL."""

    def __init__(self):
        self.hits: list[str] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length") or 0))
                fake.hits.append(self.path)
                path = self.path.split("?", 1)[0].rstrip("/")
                answer = next((build for end, build in _ROUTES if path.endswith(end)), None)
                body, kind, status = b'{"error": "not found"}', "application/json", 404
                if answer is not None:
                    (body, kind), status = answer(), 200
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = FakeHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.005},
            daemon=True,
        ).start()
