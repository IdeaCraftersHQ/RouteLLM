"""A fake Ollama upstream on 127.0.0.1, for server tests.

litellm's `ollama_chat/` transport posts to `<api_base>/api/chat`, its
`ollama/` transport to `/api/generate`, and both read either one JSON
object or newline-delimited JSON when streaming. `ollama/` embeddings
post to `/api/embed` and get one vector per input. Any other path is
answered as `/api/chat`. Like `FakeUpstream`, it records every request
as `(path, headers, body)` in `hits`. Nothing here leaves the loopback
interface.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler

from routellm.tests.http_server import FakeHTTPServer


class FakeOllama:
    def __init__(self, name="O"):
        self.name = name
        self.hits = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                fake.hits.append((self.path, dict(self.headers), body))
                path = self.path.rstrip("/")
                text = f"hello from {fake.name}"
                if path.endswith("/api/generate"):
                    key, said, empty = "response", text, ""
                else:
                    key, said = "message", {"role": "assistant", "content": text}
                    empty = {"role": "assistant", "content": ""}
                reply = {
                    "model": body.get("model", "m"),
                    "created_at": "2024-01-01T00:00:00Z",
                    key: said,
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 3,
                    "eval_count": 3,
                }
                if path.endswith("/api/embed"):
                    inputs = body.get("input")
                    count = len(inputs) if isinstance(inputs, list) else 1
                    reply = {
                        "model": reply["model"],
                        "embeddings": [[0.0, 1.0, 0.5]] * count,
                        "prompt_eval_count": 2 * count,
                    }
                    data = json.dumps(reply).encode()
                elif body.get("stream") is False:
                    data = json.dumps(reply).encode()
                else:
                    data = (
                        json.dumps({**reply, "done": False, "done_reason": None}).encode()
                        + b"\n"
                        + json.dumps({**reply, key: empty}).encode()
                        + b"\n"
                    )
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(data)

        self.server = FakeHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.005},
            daemon=True,
        ).start()
