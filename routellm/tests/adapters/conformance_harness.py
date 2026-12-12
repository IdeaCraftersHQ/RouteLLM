"""Conformance harness, server side: a routellm server in a child process.

`Harness` runs the server under test with auth on, adapter discovery on,
and fake upstreams on loopback; `Http` is one request on the wire, the
form every driver builds. `conftest.py` starts one per pytest process.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.subproc import SUBPROCESS_TIMEOUT, WAIT_DEADLINE

REPO_ROOT = Path(__file__).resolve().parents[3]

#: The key the harness server knows. Every authorized case sends it.
KEY = "sk-harness-0000"

#: An embedding endpoint whose model is a Cohere model (litellm provider
#: `cohere`), on the harness's second fake upstream.
COHERE_EMBEDDER = "ce"


@dataclass
class Http:
    """One request on the wire. `json` and `content` are exclusive."""

    method: str
    path: str
    headers: dict[str, str] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)
    json: Any = None
    content: bytes | None = None


# -- the server under test ----------------------------------------------------


class Harness:
    """A routellm server in a child process, one fake upstream behind it."""

    def __init__(self, workdir: Path, modules: str = ""):
        self.upstream = FakeUpstream("A")
        self.other = FakeUpstream("B")
        self.workdir = workdir
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        keys = workdir / "keys.yaml"
        import hashlib

        digest = hashlib.sha256(KEY.encode()).hexdigest()
        keys.write_text(
            f'keys:\n  - key_sha256: "{digest}"\n    principal: harness\n    kind: user\n'
        )
        config = workdir / "config.json"

        def ep(name, up):
            return {"model": f"openai/model-{name}", "api_base": up.base, "api_key_env": "FAKE_KEY"}

        embedder = {
            **ep("e", self.upstream),
            "capabilities": {"embeddings": True},
            "extra": {"allowed_openai_params": ["dimensions"]},
        }
        # A Cohere model on the second fake, for what only Cohere takes;
        # a test sets `other.native` to the Cohere answer it wants.
        cohere = {
            "model": "cohere/embed-v4.0",
            "api_base": self.other.base,
            "api_key_env": "FAKE_KEY",
            "capabilities": {"embeddings": True},
        }
        config.write_text(
            json.dumps(
                {
                    "endpoints": {
                        "a": ep("a", self.upstream),
                        "b": ep("b", self.other),
                        "e": embedder,
                        COHERE_EMBEDDER: cohere,
                    },
                    "tiers": {
                        "default": {
                            "router": "random",
                            "threshold": 0.0,
                            "strong": "a",
                            "weak": "b",
                        }
                    },
                    "auth": {"keys_file": str(keys)},
                    "resilience": {"max_retries": 0, "timeout_ms": 600_000},
                }
            )
        )
        self.log = (workdir / "server.log").open("w")
        env = {
            "PYTHONPATH": ".",
            "PATH": "/usr/bin:/bin",
            "HOME": str(workdir),
            "XDG_CONFIG_HOME": str(workdir / "xdg"),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "FAKE_KEY": "sk-fake",
            "ROUTELLM_ADAPTER_MODULES": modules,
        }
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "routellm.openai_server",
                "--config",
                str(config),
                "--routers",
                "random",
                "--port",
                str(port),
            ],
            cwd=REPO_ROOT,
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        self._wait()

    def _wait(self) -> None:
        deadline = time.monotonic() + min(WAIT_DEADLINE, SUBPROCESS_TIMEOUT)
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                if httpx.get(f"{self.base}/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.02)
        self.close()
        raise RuntimeError(f"server did not come up:\n{self.tail()}")

    def tail(self, lines: int = 40) -> str:
        self.log.flush()
        return "\n".join((self.workdir / "server.log").read_text().splitlines()[-lines:])

    def reset(self) -> None:
        for up in (self.upstream, self.other):
            up.hits.clear()
            up.mode = "ok"
            up.reply = None
            up.usage = None
            up.native = None

    def send(self, http: Http) -> httpx.Response:
        return httpx.request(
            http.method,
            self.base + http.path,
            headers=http.headers,
            params=http.params,
            json=http.json,
            content=http.content,
            timeout=60,
        )

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def start_harness(workdir: Path, modules: str = "") -> Harness:
    extra = os.environ.get("ROUTELLM_ADAPTER_MODULES", "")
    return Harness(workdir, ",".join(filter(None, (modules, extra))))
