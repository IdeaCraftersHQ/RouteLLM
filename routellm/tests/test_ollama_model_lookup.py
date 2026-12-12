"""A request to an Ollama endpoint connects to that endpoint and nowhere else.

litellm looks an `ollama/` or `ollama_chat/` model up with
`POST /api/show` on its default Ollama base (`OLLAMA_API_BASE`, else
`http://localhost:11434`), not on the endpoint's `api_base`, unless its
cost map lists the model (`routellm.ollama_models`). Each case points
`OLLAMA_API_BASE` at a sentinel listener on the loopback interface and
counts every connection it accepts; each Ollama endpoint is a
`FakeOllama` on another port.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from routellm import ollama_models
from routellm.tests.fake_ollama import FakeOllama
from routellm.tests.subproc import SUBPROCESS_TIMEOUT, WAIT_DEADLINE

REPO_ROOT = Path(__file__).resolve().parents[2]
MESSAGES = [{"role": "user", "content": "hello"}]


class Sentinel:
    """Stands in for litellm's default Ollama host: counts connections and requests, answers 404."""

    def __init__(self):
        self.accepted = 0
        self.paths = []
        sentinel = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("content-length") or 0)
                sentinel.paths.append((self.path, self.rfile.read(length).decode()))
                self.send_response(404)
                self.send_header("content-length", "0")
                self.end_headers()

            do_GET = do_POST

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def process_request(self, request, client_address):
                sentinel.accepted += 1
                super().process_request(request, client_address)

        self.server = Server(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.005},
            daemon=True,
        ).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def sentinel(monkeypatch):
    s = Sentinel()
    monkeypatch.setenv("OLLAMA_API_BASE", s.base)
    yield s
    s.close()


@pytest.fixture
def cost_map(monkeypatch):
    """A private copy of litellm's cost map, so rows added here do not outlive the test."""
    import litellm

    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    return litellm.model_cost


# ---------------------------------------------------------------------------
# contain
# ---------------------------------------------------------------------------


def test_contain_adds_a_chat_row_for_each_unlisted_ollama_model(cost_map):
    added = ollama_models.contain(
        ["openai/gpt-x", None, "ollama_chat/lookup-a:8b", "ollama/lookup-b", "ollama/lookup-b"]
    )

    assert added == ["ollama_chat/lookup-a:8b", "ollama/lookup-b"]
    assert cost_map["ollama_chat/lookup-a:8b"]["litellm_provider"] == "ollama_chat"
    assert cost_map["ollama/lookup-b"] == {
        "litellm_provider": "ollama",
        "mode": "chat",
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
    }
    assert "openai/gpt-x" not in cost_map
    assert ollama_models.contain(["ollama_chat/lookup-a:8b"]) == []


def test_contain_leaves_a_model_litellm_already_lists_by_any_spelling(cost_map):
    listed = next(k for k in cost_map if k.startswith("ollama/"))
    before = dict(cost_map[listed])
    name = listed.split("/", 1)[1]

    assert ollama_models.contain([listed, f"ollama_chat/{name.upper()}"]) == []
    assert cost_map[listed] == before
    assert f"ollama_chat/{name.upper()}" not in cost_map


def test_contain_starts_over_when_litellm_replaces_its_cost_map(cost_map, monkeypatch):
    import litellm

    assert ollama_models.contain(["ollama/lookup-c"]) == ["ollama/lookup-c"]
    monkeypatch.setattr(litellm, "model_cost", dict(cost_map))
    litellm.model_cost.pop("ollama/lookup-c")

    assert ollama_models.contain(["ollama/lookup-c"]) == ["ollama/lookup-c"]


def test_every_way_into_the_registry_contains_its_ollama_models(cost_map):
    from routellm.endpoints import Endpoint, EndpointRegistry

    registry = EndpointRegistry.from_config(
        {"endpoints": {"a": {"model": "ollama_chat/reg-built", "api_base": "http://h:1"}}}
    )
    registry.extend({"b": Endpoint(name="b", model="ollama/reg-extended")})
    registry.resolve("ollama_chat/reg-raw")

    for key in ("ollama_chat/reg-built", "ollama/reg-extended", "ollama_chat/reg-raw"):
        assert cost_map[key]["mode"] == "chat", key


def test_a_contained_model_is_never_looked_up(sentinel, cost_map):
    from litellm.utils import get_model_info_helper

    # The defect this guards against: litellm asks its default base.
    get_model_info_helper(model="lookup-d", custom_llm_provider="ollama_chat")
    assert [p for p, _ in sentinel.paths] == ["/api/show"]
    assert json.loads(sentinel.paths[0][1]) == {"name": "lookup-d"}

    ollama_models.contain(["ollama_chat/lookup-d"])
    info = get_model_info_helper(model="lookup-d", custom_llm_provider="ollama_chat")

    assert info["mode"] == "chat" and len(sentinel.paths) == 1


# ---------------------------------------------------------------------------
# The library: Controller.completion, configured and raw model names
# ---------------------------------------------------------------------------


def test_sync_controller_completion_connects_only_to_the_endpoint(sentinel, cost_map):
    from routellm.caching import CacheConfig
    from routellm.controller import Controller
    from routellm.endpoints import EndpointRegistry

    fake, raw = FakeOllama("O"), FakeOllama("R")
    registry = EndpointRegistry.from_config(
        {
            "endpoints": {
                "o": {"model": "ollama_chat/sync-o:8b", "api_base": fake.base},
                "g": {"model": "ollama/sync-g", "api_base": fake.base},
            },
            "tiers": {
                "default": {"router": "random", "threshold": 0.0, "strong": "o", "weak": "g"}
            },
        }
    )
    configured = Controller(
        config={},
        endpoints=registry,
        routers=["random"],
        strong_model=None,
        weak_model=None,
        cache_config=CacheConfig(enabled=False),
    )
    # Raw model names, resolved as anonymous endpoints on the controller's base.
    anonymous = Controller(
        config={},
        routers=["random"],
        strong_model="ollama_chat/sync-raw-a",
        weak_model="ollama/sync-raw-b",
        api_base=raw.base,
        cache_config=CacheConfig(enabled=False),
    )

    texts = []
    for stream in (False, True):
        res = configured.completion(model="default", messages=MESSAGES, stream=stream)
        texts.append(res if stream else res.choices[0].message.content)
        res = anonymous.completion(model="router-random-0.0", messages=MESSAGES, stream=stream)
        texts.append(res if stream else res.choices[0].message.content)
    for i in (2, 3):
        texts[i] = "".join(c.choices[0].delta.content or "" for c in texts[i])

    assert texts == ["hello from O", "hello from R"] * 2
    assert sentinel.accepted == 0, sentinel.paths
    # Only the calls themselves, whichever side served: no lookup here either.
    assert {p for p, _, _ in fake.hits + raw.hits} <= {"/api/chat", "/api/generate"}


# ---------------------------------------------------------------------------
# The server: chat, embeddings and the Ollama dialect, then a reload
# ---------------------------------------------------------------------------

_SERVER_SCRIPT = """
import json, os, socket, sys
from routellm.tests.fake_ollama import FakeOllama

O, O2 = FakeOllama("O"), FakeOllama("O2")
allowed = {O.server.server_address[1], O2.server.server_address[1]}
config_path = sys.argv[1]

def config(added):
    eps = {
        "oc": {"model": "ollama_chat/srv-chat:8b", "api_base": O.base},
        "og": {"model": "ollama/srv-gen:3b", "api_base": O.base},
        "oe": {"model": "ollama/srv-embed", "api_base": O.base,
               "capabilities": {"embeddings": True}},
    }
    tiers = {
        "t_oc": {"router": "random", "threshold": 0.0, "strong": "oc", "weak": "og"},
        "t_og": {"router": "random", "threshold": 0.0, "strong": "og", "weak": "oc"},
        "default": {"strong": "t_oc", "weak": "t_og"},
    }
    if added:
        eps["on"] = {"model": "ollama_chat/srv-added:7b", "api_base": O2.base}
        tiers["t_on"] = {"router": "random", "threshold": 0.0, "strong": "on", "weak": "oc"}
    return {"endpoints": eps, "tiers": tiers, "cache": {"enabled": False}}

json.dump(config(False), open(config_path, "w"))
sys.argv = ["x", "--config", config_path, "--routers", "random"]

# Every outbound connection, by port: only the two endpoints may appear.
elsewhere = []
connect = socket.socket.connect
def watched(sock, address, *rest):
    if isinstance(address, tuple) and address[1] not in allowed:
        elsewhere.append(list(address[:2]))
    return connect(sock, address, *rest)
socket.socket.connect = watched

import routellm.openai_server as server
server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
from fastapi.testclient import TestClient

def post(path, body):
    r = client.post(path, json=body)
    return [path, body.get("model"), body.get("stream"), r.status_code]

sent = []
with TestClient(server.app, raise_server_exceptions=False) as client:
    server.CONTROLLER.resilience.config.max_retries = 0
    def batch(chat_tiers):
        for tier in chat_tiers:
            for stream in (False, True):
                sent.append(post("/v1/chat/completions",
                                 {"model": tier, "messages": MESSAGES, "stream": stream}))
                sent.append(post("/api/chat",
                                 {"model": tier, "messages": MESSAGES, "stream": stream}))
        sent.append(post("/api/generate", {"model": "t_og", "prompt": "hi", "stream": False}))
        sent.append(post("/v1/embeddings", {"model": "oe", "input": ["a", "b"]}))
        sent.append(post("/api/embed", {"model": "oe", "input": "a"}))
    batch(["t_oc", "t_og"])
    json.dump(config(True), open(config_path, "w"))
    reloaded = client.portal.call(server.reload_config, server.app)
    batch(["t_on"])
    hits = {"O": [h[0] for h in O.hits], "O2": [h[0] for h in O2.hits]}
print("@@" + json.dumps({"sent": sent, "reloaded": reloaded, "elsewhere": elsewhere,
                         "hits": hits}))
""".replace("MESSAGES", repr(MESSAGES))


def _env(tmp_path, **extra):
    return {
        "PYTHONPATH": str(REPO_ROOT),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        **extra,
    }


@pytest.mark.slow
def test_server_requests_to_ollama_endpoints_connect_nowhere_else(sentinel, tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", _SERVER_SCRIPT, str(tmp_path / "config.json")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_env(tmp_path, OLLAMA_API_BASE=sentinel.base),
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(next(ln for ln in result.stdout.splitlines() if ln.startswith("@@"))[2:])

    assert out["reloaded"] is True
    assert [s for s in out["sent"] if s[3] != 200] == []
    assert len(out["sent"]) == 3 * 4 + 3 * 2  # chat both dialects x stream, per tier; the rest
    assert sentinel.accepted == 0, sentinel.paths
    assert out["elsewhere"] == []
    # No lookup reaches the endpoints either: only the calls themselves.
    assert set(out["hits"]["O"]) == {"/api/chat", "/api/generate", "/api/embed"}
    assert set(out["hits"]["O2"]) == {"/api/chat"}


@pytest.mark.slow
def test_each_worker_keeps_the_lookup_off_the_network(sentinel, tmp_path):
    from routellm.tests.test_config_reload_server import Server

    fake = FakeOllama("O")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "endpoints": {
                    "oc": {"model": "ollama_chat/wrk-chat:8b", "api_base": fake.base},
                    "oe": {
                        "model": "ollama/wrk-embed",
                        "api_base": fake.base,
                        "capabilities": {"embeddings": True},
                    },
                },
                "tiers": {
                    "default": {"router": "random", "threshold": 0.0, "strong": "oc", "weak": "oc"}
                },
                "cache": {"enabled": False},
            }
        )
    )
    srv = Server(
        tmp_path, "--config", str(config), "--workers", "2", env={"OLLAMA_API_BASE": sentinel.base}
    )
    try:
        srv._until(
            lambda: len(srv.lines("Application startup complete")) >= 2,
            "both workers",
            WAIT_DEADLINE,
        )
        chat = {"model": "default", "messages": MESSAGES}
        chats = [srv.request("POST", "/v1/chat/completions", chat)[0] for _ in range(6)]
        embed = {"model": "oe", "input": "a"}
        embeds = [srv.request("POST", "/v1/embeddings", embed)[0] for _ in range(4)]
    finally:
        srv.stop()

    assert chats == [200] * 6 and embeds == [200] * 4
    assert sentinel.accepted == 0, sentinel.paths
    assert {p for p, _, _ in fake.hits} == {"/api/chat", "/api/embed"}
