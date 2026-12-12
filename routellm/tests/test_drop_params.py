"""Params a leaf's provider rejects are dropped for that leaf, not the request.

Agent clients send `parallel_tool_calls` whether or not the routed
provider takes it, and litellm's `ollama_chat/` transport refuses the
whole call over it. Every case drives the real app and the real litellm
in process via `create_app` and `TestClient` against local fakes: an
Ollama-shaped upstream for the `ollama_chat/` leaf and an OpenAI-shaped
one for the `openai/` leaf.
"""

import ast
import contextlib
import io
import json
import logging
import os
import random
import sys
import textwrap

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import routellm.config as config_mod
import routellm.openai_server as server
from routellm import controller, telemetry
from routellm.endpoints import Endpoint
from routellm.routers.base import Router
from routellm.routers.routers import ROUTER_CLS
from routellm.tests.fake_ollama import FakeOllama
from routellm.tests.fake_upstream import FakeUpstream

_MISSING = object()

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "d",
            "parameters": {"type": "object", "properties": {"p": {"type": "string"}}},
        },
    }
]


class _InProcRandomRouter(Router):
    NO_PARALLEL = True

    def calculate_strong_win_rate(self, prompt):
        return random.random()


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _run(tmp_path, body, o_extra="", a_extra=""):
    """Run `body` in process against `create_app` and return its last JSON line."""
    orig_environ = os.environ.copy()
    orig_argv = sys.argv[:]
    orig_cwd = os.getcwd()
    orig_random = ROUTER_CLS["random"]
    orig_ctrl_acompletion = controller.acompletion
    orig_app = getattr(server, "app", _MISSING)
    orig_server_acompletion = getattr(server, "acompletion", _MISSING)
    orig_args = server.args
    orig_telemetry_exporter = telemetry._exporter
    orig_system_path = config_mod.SYSTEM_PATH
    logger = logging.getLogger("routellm")
    orig_level = logger.level

    ollama = None
    upstream = None
    logs = None
    try:
        ollama = FakeOllama("O")  # an ollama_chat/ leaf
        upstream = FakeUpstream("A")  # an openai/ leaf

        o_cfg = {"model": "ollama_chat/model-o", "api_base": ollama.base, "tags": []}
        if o_extra:
            o_cfg.update(ast.literal_eval("{" + o_extra + "}"))
        a_cfg = {
            "model": "openai/model-a",
            "api_base": upstream.base,
            "api_key_env": "FAKE_KEY",
            "tags": [],
        }
        if a_extra:
            a_cfg.update(ast.literal_eval("{" + a_extra + "}"))

        config_path = tmp_path / "config.json"
        config_path.write_text(
            json.dumps(
                {
                    "endpoints": {"o": o_cfg, "a": a_cfg},
                    "tiers": {
                        "to_o": {"router": "random", "threshold": 0.0, "strong": "o", "weak": "a"},
                        "to_a": {"router": "random", "threshold": 0.0, "strong": "a", "weak": "o"},
                        "default": {"strong": "to_a", "weak": "to_o"},
                    },
                }
            )
        )

        os.environ["HOME"] = str(tmp_path)
        os.environ["XDG_CONFIG_HOME"] = str(tmp_path / "xdg")
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        os.environ["FAKE_KEY"] = "sk-fake"
        for var in (
            "ROUTELLM_CONFIG",
            "ROUTELLM_SYSTEM_CONFIG",
            "ROUTELLM_NO_USER_CONFIG",
            "OPENAI_API_BASE",
        ):
            os.environ.pop(var, None)

        sys.argv = ["x", "--config", str(config_path), "--routers", "random"]
        ROUTER_CLS["random"] = _InProcRandomRouter
        server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))

        logs = _Capture()
        logger.addHandler(logs)
        logger.setLevel(logging.DEBUG)

        buf = io.StringIO()
        with TestClient(server.app) as client:
            server.CONTROLLER.cache.config.enabled = False
            server.CONTROLLER.resilience.config.max_retries = 0
            server.CONTROLLER.resilience.config.timeout_ms = 600_000
            ns = {
                "json": json,
                "logging": logging,
                "os": os,
                "sys": sys,
                "O": ollama,
                "A": upstream,
                "server": server,
                "TestClient": TestClient,
                "logs": logs,
                "TOOLS": _TOOLS,
                "client": client,
            }
            with contextlib.redirect_stdout(buf):
                exec(compile(textwrap.dedent(body), "<test_drop_params>", "exec"), ns)

        return json.loads(buf.getvalue().strip().splitlines()[-1])
    finally:
        if logs is not None:
            logger.removeHandler(logs)
        logger.setLevel(orig_level)
        for fake in (ollama, upstream):
            if fake is not None:
                fake.server.shutdown()
                fake.server.server_close()
        ROUTER_CLS["random"] = orig_random
        controller.acompletion = orig_ctrl_acompletion
        if orig_app is _MISSING:
            if hasattr(server, "app"):
                delattr(server, "app")
        else:
            server.app = orig_app
        if orig_server_acompletion is _MISSING:
            if hasattr(server, "acompletion"):
                delattr(server, "acompletion")
        else:
            server.acompletion = orig_server_acompletion
        server.args = orig_args
        telemetry._exporter = orig_telemetry_exporter
        config_mod.SYSTEM_PATH = orig_system_path
        sys.argv[:] = orig_argv
        os.chdir(orig_cwd)
        os.environ.clear()
        os.environ.update(orig_environ)


_CALL = """
r = client.post("/v1/chat/completions", json={{
    "model": {model!r}, "messages": [{{"role": "user", "content": "SECRET-PROMPT"}}],
    "tools": TOOLS, {extra}}})
fake = {fake}
# litellm probes `/api/show` around the chat call and its hit can land last, so
# select the chat call itself (`/api/chat`, `/chat/completions`).
chat = [h for h in fake.hits if h[0].rstrip("/").endswith(("/chat", "/chat/completions"))]
print(json.dumps({{"status": r.status_code, "seen": chat[-1][2] if chat else None,
                  "logs": logs.lines}}))
"""


def _call(model, fake, extra):
    return _CALL.format(model=model, fake=fake, extra=extra)


@pytest.mark.slow
@pytest.mark.parametrize("value", ["True", "False"])
def test_ollama_leaf_is_served_with_parallel_tool_calls_dropped(tmp_path, value):
    out = _run(tmp_path, _call("to_o", "O", f'"parallel_tool_calls": {value}'))

    assert out["status"] == 200, out
    # The leaf itself served it, not its sibling.
    assert out["seen"] is not None
    assert "parallel_tool_calls" not in json.dumps(out["seen"])


@pytest.mark.slow
def test_ollama_leaf_streams_with_parallel_tool_calls_dropped(tmp_path):
    out = _run(
        tmp_path,
        _call("to_o", "O", '"parallel_tool_calls": True, "stream": True'),
    )

    assert out["status"] == 200, out
    assert out["seen"] is not None
    assert "parallel_tool_calls" not in json.dumps(out["seen"])


@pytest.mark.slow
@pytest.mark.parametrize("value", ["True", "False"])
def test_openai_leaf_keeps_parallel_tool_calls(tmp_path, value):
    out = _run(tmp_path, _call("to_a", "A", f'"parallel_tool_calls": {value}'))

    assert out["status"] == 200, out
    assert out["seen"]["parallel_tool_calls"] is (value == "True")


@pytest.mark.slow
def test_dropped_params_are_logged_by_name_and_leaf_without_content(tmp_path):
    out = _run(tmp_path, _call("to_o", "O", '"parallel_tool_calls": True'))

    dropped = [line for line in out["logs"] if "parallel_tool_calls" in line]
    assert dropped, out["logs"]
    assert "o" in dropped[0].split()  # the leaf, by endpoint name
    assert not any("SECRET-PROMPT" in line for line in out["logs"])


@pytest.mark.slow
def test_nothing_is_logged_when_nothing_is_dropped(tmp_path):
    out = _run(tmp_path, _call("to_a", "A", '"parallel_tool_calls": True'))

    assert not [line for line in out["logs"] if "dropp" in line.lower()], out["logs"]


@pytest.mark.slow
def test_a_param_the_default_does_not_cover_still_fails_loudly(tmp_path):
    """The default covers advisory flags only; `tools`-class params stay loud."""
    out = _run(tmp_path, _call("to_o", "O", '"presence_penalty": 0.5'))

    assert out["seen"] is None, out  # the leaf refused; its sibling answered


@pytest.mark.slow
def test_drop_params_true_drops_whatever_the_provider_rejects(tmp_path):
    out = _run(
        tmp_path,
        _call("to_o", "O", '"presence_penalty": 0.5, "parallel_tool_calls": True'),
        o_extra='"drop_params": True',
    )

    assert out["status"] == 200, out
    assert out["seen"] is not None
    assert "presence_penalty" not in out["seen"]
    assert "parallel_tool_calls" not in json.dumps(out["seen"])


@pytest.mark.slow
def test_drop_params_false_restores_the_strict_behaviour(tmp_path):
    out = _run(
        tmp_path,
        _call("to_o", "O", '"parallel_tool_calls": True'),
        o_extra='"drop_params": False',
    )

    assert out["seen"] is None, out  # the leaf refused; its sibling answered


@pytest.mark.slow
def test_drop_params_list_drops_those_names_even_where_supported(tmp_path):
    out = _run(
        tmp_path,
        _call("to_a", "A", '"parallel_tool_calls": True, "reasoning_effort": "low"'),
        a_extra='"drop_params": ["parallel_tool_calls"]',
    )

    assert out["status"] == 200, out
    assert "parallel_tool_calls" not in out["seen"]
    assert out["seen"]["reasoning_effort"] == "low"
    assert any("parallel_tool_calls" in line for line in out["logs"])


def test_drop_params_accepts_a_bool_or_a_list_of_names():
    assert Endpoint(name="e", model="m").drop_params is None
    assert Endpoint(name="e", model="m", drop_params=True).drop_params is True
    assert Endpoint(name="e", model="m", drop_params=["a", "b"]).drop_params == ["a", "b"]


@pytest.mark.parametrize("bad", ["yes", 3, [1], [""], {"a": 1}])
def test_drop_params_rejects_anything_else(bad):
    with pytest.raises(ValidationError):
        Endpoint(name="e", model="m", drop_params=bad)
