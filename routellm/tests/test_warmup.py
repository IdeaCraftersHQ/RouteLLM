"""Startup warm-up of the provider families the configured endpoints use.

`routellm.warmup.warm_up` warms litellm's OpenAI-compatible path, then
each family named by an endpoint's model (`anthropic/`, `ollama_chat/`,
`bedrock/`, ...) at most once per process, with no socket opened and
no endpoint called. A config reload warms the families it adds, off the
event loop and after the new config is served. The OpenAI path's own
test is `test_the_startup_warm_up_leaves_nothing_for_the_first_call_to_load`
in `test_ttft_cutoff.py`.
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from routellm import warmup
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

REPO_ROOT = Path(__file__).resolve().parents[2]

AWS = {
    "aws_access_key_id": "AKIDEXAMPLE",
    "aws_secret_access_key": "secret",
    "aws_region_name": "us-east-1",
}


def _run(script: str, *args: str, tmp_path: Path, **env: str) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": ".",
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_path),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "FAKE_KEY": "sk-fake",
            **env,
        },
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(ln for ln in reversed(result.stdout.splitlines()) if ln.startswith("@@"))
    return json.loads(line[2:])


# ---------------------------------------------------------------------------
# A warmed family's first call loads nothing
# ---------------------------------------------------------------------------

_FAMILY_SCRIPT = """
import asyncio, json, os, socket, sys
from routellm.tests.fake_wire import WireUpstream

UP = WireUpstream()
# Were an Ollama model looked up, the lookup would go to litellm's
# default base: keep it on the fake, where it shows in `hits`.
os.environ["OLLAMA_API_BASE"] = UP.base
from litellm import acompletion
from routellm.ollama_models import contain
from routellm.warmup import warm_up

model, suffix, extra = json.loads(sys.argv[1])
# As the server's registry does for every configured model. The fake
# answers as model `m`, and litellm prices a streamed answer under the
# name the server reports, so that name is contained too.
contain([model, model.split("/", 1)[0] + "/m"])
base = None if suffix is None else UP.base + suffix
extra = {k: (UP.base if v == "<base>" else v) for k, v in extra.items()}

opened = []
connect, getaddrinfo = socket.socket.connect, socket.getaddrinfo

def refuse(sock, address, *args):
    opened.append(str(address))
    raise OSError("the warm-up opened a connection")

def unresolved(host, *args, **kwargs):
    opened.append(str(host))
    raise OSError("the warm-up resolved a name")

async def first_call():
    before = set(sys.modules)
    kwargs = dict(extra, **({"api_base": base} if base else {}))
    stream = await acompletion(
        model=model, stream=True, messages=[{"role": "user", "content": "hi"}], **kwargs
    )
    text = ""
    async for chunk in stream:
        text += chunk.choices[0].delta.content or ""
    return text, sorted(set(sys.modules) - before)

socket.socket.connect, socket.getaddrinfo = refuse, unresolved
try:
    warmed = asyncio.run(warm_up([(model, base)]))
finally:
    socket.socket.connect, socket.getaddrinfo = connect, getaddrinfo
text, loaded = asyncio.run(first_call())
print("@@" + json.dumps({"warmed": warmed is not None, "opened": opened, "text": text,
                         "loaded": loaded, "hits": UP.hits}))
"""

# (model, api_base suffix on the fake or None, extra litellm kwargs)
FAMILIES = {
    "anthropic": ("anthropic/claude-3-5-haiku-latest", "", {"api_key": "sk-fake"}),
    "ollama_chat": ("ollama_chat/qwen3:8b", "", {}),
    "ollama": ("ollama/qwen3:8b", "", {}),
    "bedrock": (
        "bedrock/anthropic.claude-3-haiku-20240307-v1:0",
        None,
        {**AWS, "aws_bedrock_runtime_endpoint": "<base>"},
    ),
}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_warmed_family_leaves_nothing_for_its_first_call_to_load(family, tmp_path):
    out = _run(_FAMILY_SCRIPT, json.dumps(FAMILIES[family]), tmp_path=tmp_path)
    # Warmed without opening a connection or resolving a name; the real
    # call then reached the fake (no client left behind by the warm-up)
    # and loaded nothing (cold, it loads dozens of modules: about 25
    # for anthropic, 150 for bedrock). An Ollama model is contained, so
    # its first call is never looked up and needs nothing beyond its
    # provider config.
    assert out["warmed"] is True
    assert out["opened"] == []
    assert out["text"] == "ok"
    assert out["hits"]
    assert not [h for h in out["hits"] if "/api/show" in str(h)]
    assert out["loaded"] == []


# ---------------------------------------------------------------------------
# Only the families the config uses
# ---------------------------------------------------------------------------

_SCOPE_SCRIPT = """
import asyncio, json, sys
from routellm.warmup import warm_up

models = [tuple(m) for m in json.loads(sys.argv[1])]
warmed = asyncio.run(warm_up(models))
probes = ["litellm.llms.edenai", "boto3", "h11"]
print("@@" + json.dumps({"warmed": warmed is not None,
                         "loaded": [m for m in probes if m in sys.modules]}))
"""


def test_an_openai_only_config_warms_no_other_family(tmp_path):
    out = _run(
        _SCOPE_SCRIPT, json.dumps([["openai/m", "http://127.0.0.1:9/v1"]]), tmp_path=tmp_path
    )
    # litellm's provider-config table (it imports edenai's config among
    # others) is built by the first non-OpenAI call only.
    assert out == {"warmed": True, "loaded": []}


def test_a_family_no_endpoint_uses_is_not_warmed(tmp_path):
    models = [["anthropic/claude-3-5-haiku-latest", None], ["openai/m", None]]
    out = _run(_SCOPE_SCRIPT, json.dumps(models), tmp_path=tmp_path)
    # The shared provider-config table, but not Bedrock's boto3 nor the
    # synchronous HTTP stack only Ollama's model lookup uses.
    assert out == {"warmed": True, "loaded": ["litellm.llms.edenai"]}


# ---------------------------------------------------------------------------
# Once per process, never raising, unknown families skipped
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh(monkeypatch):
    """A process that has warmed nothing yet, and a record of each family it warms."""
    calls = []
    monkeypatch.setattr(warmup, "_warmed", set())
    monkeypatch.setattr(warmup, "_configs", lambda family, models: not calls.append(family))
    monkeypatch.setattr(warmup, "_EXTRA", {name: (lambda models: None) for name in warmup._EXTRA})
    return calls


def test_each_family_is_warmed_at_most_once_per_process(fresh):
    warmup.warm_providers([("ollama_chat/a", None), ("ollama_chat/b", "http://127.0.0.1:9")])
    warmup.warm_providers([("ollama_chat/c", None), ("ollama/d", None)])
    assert fresh == ["ollama_chat", "ollama"]


def test_warm_up_runs_openai_path_at_most_once_per_process(fresh, monkeypatch):
    import litellm

    openai_calls = []

    async def fake_acompletion(**kwargs):
        openai_calls.append(kwargs["model"])

        async def _chunks():
            if False:
                yield None

        return _chunks()

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    first = asyncio.run(warmup.warm_up([("ollama_chat/a", None)]))
    assert isinstance(first, float) and first >= 0
    assert openai_calls == ["openai/warm-up"]
    assert fresh == ["ollama_chat"]

    second = asyncio.run(warmup.warm_up([("ollama/b", None)]))
    assert isinstance(second, float) and second >= 0
    assert openai_calls == ["openai/warm-up"]
    assert fresh == ["ollama_chat", "ollama"]

    monkeypatch.setattr(warmup, "_warmed", set())
    third = asyncio.run(warmup.warm_up())
    assert isinstance(third, float) and third >= 0
    assert openai_calls == ["openai/warm-up", "openai/warm-up"]


def test_warm_up_does_not_retry_failed_openai_path_in_same_process(fresh, monkeypatch, caplog):
    import litellm

    openai_calls = []

    async def boom(**kwargs):
        openai_calls.append(kwargs["model"])
        raise RuntimeError("openai warm-up boom")

    monkeypatch.setattr(litellm, "acompletion", boom)
    caplog.set_level(logging.WARNING, logger="routellm.warmup")

    first = asyncio.run(warmup.warm_up([("ollama_chat/a", None)]))
    assert first is None
    assert openai_calls == ["openai/warm-up"]
    assert fresh == ["ollama_chat"]
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1

    second = asyncio.run(warmup.warm_up([("ollama/b", None)]))
    assert isinstance(second, float) and second >= 0
    assert openai_calls == ["openai/warm-up"]
    assert fresh == ["ollama_chat", "ollama"]
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_an_unknown_family_is_skipped_silently(fresh, caplog):
    caplog.set_level(logging.DEBUG, logger="routellm.warmup")
    seconds = warmup.warm_providers([("no-such-provider/m", None), ("", None)])
    assert seconds >= 0
    assert fresh == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_failing_family_is_logged_and_never_raised(fresh, monkeypatch, caplog):
    def boom(models):
        raise RuntimeError("no luck")

    monkeypatch.setitem(warmup._EXTRA, "bedrock", boom)
    warmup.warm_providers(
        [("bedrock/anthropic.claude-3-haiku-20240307-v1:0", None), ("ollama/m", None)]
    )
    # Bedrock failed and is logged; Ollama, after it, was still warmed.
    assert fresh == ["bedrock", "ollama"]
    (record,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "bedrock" in record.getMessage() and "no luck" in record.getMessage()
    # Not retried: once per process, failed or not.
    warmup.warm_providers([("bedrock/x", None)])
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_the_models_of_a_registry_are_its_endpoints_models_and_bases():
    from routellm.endpoints import EndpointRegistry

    registry = EndpointRegistry.from_config(
        {
            "endpoints": {
                "a": {"model": "anthropic/claude-3-5-haiku-latest"},
                "b": {"model": "ollama_chat/m", "api_base": "http://127.0.0.1:11434"},
            }
        }
    )
    assert warmup.endpoint_models(registry) == [
        ("anthropic/claude-3-5-haiku-latest", None),
        ("ollama_chat/m", "http://127.0.0.1:11434"),
    ]


# ---------------------------------------------------------------------------
# Through the real app: startup, and a reload adding a family
# ---------------------------------------------------------------------------

_APP_SCRIPT = """
import json, os, sys, threading
from routellm.tests.fake_wire import WireUpstream

UP = WireUpstream()
os.environ["OLLAMA_API_BASE"] = UP.base
path = os.path.join(os.environ["HOME"], "config.json")
os.environ["ROUTELLM_SYSTEM_CONFIG"] = path
sys.argv = ["x", "--routers", "random"]
BLOCK = os.environ.get("BLOCK_WARM_UP") == "1"

def endpoint(model, suffix=""):
    return {"model": model, "api_base": UP.base + suffix, "api_key_env": "FAKE_KEY"}

def tier(strong, weak):
    return {"router": "random", "threshold": 0.0, "strong": strong, "weak": weak}

config = {
    "endpoints": {"o_a": endpoint("openai/m", "/v1"), "o_b": endpoint("openai/m", "/v1")},
    "tiers": {"default": tier("o_a", "o_b")},
    "cache": {"enabled": False},
    "resilience": {"max_retries": 0},
}
NEW = {"n_a": endpoint("ollama_chat/m"), "n_b": endpoint("ollama_chat/m")}
if os.environ.get("AT_STARTUP") == "1":
    config["endpoints"] |= NEW
    config["tiers"]["t_new"] = tier("n_a", "n_b")
open(path, "w").write(json.dumps(config))

import routellm.openai_server as server
server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
from fastapi.testclient import TestClient

def stream(client, model):
    before = set(sys.modules)
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": True}
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        raw = r.read().decode()
    text = "".join(
        (json.loads(ln[6:])["choices"] or [{"delta": {}}])[0]["delta"].get("content") or ""
        for ln in raw.splitlines() if ln.startswith("data: {")
    )
    return {"status": r.status_code, "text": text, "loaded": sorted(set(sys.modules) - before)}

out = {}
release = threading.Event()
with TestClient(server.app, raise_server_exceptions=False) as client:
    if "t_new" in config["tiers"]:
        out["first"] = stream(client, "t_new")
        print("@@" + json.dumps(out))
        sys.exit(0)
    out["startup_left_ollama_alone"] = "litellm.llms.ollama.common_utils" not in sys.modules
    if BLOCK:
        real = server.warm_providers
        def held(models):
            release.wait(60)
            return real(models)
        server.warm_providers = held
    config["endpoints"] |= NEW
    config["tiers"]["t_new"] = tier("n_a", "n_b")
    open(path, "w").write(json.dumps(config))
    out["applied"] = client.portal.call(server.reload_config, server.app)
    task = server.app.state.provider_warm_up
    out["warming_after_apply"] = not task.done()
    if BLOCK:
        # The new endpoint serves while its family's warm-up is held.
        out["served_while_warming"] = stream(client, "t_new")["text"]
        out["still_warming"] = not task.done()
        release.set()
    async def settled():
        return await server.app.state.provider_warm_up
    client.portal.call(settled)
    out["after"] = stream(client, "t_new")
print("@@" + json.dumps(out))
"""


def test_the_server_warms_the_families_of_its_endpoints_at_startup(tmp_path):
    out = _run(_APP_SCRIPT, tmp_path=tmp_path, AT_STARTUP="1")
    assert out["first"]["status"] == 200
    assert out["first"]["text"] == "ok"
    assert out["first"]["loaded"] == []


def test_a_reload_warms_the_family_it_adds(tmp_path):
    out = _run(_APP_SCRIPT, tmp_path=tmp_path)
    assert out["startup_left_ollama_alone"] is True  # not configured at startup
    assert out["applied"] is True
    assert out["after"]["status"] == 200
    assert out["after"]["text"] == "ok"
    assert out["after"]["loaded"] == []


def test_a_reload_is_served_before_its_warm_up_finishes(tmp_path):
    out = _run(_APP_SCRIPT, tmp_path=tmp_path, BLOCK_WARM_UP="1")
    assert out["applied"] is True
    assert out["warming_after_apply"] is True
    assert out["served_while_warming"] == "ok"
    assert out["still_warming"] is True
    assert out["after"]["text"] == "ok"
