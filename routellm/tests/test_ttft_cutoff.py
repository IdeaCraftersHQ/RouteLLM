"""Time-to-first-token cutoff (`ttft_timeout_ms`) for streamed requests.

The unit cases drive `routellm.streaming`, the failure class, the
resilience layer and the config models directly. The server cases boot
the real app in a subprocess (it parses `sys.argv` at import) against
fake upstreams living in that subprocess, so it can ask them whether an
abandoned stream's connection was closed while it is still running.
Delays are short; elapsed-time bounds are generous because the test
host may be shared.
"""

import asyncio
import json
import os
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path

import pytest
from pydantic import ValidationError

from routellm.endpoints import Endpoint, EndpointRegistry, Tier
from routellm.failures import FailureClass, FirstTokenTimeout, classify
from routellm.resilience import Resilience, ResilienceConfig
from routellm.routers.routers import ROUTER_CLS
from routellm.streaming import RoutedStream, carries_content, open_within
from routellm.tests import optional
from routellm.tests.audit_fixture import audit_section
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

REPO_ROOT = Path(__file__).resolve().parents[2]

ROLE = {"choices": [{"delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
TEXT = {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]}


class _Upstream:
    """An async chunk iterator: `chunks[i]` is sent after `waits[i]` seconds."""

    def __init__(self, chunks, waits=None):
        self.chunks = list(chunks)
        self.waits = list(waits or [0] * len(chunks))
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.chunks:
            raise StopAsyncIteration
        await asyncio.sleep(self.waits.pop(0))
        return self.chunks.pop(0)

    async def aclose(self):
        self.closed = True


async def _drain(stream):
    return [c async for c in stream]


# ---------------------------------------------------------------------------
# What counts as the first token
# ---------------------------------------------------------------------------


def test_only_a_chunk_with_answer_content_counts_as_the_first_token():
    assert not carries_content(ROLE)
    assert not carries_content({"choices": [{"delta": {}, "finish_reason": None}]})
    assert not carries_content({"choices": [], "usage": {"total_tokens": 3}})
    assert carries_content(TEXT)
    assert carries_content({"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]})
    assert carries_content({"choices": [{"delta": {"reasoning_content": "hm"}}]})
    assert carries_content({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    assert carries_content("an unknown shape")


def test_open_until_content_holds_the_role_chunk_and_replays_it_first():
    upstream = _Upstream([ROLE, TEXT])
    stream = asyncio.run(RoutedStream.open(upstream, until_content=True))
    assert upstream.chunks == []  # both read before the stream is handed out
    assert asyncio.run(_drain(stream)) == [ROLE, TEXT]


def test_open_without_cutoff_still_commits_at_the_first_chunk():
    upstream = _Upstream([ROLE, TEXT])
    asyncio.run(RoutedStream.open(upstream))
    assert upstream.chunks == [TEXT]


def test_a_stream_ending_before_any_content_is_served_as_it_is():
    stream = asyncio.run(RoutedStream.open(_Upstream([ROLE]), until_content=True))
    assert asyncio.run(_drain(stream)) == [ROLE]


# ---------------------------------------------------------------------------
# The cutoff itself
# ---------------------------------------------------------------------------


def test_expiry_raises_first_token_timeout_and_closes_the_upstream():
    upstream = _Upstream([ROLE, TEXT], waits=[0, 5])

    async def run():
        started = time.monotonic()
        with pytest.raises(FirstTokenTimeout) as info:
            await open_within(lambda: RoutedStream.open(upstream, until_content=True), "a", 100)
        elapsed = time.monotonic() - started
        await asyncio.sleep(0)
        others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        return info.value, elapsed, others

    error, elapsed, others = asyncio.run(run())
    assert upstream.closed
    assert others == []
    assert 0.09 <= elapsed < 2.0
    assert (error.endpoint, error.cutoff_ms) == ("a", 100)
    assert "100 ms" in str(error)


def test_first_token_inside_the_cutoff_is_served():
    upstream = _Upstream([ROLE, TEXT], waits=[0, 0.02])
    stream = asyncio.run(
        open_within(lambda: RoutedStream.open(upstream, until_content=True), "a", 2000)
    )
    assert not upstream.closed
    assert asyncio.run(_drain(stream)) == [ROLE, TEXT]


def test_no_cutoff_waits_as_long_as_it_takes():
    upstream = _Upstream([TEXT], waits=[0.2])
    stream = asyncio.run(open_within(lambda: RoutedStream.open(upstream), "a", None))
    assert asyncio.run(_drain(stream)) == [TEXT]


def test_a_timeout_from_inside_is_not_relabelled():
    async def opening():
        raise TimeoutError("inner")

    with pytest.raises(TimeoutError) as info:
        asyncio.run(open_within(opening, "a", 5000))
    assert not isinstance(info.value, FirstTokenTimeout)


def test_expiry_has_its_own_failure_class():
    assert classify(FirstTokenTimeout("a", 100)) is FailureClass.FIRST_TOKEN_TIMEOUT
    assert classify(TimeoutError()) is FailureClass.TIMEOUT


# ---------------------------------------------------------------------------
# Retries and breaker: as a per-attempt timeout
# ---------------------------------------------------------------------------


def _resilience(**config):
    res = Resilience(ResilienceConfig(initial_backoff_ms=1, retry_jitter=0, **config))
    return res


def _expiring(calls):
    async def call():
        calls.append(1)
        raise FirstTokenTimeout("a", 100)

    return call


def test_expiry_is_retried_like_a_timeout_and_counts_on_the_breaker():
    res, calls = _resilience(max_retries=2), []
    with pytest.raises(FirstTokenTimeout):
        asyncio.run(res.wrap_acompletion("a", _expiring(calls), defer_success=True))
    assert len(calls) == 3
    assert res.get_cb("a").failures == 3
    assert res.cooling("a") is None


def test_expiry_is_not_retried_when_timeouts_are_not():
    res, calls = _resilience(max_retries=2, retry_on_timeout=False), []
    with pytest.raises(FirstTokenTimeout):
        asyncio.run(res.wrap_acompletion("a", _expiring(calls)))
    assert len(calls) == 1
    assert res.get_cb("a").failures == 1


# ---------------------------------------------------------------------------
# Config: validation and precedence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -5, 1.5, "100", True])
def test_cutoff_must_be_a_positive_integer(bad):
    with pytest.raises(ValidationError):
        Endpoint(name="a", model="m", ttft_timeout_ms=bad)
    with pytest.raises(ValidationError):
        Tier(name="t", strong="a", weak="b", ttft_timeout_ms=bad)


def test_unset_means_no_cutoff():
    assert Endpoint(name="a", model="m").ttft_timeout_ms is None
    registry = EndpointRegistry.from_config(
        {
            "endpoints": {"a": {"model": "m"}, "b": {"model": "m"}},
            "tiers": {"t": {"strong": "a", "weak": "b"}},
        }
    )
    assert registry.ttft_timeout_ms("a", ["t"]) is None


def test_endpoint_wins_then_the_deepest_tier_that_sets_one():
    registry = EndpointRegistry.from_config(
        {
            "endpoints": {
                "a": {"model": "m", "ttft_timeout_ms": 900},
                "b": {"model": "m"},
                "c": {"model": "m"},
            },
            "tiers": {
                "outer": {"strong": "inner", "weak": "c", "ttft_timeout_ms": 500},
                "inner": {"strong": "a", "weak": "b", "ttft_timeout_ms": 200},
                "plain": {"strong": "a", "weak": "c"},
            },
        }
    )
    assert registry.ttft_timeout_ms("a", ["outer", "inner"]) == 900
    assert registry.ttft_timeout_ms("b", ["outer", "inner"]) == 200
    assert registry.ttft_timeout_ms("c", ["outer"]) == 500
    assert registry.ttft_timeout_ms("c", ["outer", "plain"]) == 500
    assert registry.ttft_timeout_ms("c", ["plain"]) is None
    assert registry.ttft_timeout_ms("c", [None]) is None
    assert registry.ttft_timeout_ms("not_configured", ["inner"]) == 200


# ---------------------------------------------------------------------------
# Which tiers a candidate was reached through
# ---------------------------------------------------------------------------


class _PinWeak:
    """Always the weak side, so every walk below is fixed."""

    def route(self, prompt, threshold, pair):
        return pair.weak


ROUTER_CLS["ttft_pin_weak"] = lambda **_: _PinWeak()

_LEAVES = ("p", "s", "x", "y", "z", "own", "g1", "g2", "h1", "h2", "f1", "f2")


def _tier(strong, weak, cutoff=None):
    spec = {"router": "ttft_pin_weak", "threshold": 0.5, "strong": strong, "weak": weak}
    return spec if cutoff is None else {**spec, "ttft_timeout_ms": cutoff}


#: The routed pick is always the weak side, its sibling the strong one.
#: `default` -> p, sibling d1 -> d2 -> s (descended by weak sides).
#: `grouped` -> group pool, sibling gdeep -> group pool2.
#: `plain_top` -> own (its own cutoff), sibling plain -> z (no cutoff set).
#: `fb`, a request fallback -> f1, sibling fbdeep -> f2.
_CUTOFF_TIERS = {
    "default": _tier("d1", "p", 1000),
    "d1": _tier("x", "d2", 2000),
    "d2": _tier("y", "s", 3000),
    "grouped": _tier("gdeep", "pool", 1500),
    "gdeep": _tier("x", "pool2", 2500),
    "plain_top": _tier("plain", "own"),
    "plain": _tier("x", "z"),
    "fb": _tier("fbdeep", "f1", 700),
    "fbdeep": _tier("x", "f2", 800),
}


def _cutoffs_seen(monkeypatch, model, fallbacks=None):
    """Return `{endpoint: cutoff}` for every candidate a streamed walk tries.

    `open_within` is where the cutoff is applied; here it records the
    value and fails the attempt, so the walk goes on to every candidate
    without any upstream call.
    """
    import routellm.controller as controller_module
    from routellm.auth import Principal
    from routellm.caching import CacheConfig
    from routellm.controller import Controller
    from routellm.policy import parse_policy

    monkeypatch.setenv("FAKE_KEY", "sk-fake")
    seen: dict[str, int | None] = {}

    async def recording(opening, endpoint, cutoff_ms):
        seen[endpoint] = cutoff_ms
        raise RuntimeError("attempt failed on purpose")

    monkeypatch.setattr(controller_module, "open_within", recording)
    endpoint = {
        "model": "openai/m",
        "api_base": "http://127.0.0.1:1/v1",
        "api_key_env": "FAKE_KEY",
        "tags": ["local", "jur:ca"],
    }
    endpoints = {name: dict(endpoint) for name in _LEAVES}
    endpoints["own"]["ttft_timeout_ms"] = 4000
    registry = EndpointRegistry.from_config(
        {
            "endpoints": endpoints,
            "groups": {
                "pool": {"members": {"g1": 1, "g2": 1}},
                "pool2": {"members": {"h1": 1, "h2": 1}},
            },
            "tiers": _CUTOFF_TIERS,
        }
    )
    policy = parse_policy(
        {
            "classes": {
                "open": {"treatment": "raw", "reach": ["local"], "tiers": list(_CUTOFF_TIERS)}
            },
            "principals": {"caller": {"classes": ["open"], "fallbacks": True}},
        },
        "p.yaml",
    )
    controller = Controller(
        routers=["ttft_pin_weak"],
        endpoints=registry,
        default_router="ttft_pin_weak",
        policy=policy,
        cache_config=CacheConfig(enabled=False),
        resilience_config=ResilienceConfig(max_retries=0, initial_backoff_ms=1),
        progress_bar=False,
    )
    controller.pick_random = lambda: 0.0

    async def run():
        with pytest.raises(RuntimeError, match="on purpose"):
            await controller.acompletion(
                model=model,
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
                declared_class="open",
                principal=Principal("caller"),
                fallbacks=fallbacks,
            )

    asyncio.run(run())
    return seen


def test_the_routed_pick_and_a_descended_sibling_take_their_own_deepest_tier(monkeypatch):
    # p is reached through `default` alone; s through default, d1 and d2, which
    # are not on the decision path but are the tiers s belongs to.
    assert _cutoffs_seen(monkeypatch, "default") == {"p": 1000, "s": 3000}


def test_a_nested_pick_and_its_endpoint_sibling_share_the_path(monkeypatch):
    # d1 -> d2 -> s; the sibling y is d2's other side.
    assert _cutoffs_seen(monkeypatch, "d1") == {"s": 3000, "y": 3000}


def test_group_members_take_the_tier_their_group_was_reached_through(monkeypatch):
    # pool is the routed pick (grouped); pool2 is reached by descending
    # the sibling gdeep, so its members take gdeep's cutoff.
    assert _cutoffs_seen(monkeypatch, "grouped") == {"g1": 1500, "g2": 1500, "h1": 2500, "h2": 2500}


def test_the_endpoint_value_wins_and_no_tier_value_means_none(monkeypatch):
    assert _cutoffs_seen(monkeypatch, "plain_top") == {"own": 4000, "z": None}


def test_a_request_fallback_tier_resolves_from_its_own_walk(monkeypatch):
    assert _cutoffs_seen(monkeypatch, "default", fallbacks=["fb"]) == {
        "p": 1000,
        "s": 3000,
        "f1": 700,
        "f2": 800,
    }


# ---------------------------------------------------------------------------
# Startup warm-up: the first request does not pay litellm's lazy loading
# ---------------------------------------------------------------------------

_WARM_SCRIPT = """
import asyncio, json, socket, sys
from litellm import acompletion
from routellm.tests.fake_upstream import FakeUpstream
from routellm.warmup import warm_up

UP = FakeUpstream("A")
connect = socket.socket.connect

def refuse(*args):
    raise AssertionError("the warm-up opened a connection")

async def first_call():
    before = len(sys.modules)
    stream = await acompletion(
        model="openai/m", api_base=UP.base, api_key="sk-fake", stream=True,
        messages=[{"role": "user", "content": "hi"}],
    )
    async for _ in stream:
        pass
    return len(sys.modules) - before

socket.socket.connect = refuse
warmed = asyncio.run(warm_up())
socket.socket.connect = connect
print(json.dumps({"warmed": warmed is not None, "loaded": asyncio.run(first_call()),
                  "hits": len(UP.hits)}))
"""


def test_the_startup_warm_up_leaves_nothing_for_the_first_call_to_load(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", _WARM_SCRIPT],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": ".",
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_path),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        },
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    # Warmed without opening a connection; the real call then went to the
    # upstream (no client left behind by the warm-up) and loaded nothing
    # (a cold first call loads several hundred modules).
    assert out == {"warmed": True, "loaded": 0, "hits": 1}


# ---------------------------------------------------------------------------
# Through the real app
# ---------------------------------------------------------------------------

_SCRIPT = """
import json, sys, time
sys.argv = ["x", "--routers", "random"]
import os
os.environ["ROUTELLM_SYSTEM_CONFIG"] = {config_path!r}
from routellm.tests.fake_upstream import FakeUpstream
A = FakeUpstream("A")  # strong side: the pick at threshold 0
B = FakeUpstream("B")  # weak side: its sibling
config = json.loads({config!r})
for name, fake in (("a", A), ("b", B)):
    config["endpoints"][name]["api_base"] = fake.base
open({config_path!r}, "w").write(json.dumps(config))
TELEMETRY = "telemetry" in config
if TELEMETRY:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    import routellm.telemetry as telemetry
    MEM = InMemorySpanExporter()
    telemetry._exporter = lambda cfg: MEM
import routellm.openai_server as server
server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
from fastapi.testclient import TestClient

def until(cond, deadline=5.0):
    end = time.monotonic() + deadline
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)
    return cond()

def stream(client, text="hi"):
    body = {{"model": "default", "messages": [{{"role": "user", "content": text}}], "stream": True}}
    started = time.monotonic()
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        raw = r.read().decode()
    elapsed = time.monotonic() - started
    lines = [ln[6:] for ln in raw.splitlines() if ln.startswith("data: ")]
    raw = "" if lines else raw
    chunks = [json.loads(ln) for ln in lines if ln != "[DONE]"]
    text = "".join((c["choices"][0]["delta"].get("content") or "")
                   for c in chunks if c.get("choices"))
    return {{"status": r.status_code, "text": text, "done": lines[-1:] == ["[DONE]"],
             "elapsed": elapsed, "body": json.loads(raw) if raw else None}}

def plain(client):
    body = {{"model": "default", "messages": [{{"role": "user", "content": "hi"}}]}}
    started = time.monotonic()
    r = client.post("/v1/chat/completions", json=body)
    return {{"status": r.status_code, "elapsed": time.monotonic() - started,
             "text": r.json()["choices"][0]["message"]["content"] if r.status_code == 200 else None}}

def reset(a_first=0.0, b_first=0.0, a_delay=0.0):
    A.first_delay, B.first_delay, A.delay = a_first, b_first, a_delay
    A.hits.clear(); B.hits.clear()

out = {{}}
with TestClient(server.app, raise_server_exceptions=False) as client:
    server.CONTROLLER.cache.config.enabled = False
    # No warm-up request: the server's startup pays litellm's lazy
    # imports, so the first request is timed like any other.
{body}
    if "metrics" in config:
        out["metrics"] = client.get("/metrics").text
    if TELEMETRY:
        telemetry._provider.force_flush()
        out["spans"] = [dict(s.attributes) for s in MEM.get_finished_spans()]
out["dropped"] = {{"a": A.dropped, "b": B.dropped}}
print("@@RESULT@@" + json.dumps(out))
"""


def _serve(tmp_path, config, body):
    audit = audit_section(tmp_path)
    config = {**config, "audit": audit, "resilience": {"max_retries": 0}}
    if find_spec("prometheus_client") is not None:
        config["metrics"] = {"enabled": True}
    if find_spec("opentelemetry.sdk") is not None:
        config["telemetry"] = {"enabled": True}
    indented = "\n".join("    " + line for line in body.strip("\n").splitlines())
    script = _SCRIPT.format(
        config=json.dumps(config), config_path=str(tmp_path / "config.json"), body=indented
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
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
        },
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(ln for ln in reversed(result.stdout.splitlines()) if "@@RESULT@@" in ln)
    out = json.loads(line.split("@@RESULT@@", 1)[1])
    path = Path(audit["path"])
    out["audit"] = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    return out


def _endpoints(**extra):
    return {
        name: {"model": f"openai/model-{name}", "api_key_env": "FAKE_KEY", **extra.get(name, {})}
        for name in ("a", "b")
    }


_TIER = {"router": "random", "threshold": 0.0, "strong": "a", "weak": "b"}

#: Tier cutoff 300 ms. A first chunk 3 s late on `a` is cut off and `b`
#: serves; 50 ms late is served by `a`; both late is the error; a slow
#: non-streamed answer and a slow-to-answer-headers stream follow.
_TIER_RUN = """
reset(a_first=3.0)
out["late"] = stream(client)
out["late_closed"] = until(lambda: A.dropped >= 1)
out["late_hits"] = [len(A.hits), len(B.hits)]

reset(a_first=0.05)
out["inside"] = stream(client)
out["inside_hits"] = [len(A.hits), len(B.hits)]

reset(a_first=3.0, b_first=3.0)
out["both"] = stream(client)
out["both_closed"] = until(lambda: A.dropped >= 2 and B.dropped >= 1)

reset(a_delay=0.6)
out["plain"] = plain(client)
out["plain_hits"] = [len(A.hits), len(B.hits)]

reset(a_delay=3.0)
out["headers"] = stream(client)
out["headers_hits"] = [len(A.hits), len(B.hits)]
"""


@pytest.fixture(scope="module")
def tier_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ttft_tier")
    config = {
        "endpoints": _endpoints(),
        "tiers": {"default": {**_TIER, "ttft_timeout_ms": 300}},
    }
    return _serve(tmp, config, _TIER_RUN)


@pytest.mark.slow
def test_a_late_first_chunk_falls_over_to_the_sibling_within_the_bound(tier_run):
    late = tier_run["late"]
    assert late["status"] == 200
    assert late["text"] == "hello from B" and late["done"]
    assert tier_run["late_hits"] == [1, 1]
    # Cut off at 300 ms, not after the 3 s the upstream would take.
    assert 0.3 <= late["elapsed"] < 2.5


@pytest.mark.slow
def test_the_abandoned_stream_is_closed(tier_run):
    # An httpx-backed stream: the transport also drops the connection
    # when the read is cancelled, so this holds even without the
    # router's own close. The next test is the one that pins that close.
    assert tier_run["late_closed"]
    assert tier_run["both_closed"]


#: Endpoint `a` answers with a stream that is not an httpx response (as a
#: provider SDK of its own, or a custom handler, may): cancelling its read
#: releases nothing, so only the router's explicit close does.
_FOREIGN_STREAM_RUN = """
import asyncio
import routellm.controller as controller_module

class Foreign:
    closed = False

    def __init__(self):
        self.sent = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.sent:
            self.sent = True
            return {"choices": [{"delta": {"role": "assistant", "content": ""},
                                 "finish_reason": None}]}
        await asyncio.Event().wait()

    async def aclose(self):
        Foreign.closed = True

real = controller_module.acompletion

async def calling(**kwargs):
    if kwargs["model"] == "openai/model-a":
        return Foreign()
    return await real(**kwargs)

controller_module.acompletion = calling
out["foreign"] = stream(client)
out["foreign_closed"] = Foreign.closed
"""


@pytest.mark.slow
def test_an_abandoned_stream_that_is_not_an_httpx_response_is_closed(tmp_path):
    config = {"endpoints": _endpoints(), "tiers": {"default": {**_TIER, "ttft_timeout_ms": 300}}}
    out = _serve(tmp_path, config, _FOREIGN_STREAM_RUN)
    assert out["foreign"]["status"] == 200 and out["foreign"]["text"] == "hello from B"
    assert out["foreign_closed"]


@pytest.mark.slow
def test_a_first_chunk_inside_the_bound_is_served_by_the_pick(tier_run):
    inside = tier_run["inside"]
    assert inside["status"] == 200 and inside["text"] == "hello from A" and inside["done"]
    assert tier_run["inside_hits"] == [1, 0]


@pytest.mark.slow
def test_every_candidate_expiring_is_a_502_naming_the_cutoff(tier_run):
    both = tier_run["both"]
    assert both["status"] == 502
    assert both["body"]["code"] == "first_token_timeout"
    assert both["body"]["type"] == "server_error"
    assert "first token" in both["body"]["message"]
    assert "model-" not in json.dumps(both["body"])  # no upstream detail
    assert 0.6 <= both["elapsed"] < 2.5


@pytest.mark.slow
def test_a_slow_non_streamed_answer_is_untouched(tier_run):
    assert tier_run["plain"]["status"] == 200
    assert tier_run["plain"]["text"] == "hello from A"
    assert tier_run["plain_hits"] == [1, 0]
    assert tier_run["plain"]["elapsed"] >= 0.6


@pytest.mark.slow
def test_waiting_for_headers_counts_toward_the_cutoff(tier_run):
    headers = tier_run["headers"]
    assert headers["status"] == 200 and headers["text"] == "hello from B"
    assert headers["elapsed"] < 2.5
    assert tier_run["headers_hits"] == [1, 1]


@pytest.mark.slow
def test_expiry_is_named_in_the_audit_walk_and_the_failed_reason(tier_run):
    events = tier_run["audit"]
    walk = next(e["routing"]["walk"] for e in events if (e.get("routing") or {}).get("walk"))
    assert [(w["endpoint"], w["outcome"]) for w in walk] == [("a", "failed"), ("b", "served")]
    assert walk[0]["failure_class"] == "first_token_timeout"
    failed = [e for e in events if e.get("outcome") == "failed"]
    assert [e["reason"] for e in failed] == ["first_token_timeout"]


@pytest.mark.slow
def test_expiry_is_a_metrics_label(tier_run):
    if "metrics" not in tier_run:
        optional.absent("metrics", "metrics extra not installed")
    series = 'routellm_candidate_failures_total{endpoint="a",failure_class="first_token_timeout"}'
    # The late stream, both-expired, and the slow headers.
    assert f"{series} 3.0" in tier_run["metrics"]
    assert 'endpoint="b",failure_class="first_token_timeout"} 1.0' in tier_run["metrics"]


@pytest.mark.slow
def test_expiry_is_on_the_attempt_span(tier_run):
    if "spans" not in tier_run:
        optional.absent("telemetry", "telemetry extra not installed")
    classes = [s.get("routellm.attempt.failure_class") for s in tier_run["spans"]]
    assert "first_token_timeout" in classes
    timed = [s for s in tier_run["spans"] if s.get("routellm.attempt.failure_class")]
    assert {s["routellm.attempt.outcome"] for s in timed} == {"timeout"}


@pytest.mark.slow
def test_an_endpoint_cutoff_wins_over_the_tier_and_others_keep_the_tier(tmp_path):
    config = {
        "endpoints": _endpoints(a={"ttft_timeout_ms": 2000}),
        "tiers": {"default": {**_TIER, "ttft_timeout_ms": 300}},
    }
    out = _serve(
        tmp_path,
        config,
        """
reset(a_first=0.7)
out["endpoint"] = stream(client)
out["endpoint_hits"] = [len(A.hits), len(B.hits)]
reset(a_first=3.0, b_first=0.7)
out["tier"] = stream(client)
""",
    )
    # 0.7 s is inside a's own 2000 ms though past the tier's 300 ms.
    assert out["endpoint"]["text"] == "hello from A"
    assert out["endpoint_hits"] == [1, 0]
    # b has none of its own: the tier's 300 ms cuts its 0.7 s off.
    assert out["tier"]["status"] == 502
    assert out["tier"]["body"]["code"] == "first_token_timeout"
    assert 2.0 <= out["tier"]["elapsed"] < 4.0
