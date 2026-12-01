"""Per-request cost through the real app and the controller's traces.

Server cases run in a subprocess (one process serves one app)
against local fake upstreams that report 3 prompt and 3 completion
tokens. Trace cases drive a `Controller` directly. Nothing leaves the
machine.
"""

import asyncio
import os

import pytest

from routellm.caching import CacheConfig
from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.test_audit_server import KEY_A, _run

pytestmark = pytest.mark.slow

# USD per 1M tokens; 3 in + 3 out on every call.
PRICED = {
    "a": {"price": {"input": 4.0, "output": 4.0}},
    "b": {"price": {"input": 1.0, "output": 1.0}},
}
COST = {"a": 24 / 1e6, "b": 6 / 1e6}
# Threshold 1 sends the random router to the weak side, so the baseline
# (the strong side, `a`) differs from what served.
WEAK_TIERS = {
    "tiers": {
        "default": {"router": "random", "threshold": 1.0, "strong": "a", "weak": "b"},
        "extra": {"router": "random", "threshold": 1.0, "strong": "a", "weak": "b"},
    }
}

# The app's own ledger; the process-wide default must stay untouched.
_LEDGER = """
import dataclasses
from routellm.cost import LEDGER
def ledger():
    assert not LEDGER.snapshot(), "the server recorded into the process-wide ledger"
    snap = server.app.state.ledger.snapshot()
    return [[k[0], k[1], dataclasses.asdict(v)] for k, v in snap.items()]
"""


def _ledger(out):
    return {(p, e): v for p, e, v in out["ledger"]}


def test_priced_request_carries_cost_in_the_response_event_and_ledger(tmp_path):
    out = _run(
        tmp_path,
        _LEDGER
        + f"""
h = H("{KEY_A}", **{{"X-Data-Class": "open"}})
r1 = client.post("/v1/chat/completions", json=BODY, headers=h)
r2 = client.post("/v1/chat/completions", json=BODY, headers=h)
emit({{"bodies": [r1.json(), r2.json()], "events": events(), "ledger": ledger()}})
""",
        ep_extra=PRICED,
        config_extra=WEAK_TIERS,
    )
    first, second = out["events"]
    served = first["endpoint"]
    assert served == "b"
    key = out["bodies"][0]["routellm"]
    assert key["path"] and key["cost_usd"] == pytest.approx(COST["b"])
    assert key["baseline_cost_usd"] == pytest.approx(COST["a"])
    assert first["cost_usd"] == pytest.approx(COST["b"])
    assert first["baseline_cost_usd"] == pytest.approx(COST["a"])
    # A cache hit reached no upstream, so it spent nothing.
    assert second["cache"] == "hit" and second["cost_usd"] == 0.0
    assert out["bodies"][1]["routellm"]["cost_usd"] == 0.0
    entry = _ledger(out)[("team-a", "b")]
    assert entry["requests"] == 2 and entry["unpriced"] == 0
    assert entry["cost_usd"] == pytest.approx(COST["b"])


def test_free_endpoint_costs_zero(tmp_path):
    out = _run(
        tmp_path,
        f"""
r = client.post("/v1/chat/completions", json=BODY, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
emit({{"body": r.json(), "events": events()}})
""",
        ep_extra={"a": {"free": True}, "b": {"free": True}},
        config_extra=WEAK_TIERS,
    )
    (event,) = out["events"]
    assert (event["cost_usd"], event["baseline_cost_usd"]) == (0.0, 0.0)
    assert out["body"]["routellm"]["cost_usd"] == 0.0


def test_unpriced_endpoint_costs_null_and_is_counted_unpriced(tmp_path):
    out = _run(
        tmp_path,
        _LEDGER
        + f"""
r = client.post("/v1/chat/completions", json=BODY, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
emit({{"body": r.json(), "events": events(), "ledger": ledger()}})
""",
    )
    (event,) = out["events"]
    assert event["cost_usd"] is None and event["baseline_cost_usd"] is None
    key = out["body"]["routellm"]
    assert key["cost_usd"] is None and key["baseline_cost_usd"] is None
    ((_, entry),) = _ledger(out).items()
    assert entry["requests"] == 1 and entry["unpriced"] == 1 and entry["cost_usd"] == 0.0


def test_ledger_and_response_cost_do_not_need_audit(tmp_path):
    out = _run(
        tmp_path,
        _LEDGER
        + """
r = client.post("/v1/chat/completions", json=BODY)
emit({"body": r.json(), "ledger": ledger()})
""",
        policy=False,
        auth=False,
        audit=False,
        ep_extra=PRICED,
        config_extra=WEAK_TIERS,
    )
    assert out["body"]["routellm"]["cost_usd"] == pytest.approx(COST["b"])
    assert _ledger(out)[(None, "b")]["cost_usd"] == pytest.approx(COST["b"])


_STREAM = """
h = H("{key}", **{{"X-Data-Class": "open"}})
body = {{**BODY, "stream": True{options}}}
with client.stream("POST", "/v1/chat/completions", json=body, headers=h) as r:
    list(r.iter_lines())
emit({{"events": events(), "ledger": ledger()}})
"""


def test_streamed_cost_is_recorded_at_stream_end_from_reported_usage(tmp_path):
    out = _run(
        tmp_path,
        _LEDGER + _STREAM.format(key=KEY_A, options=', "stream_options": {"include_usage": True}'),
        ep_extra=PRICED,
        config_extra=WEAK_TIERS,
    )
    decision, outcome = out["events"]
    assert decision["phase"] == "decision" and decision["cost_usd"] is None
    assert outcome["phase"] == "outcome" and outcome["outcome"] == "served"
    assert (outcome["tokens_in"], outcome["tokens_out"]) == (3, 3)
    assert outcome["cost_usd"] == pytest.approx(COST["b"])
    assert outcome["baseline_cost_usd"] == pytest.approx(COST["a"])
    entry = _ledger(out)[("team-a", "b")]
    assert entry["requests"] == 1 and entry["tokens_in"] == 3


def test_stream_without_reported_usage_costs_null(tmp_path):
    # Asked for usage, the upstream reports none.
    out = _run(
        tmp_path,
        _LEDGER + "B.stream_usage = False\n" + _STREAM.format(key=KEY_A, options=""),
        ep_extra=PRICED,
        config_extra=WEAK_TIERS,
    )
    _, outcome = out["events"]
    assert outcome["outcome"] == "served"
    assert outcome["cost_usd"] is None and outcome["baseline_cost_usd"] is None
    assert _ledger(out)[("team-a", "b")]["unpriced"] == 1


# --- cached prompt tokens -----------------------------------------------------

# 1000 prompt tokens, of which 600 cache reads and 100 cache writes, and 10
# completion tokens. `b` prices reads and writes; `a` (the baseline) does
# not, so its cached tokens fall back to its input price.
CACHE_USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 10,
    "total_tokens": 1010,
    "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 100},
}
CACHE_PRICED = {
    "a": {"price": {"input": 4.0, "output": 4.0}},
    "b": {"price": {"input": 2.0, "output": 4.0, "cache_read": 0.5, "cache_write": 2.5}},
}
# b: 300 x 2 + 600 x 0.5 + 100 x 2.5 + 10 x 4; a: 1010 x 4
CACHE_COST = {"a": 4040 / 1e6, "b": 1190 / 1e6}


def test_cached_tokens_are_priced_at_their_rates_in_the_response_event_and_ledger(tmp_path):
    out = _run(
        tmp_path,
        _LEDGER
        + f"""
B.usage = {CACHE_USAGE!r}
r = client.post("/v1/chat/completions", json=BODY, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
emit({{"body": r.json(), "events": events(), "ledger": ledger()}})
""",
        ep_extra=CACHE_PRICED,
        config_extra=WEAK_TIERS,
    )
    (event,) = out["events"]
    assert (event["cache_read_tokens"], event["cache_write_tokens"]) == (600, 100)
    assert event["cost_usd"] == pytest.approx(CACHE_COST["b"])
    assert event["baseline_cost_usd"] == pytest.approx(CACHE_COST["a"])
    assert out["body"]["routellm"]["cost_usd"] == pytest.approx(CACHE_COST["b"])
    assert _ledger(out)[("team-a", "b")]["cost_usd"] == pytest.approx(CACHE_COST["b"])


def test_streamed_cached_tokens_are_priced_at_their_rates(tmp_path):
    out = _run(
        tmp_path,
        _LEDGER
        + f"B.usage = {CACHE_USAGE!r}\n"
        + _STREAM.format(key=KEY_A, options=', "stream_options": {"include_usage": True}'),
        ep_extra=CACHE_PRICED,
        config_extra=WEAK_TIERS,
    )
    _, outcome = out["events"]
    assert (outcome["cache_read_tokens"], outcome["cache_write_tokens"]) == (600, 100)
    assert outcome["cost_usd"] == pytest.approx(CACHE_COST["b"])
    assert outcome["baseline_cost_usd"] == pytest.approx(CACHE_COST["a"])
    assert _ledger(out)[("team-a", "b")]["cost_usd"] == pytest.approx(CACHE_COST["b"])


# --- traces ------------------------------------------------------------------

_USER = [{"role": "user", "content": "hi"}]


@pytest.fixture
def ups():
    made = {name: FakeUpstream(name) for name in "ab"}
    yield made
    for fake in made.values():
        fake.server.shutdown()
        fake.server.server_close()


def _controller(ups, tmp_path, cache=False):
    os.environ["FAKE_UPSTREAM_KEY"] = "sk-fake"
    endpoints = {
        name: {
            "model": f"openai/model-{name}",
            "api_base": ups[name].base,
            "api_key_env": "FAKE_UPSTREAM_KEY",
            "extra": {"max_retries": 0},
            **PRICED[name],
        }
        for name in ups
    }
    # The suite's "random" router picks the weak side: `b`.
    registry = EndpointRegistry.from_config(
        {
            "endpoints": endpoints,
            "tiers": {
                "default": {"router": "random", "threshold": 0.0, "strong": "a", "weak": "b"}
            },
        }
    )
    controller = Controller(
        routers=["random"],
        endpoints=registry,
        cache_config=CacheConfig(enabled=cache, db_path=str(tmp_path / "cache.db")),
    )
    controller.resilience.config.max_retries = 0
    traces = []
    # Recording on, so a stream's end builds its trace; the write is captured.
    controller.quality_manager.fine_tune_config.enabled = True
    controller.quality_manager.record_trace = lambda *a, **kw: traces.append(kw)
    return controller, traces


def test_trace_carries_the_cost_of_a_non_streamed_request(ups, tmp_path):
    controller, traces = _controller(ups, tmp_path)
    asyncio.run(controller.acompletion(model="default", messages=_USER))
    (trace,) = traces
    assert trace["endpoint"] == "b"
    assert trace["cost_usd"] == pytest.approx(COST["b"])


def test_trace_of_a_cache_hit_costs_zero(ups, tmp_path):
    controller, traces = _controller(ups, tmp_path, cache=True)
    asyncio.run(controller.acompletion(model="default", messages=_USER))
    asyncio.run(controller.acompletion(model="default", messages=_USER))
    assert [t["cost_usd"] for t in traces] == [pytest.approx(COST["b"]), 0.0]


def _stream(controller, **kwargs):
    async def go():
        stream = await controller.acompletion(
            model="default", messages=_USER, stream=True, **kwargs
        )
        [chunk async for chunk in stream]

    asyncio.run(go())


def test_stream_trace_carries_the_cost_from_reported_usage(ups, tmp_path):
    controller, traces = _controller(ups, tmp_path)
    _stream(controller, stream_options={"include_usage": True})
    (trace,) = traces
    assert trace["cost_usd"] == pytest.approx(COST["b"])


def test_traces_price_cached_tokens_at_their_rates(ups, tmp_path, monkeypatch):
    monkeypatch.setitem(PRICED, "b", CACHE_PRICED["b"])
    controller, traces = _controller(ups, tmp_path)
    ups["b"].usage = CACHE_USAGE
    asyncio.run(controller.acompletion(model="default", messages=_USER))
    _stream(controller, stream_options={"include_usage": True})
    assert [t["cost_usd"] for t in traces] == [pytest.approx(CACHE_COST["b"])] * 2


def test_stream_trace_without_reported_usage_costs_null(ups, tmp_path):
    controller, traces = _controller(ups, tmp_path)
    ups["b"].stream_usage = False
    _stream(controller)
    (trace,) = traces
    assert trace["cost_usd"] is None


def test_written_trace_holds_cost_in_its_routellm_block(tmp_path):
    import json

    from routellm.quality import FineTuneConfig, QualityManager

    manager = QualityManager(
        fine_tune_config=FineTuneConfig(enabled=True, trace_dir=str(tmp_path / "t"))
    )
    response = {"choices": [{"message": {"content": "x"}}], "usage": {}}
    manager.record_trace("p", "b", response, endpoint="b", cost_usd=0.5)
    manager.record_trace("p", "b", response, endpoint="b")
    blocks = [
        json.loads(p.read_text())["routellm"] for p in sorted((tmp_path / "t").glob("*.json"))
    ]
    assert sorted(b["cost_usd"] is None for b in blocks) == [False, True]
    assert {b["cost_usd"] for b in blocks} == {0.5, None}
