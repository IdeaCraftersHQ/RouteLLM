"""Assembling a finished stream for its trace and its comparison metrics.

The answer of a streamed request is rebuilt from its chunks once the
stream ends. The upstream echoes back a bare model name (`model-a`),
which LiteLLM cannot map to a provider: rebuilding must not send that
name to LiteLLM's provider lookup, whose miss prints a "Provider List"
banner. What the trace and the comparison metrics hold must not change:
`fixtures/stream_traces.json` was captured from the code before the fix.
In `chat_no_usage` the client does not ask for usage; the gateway asks
the upstream all the same, so its trace holds the reported usage.

Every upstream is a thread on 127.0.0.1. Nothing leaves the machine.
"""

import asyncio
import json
from pathlib import Path

import litellm
import pytest
from litellm.litellm_core_utils import get_llm_provider_logic

from routellm.tests.test_comparison import MESSAGES, _key, build, traces, ups  # noqa: F401

FIXTURE = Path(__file__).parent / "fixtures" / "stream_traces.json"
BARE = {"model-a", "model-b", "model-c"}
PRICED = {
    "a": {"price": {"input": 4.0, "output": 4.0}},
    "b": {"price": {"input": 1.0, "output": 1.0}},
    "c": {"price": {"input": 2.0, "output": 2.0}},
}
USAGE = {"stream_options": {"include_usage": True}}

# Per-run values: ids, clocks and timings.
_VOLATILE_TRACE = ("id", "timestamp", "session_id")
_VOLATILE_ROUTELLM = ("latency_ms",)
_VOLATILE_METRICS = ("ttft_ms", "latency_ms", "tokens_per_second")


@pytest.fixture
def lookups(monkeypatch):
    """Every model name LiteLLM's provider lookup is asked about."""
    seen = []
    real = get_llm_provider_logic.get_llm_provider

    def spy(*args, **kwargs):
        seen.append(kwargs.get("model", args[0] if args else None))
        return real(*args, **kwargs)

    monkeypatch.setattr(get_llm_provider_logic, "get_llm_provider", spy)
    monkeypatch.setattr(litellm, "get_llm_provider", spy)
    return seen


def _stream(controller, **kwargs):
    async def go():
        res = await controller.acompletion(
            model="default", messages=MESSAGES, stream=True, **kwargs
        )
        pieces = [chunk async for chunk in res]
        if controller.comparison is not None:
            await controller.comparison.drain()
        return pieces

    return asyncio.run(go())


def _compare(controller, names):
    async def go():
        return await controller.comparison.compare(
            names, {"messages": MESSAGES}, measure_ttft=True, operator=True
        )

    return asyncio.run(go())


def _stable(trace):
    trace = {k: v for k, v in trace.items() if k not in _VOLATILE_TRACE}
    if isinstance(trace.get("output"), dict):
        # The rebuilt answer is stamped with the clock, not the chunks' `created`.
        trace["output"] = {k: v for k, v in trace["output"].items() if k != "created"}
    routellm = {k: v for k, v in trace["routellm"].items() if k not in _VOLATILE_ROUTELLM}
    comparison = routellm.get("comparison")
    if comparison is not None:
        comparison = {k: v for k, v in comparison.items() if k != "id"}
        if "metrics" in comparison:
            comparison["metrics"] = _metrics(comparison["metrics"])
        routellm["comparison"] = comparison
    return {**trace, "routellm": routellm}


def _metrics(metrics):
    return {k: v for k, v in metrics.items() if k not in _VOLATILE_METRICS}


def _by_endpoint(rows):
    return {row["routellm"]["endpoint"]: _stable(row) for row in rows}


def run_case(name, ups, tmp_path):
    """Run one case and return what it recorded, per-run values removed."""
    if name in ("chat_usage", "chat_no_usage", "chat_tools"):
        if name == "chat_tools":
            ups["a"].mode = "tools"
        controller = build(ups, {"enabled": False}, tmp_path, capture=True, extra=PRICED)
        _stream(controller, **({} if name == "chat_no_usage" else USAGE))
        return _by_endpoint(traces(tmp_path))
    if name == "shadow":
        comparison = {"enabled": True, "measure_ttft": True}
        controller = build(ups, comparison, tmp_path, capture=True, extra=PRICED)
        _stream(controller, compare="b", **USAGE)
        return _by_endpoint(traces(tmp_path))
    if name == "compare":
        controller = build(ups, {"enabled": True}, tmp_path, capture=True, extra=PRICED)
        out = _compare(controller, ["b", "c"])
        results = [
            {
                **{k: v for k, v in row.items() if k != "metrics"},
                "metrics": _metrics(row["metrics"]),
            }
            for row in out["results"]
        ]
        return {"results": results, "traces": _by_endpoint(traces(tmp_path))}
    raise ValueError(name)


CASES = ("chat_usage", "chat_no_usage", "chat_tools", "shadow", "compare")


@pytest.mark.parametrize("case", CASES)
def test_rebuilt_stream_never_asks_the_provider_lookup_about_a_bare_name(
    case,
    ups,
    tmp_path,
    lookups,
    capfd,
):
    run_case(case, ups, tmp_path)

    assert BARE.isdisjoint(lookups), lookups
    out, err = capfd.readouterr()
    assert "Provider List" not in out + err


@pytest.mark.parametrize("case", CASES)
def test_recorded_values_match_the_ones_before_the_fix(case, ups, tmp_path):
    expected = json.loads(FIXTURE.read_text())[case]

    assert run_case(case, ups, tmp_path) == expected


def test_a_stream_that_reported_no_usage_is_counted_without_a_lookup(ups, tmp_path, lookups, capfd):
    ups["a"].stream_usage = False
    controller = build(ups, {"enabled": False}, tmp_path, capture=True, extra=PRICED)
    _stream(controller)

    (trace,) = traces(tmp_path)
    # LiteLLM's count of the text, unpriced: no report, no cost.
    assert trace["frontier"]["usage"]["prompt_tokens"] > 0
    assert trace["frontier"]["usage"]["completion_tokens"] > 0
    assert trace["routellm"]["cost_usd"] is None
    assert BARE.isdisjoint(lookups), lookups
    out, err = capfd.readouterr()
    assert "Provider List" not in out + err
