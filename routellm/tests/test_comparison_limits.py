"""Comparison sampling, limits and scoring: which shadows run, at what cost, and their score.

Sampling rates and named experiments, catalog and endpoint prices,
budgets, concurrency caps and timeouts, the judge, offline scoring and
the compare runner's refusals. Same world as `test_comparison`: every
upstream is a thread on 127.0.0.1 that records what reaches it.
"""

import asyncio
import json

import pytest

from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.pairing import ModelRecord
from routellm.server_config import build_comparison_config
from routellm.tests import fake_scorer
from routellm.tests.test_comparison import (  # noqa: F401  (fixtures: env key, fakes)
    LOCAL_AB,
    MESSAGES,
    SCORER,
    _key,
    ask,
    build,
    shadows,
    traces,
    ups,
)

# -------------------------------------------------------------- sampling


def test_sampling_rate_one_shadows_every_request_of_that_tier(ups, tmp_path):
    cfg = {"enabled": True, "sampling": {"default": {"rate": 1.0, "models": ["b"]}}}
    controller = build(ups, cfg, tmp_path)
    ask(controller)
    ask(controller)
    assert len(ups["b"].hits) == 2


def test_sampling_rate_zero_never_shadows(ups, tmp_path):
    cfg = {"enabled": True, "sampling": {"default": {"rate": 0.0, "models": ["b"]}}}
    controller = build(ups, cfg, tmp_path)
    ask(controller)
    assert len(ups["b"].hits) == 0


def test_sampling_is_per_tier(ups, tmp_path):
    tiers = {
        "default": {"router": "pin_strong", "threshold": 0.0, "strong": "a", "weak": "b"},
        "other": {"router": "pin_strong", "threshold": 0.0, "strong": "a", "weak": "b"},
    }
    cfg = {"enabled": True, "sampling": {"other": {"rate": 1.0, "models": ["c"]}}}
    controller = build(ups, cfg, tmp_path, tiers=tiers)
    ask(controller, model="default")
    assert len(ups["c"].hits) == 0
    ask(controller, model="other")
    assert len(ups["c"].hits) == 1


def test_named_experiment_samples_and_tags_its_traces(ups, tmp_path):
    cfg = {"enabled": True, "experiments": {"bench": {"models": ["b", "c"], "rate": 1.0}}}
    controller = build(ups, cfg, tmp_path)
    ask(controller)
    assert len(ups["b"].hits) == 1 and len(ups["c"].hits) == 1
    assert {r["routellm"]["comparison"]["experiment"] for r in shadows(tmp_path)} == {"bench"}


def test_experiment_by_header_ignores_its_rate(ups, tmp_path):
    cfg = {"enabled": True, "experiments": {"bench": {"models": ["c"], "rate": 0.0}}}
    controller = build(ups, cfg, tmp_path)
    ask(controller, compare="bench")
    assert len(ups["c"].hits) == 1


def test_experiment_tier_filter(ups, tmp_path):
    cfg = {
        "enabled": True,
        "experiments": {"bench": {"models": ["c"], "rate": 1.0, "tiers": ["nowhere"]}},
    }
    with pytest.raises(ValueError, match="nowhere"):
        build(ups, cfg, tmp_path)


def test_experiment_without_tiers_skips_a_local_only_tier_for_cloud_models(ups, tmp_path):
    cfg = {"enabled": True, "experiments": {"bench": {"models": ["c"], "rate": 1.0}}}
    controller = build(ups, cfg, tmp_path, tags=LOCAL_AB)
    ask(controller)
    assert len(ups["c"].hits) == 0


# ---------------------------------------------------------------- limits


def _priced(controller, cost):
    controller._catalog_records = {
        name: ModelRecord(provider="p", id=name, cost_input=cost, cost_output=cost)
        for name in "abc"
    }


def test_cost_comes_from_catalog_prices(ups, tmp_path):
    controller = build(ups, {"enabled": True}, tmp_path)
    _priced(controller, 1_000_000.0)
    ask(controller, compare="b")
    (row,) = shadows(tmp_path)
    assert row["routellm"]["comparison"]["metrics"]["cost_usd"] == pytest.approx(6.0)


def test_unpriced_endpoint_has_null_cost(ups, tmp_path):
    controller = build(ups, {"enabled": True}, tmp_path)
    controller._catalog_records = {}
    ask(controller, compare="b")
    assert shadows(tmp_path)[0]["routellm"]["comparison"]["metrics"]["cost_usd"] is None


def test_endpoint_price_override_prices_an_uncatalogued_call(ups, tmp_path):
    extra = {"b": {"price": {"input": 1_000_000, "output": 1_000_000}}}
    controller = build(ups, {"enabled": True}, tmp_path, extra=extra)
    controller._catalog_records = {}
    ask(controller, compare="b")
    (row,) = shadows(tmp_path)
    assert row["routellm"]["comparison"]["metrics"]["cost_usd"] == pytest.approx(6.0)


def test_endpoint_price_override_beats_catalog_price(ups, tmp_path):
    controller = build(ups, {"enabled": True}, tmp_path, extra={"b": {"free": True}})
    _priced(controller, 1_000_000.0)
    ask(controller, compare="b")
    (row,) = shadows(tmp_path)
    assert row["routellm"]["comparison"]["metrics"]["cost_usd"] == 0.0


def test_endpoint_price_override_counts_against_budget(ups, tmp_path):
    extra = {"b": {"price": {"input": 100_000, "output": 100_000}}}  # 0.6 USD per call
    controller = build(ups, {"enabled": True, "budget_usd": 1.0}, tmp_path, extra=extra)
    controller._catalog_records = {}
    for _ in range(4):
        ask(controller, compare="b")
    assert len(ups["b"].hits) == 2


def test_global_budget_stops_shadows_once_spent(ups, tmp_path):
    controller = build(ups, {"enabled": True, "budget_usd": 1.0}, tmp_path)
    _priced(controller, 100_000.0)  # 0.6 USD per call
    for _ in range(4):
        ask(controller, compare="b")
    assert len(ups["b"].hits) == 2
    assert len(shadows(tmp_path)) == 2


def test_experiment_budget_is_its_own(ups, tmp_path):
    cfg = {
        "enabled": True,
        "experiments": {"bench": {"models": ["b"], "rate": 1.0, "budget_usd": 1.0}},
    }
    controller = build(ups, cfg, tmp_path)
    _priced(controller, 100_000.0)
    for _ in range(4):
        ask(controller)
    assert len(ups["b"].hits) == 2
    ask(controller, compare="c")
    assert len(ups["c"].hits) == 1


def test_concurrency_cap_drops_a_shadow_that_does_not_fit(ups, tmp_path):
    ups["b"].delay = 0.5
    controller = build(ups, {"enabled": True, "max_concurrency": 1}, tmp_path)

    async def go():
        await asyncio.gather(
            controller.acompletion(model="default", messages=MESSAGES, compare="b"),
            controller.acompletion(model="default", messages=MESSAGES, compare="b"),
        )
        await controller.comparison.drain()

    asyncio.run(go())
    assert len(ups["b"].hits) == 1


def test_experiment_concurrency_cap(ups, tmp_path):
    ups["b"].delay = 0.5
    cfg = {
        "enabled": True,
        "max_concurrency": 10,
        "experiments": {"bench": {"models": ["b"], "rate": 1.0, "max_concurrency": 1}},
    }
    controller = build(ups, cfg, tmp_path)

    async def go():
        await asyncio.gather(
            controller.acompletion(model="default", messages=MESSAGES),
            controller.acompletion(model="default", messages=MESSAGES),
        )
        await controller.comparison.drain()

    asyncio.run(go())
    assert len(ups["b"].hits) == 1


def test_slot_is_released_after_the_shadow_finishes(ups, tmp_path):
    controller = build(ups, {"enabled": True, "max_concurrency": 1}, tmp_path)
    ask(controller, compare="b")
    ask(controller, compare="b")
    assert len(ups["b"].hits) == 2


def test_slow_shadow_times_out_and_records_the_error(ups, tmp_path):
    ups["b"].delay = 1.0
    controller = build(ups, {"enabled": True, "timeout_ms": 100}, tmp_path)
    ask(controller, compare="b")
    assert shadows(tmp_path)[0]["routellm"]["comparison"]["error"] == "timeout"


def test_shadow_that_cannot_serve_the_request_is_recorded_not_called(ups, tmp_path):
    controller = build(ups, {"enabled": True}, tmp_path)
    controller._catalog_records = {}
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    controller.endpoints.get("b").capabilities = None
    controller.endpoints.get("b").strict = True
    ask(controller, compare="b", tools=tools)
    assert len(ups["b"].hits) == 0
    assert shadows(tmp_path)[0]["routellm"]["comparison"]["error"].startswith("unsupported")


# ------------------------------------------------------------------ judge


def test_judge_scores_shadow_output(ups, tmp_path):
    fake_scorer.CALLS.clear()
    controller = build(ups, {"enabled": True, "judge": {"scorer": SCORER}}, tmp_path)
    ask(controller, compare="b")
    (row,) = shadows(tmp_path)
    assert row["routellm"]["comparison"]["score"] == pytest.approx(len("hello from b") / 100)
    assert row["reward"]["score"] == pytest.approx(len("hello from b") / 100)
    assert fake_scorer.CALLS[0][1]["prompt"] == "hello there"


def test_no_judge_means_no_score(ups, tmp_path):
    controller = build(ups, {"enabled": True}, tmp_path)
    ask(controller, compare="b")
    assert shadows(tmp_path)[0]["routellm"]["comparison"]["score"] is None


def test_remote_judge_never_sees_local_only_data(ups, tmp_path, monkeypatch):
    # The header may reach a local-only tier even though sampling cannot
    # be configured to; the judge is then skipped, not called.
    built = []

    def fake_build(spec, allow_llm=False, trace_count=0):
        built.append(spec)
        return fake_scorer.make()

    monkeypatch.setattr("routellm.quality_scores.build_scorer", fake_build)
    tags = {"a": ["local"], "b": ["local"], "c": ["local"]}
    controller = build(
        ups,
        {"enabled": True, "judge": {"scorer": "judge:gpt-4o"}},
        tmp_path,
        tags=tags,
    )
    ask(controller, compare="c")
    assert shadows(tmp_path)[0]["routellm"]["comparison"]["score"] is None
    assert built == []


def test_remote_judge_does_see_data_from_a_mixed_tier(ups, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "routellm.quality_scores.build_scorer", lambda spec, **_: fake_scorer.make()
    )
    controller = build(
        ups, {"enabled": True, "judge": {"scorer": "judge:gpt-4o"}}, tmp_path, tags={"a": ["cloud"]}
    )
    ask(controller, compare="c")
    assert shadows(tmp_path)[0]["routellm"]["comparison"]["score"] is not None


# ---------------------------------------------------------- scoring pipeline


def test_offline_scoring_skips_failed_comparison_traces(ups, tmp_path):
    from routellm.quality_scores import score_traces

    ups["b"].mode = "500"
    controller = build(ups, {"enabled": True}, tmp_path, capture=True)
    ask(controller, compare="b,c")
    assert len(traces(tmp_path)) == 3

    out = tmp_path / "scores.jsonl"
    written = score_traces(str(tmp_path / "traces"), SCORER, str(out))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert written == 2
    assert sorted(r["endpoint"] for r in rows) == ["a", "c"]


def test_untiered_compare_opt_out_still_refuses_a_pay_endpoint(ups, tmp_path):
    endpoints = {
        "a": {"model": "openai/x", "api_base": ups["a"].base},
        "p": {"model": "openai/y", "api_base": ups["b"].base, "pay": True},
        "q": {"model": "openai/z", "api_base": ups["c"].base},
    }
    config = {
        "endpoints": endpoints,
        "tiers": {
            "default": {"router": "pin_strong", "threshold": 0.0, "strong": "a", "weak": "q"}
        },
    }
    controller = Controller(
        routers=["random"],
        endpoints=EndpointRegistry.from_config(config),
        comparison_config=build_comparison_config(
            {"comparison": {"enabled": True, "allow_untiered_compare": True}}
        ),
    )
    with pytest.raises(ValueError, match="pay"):
        asyncio.run(controller.comparison.compare(["a", "p"], {"messages": MESSAGES}))


def test_allow_list_must_name_configured_endpoints(ups, tmp_path):
    with pytest.raises(ValueError, match="ghost"):
        build(ups, {"enabled": True, "compare_allowed_models": ["ghost"]}, tmp_path)


def test_comparison_traces_hold_digests_not_text_by_default(ups, tmp_path):
    controller = build(ups, {"enabled": True}, tmp_path)
    ask(controller, compare="b,c")
    rows = traces(tmp_path)
    assert len(rows) == 3
    for row in rows:
        assert "prompt" not in row["input"] and row["input"]["prompt_sha256"]
        assert "output" not in row["frontier"] and row["frontier"]["output_sha256"]
        assert "output" not in row


def test_offline_scoring_refuses_digest_only_comparison_traces(ups, tmp_path):
    from routellm.quality_scores import TraceContentError, score_traces

    controller = build(ups, {"enabled": True}, tmp_path)
    ask(controller, compare="b,c")
    with pytest.raises(TraceContentError):
        score_traces(str(tmp_path / "traces"), SCORER, str(tmp_path / "scores.jsonl"))
