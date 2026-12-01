"""Per-request cost: pricing, the strong-side baseline, and the ledger.

Pure functions and an in-memory ledger; no upstream is called here. The
server and stream paths are covered in `test_request_cost_server.py`.
"""

import threading
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from routellm import cost
from routellm.endpoints import EndpointRegistry
from routellm.types import ModelPair


def _registry(extra=None, tiers=None):
    endpoints = {
        name: {"model": f"openai/model-{name}", **((extra or {}).get(name) or {})}
        for name in ("a", "b", "c")
    }
    return EndpointRegistry.from_config(
        {
            "endpoints": endpoints,
            "tiers": tiers or {"default": {"router": "random", "strong": "a", "weak": "b"}},
        }
    )


def _record(cost_in, cost_out):
    return SimpleNamespace(cost_input=cost_in, cost_output=cost_out)


def _host(extra=None, records=None, tiers=None, pair=None):
    return SimpleNamespace(
        endpoints=_registry(extra, tiers),
        _catalog_records=records or {},
        default_model_pair=pair,
    )


# --- pricing -----------------------------------------------------------------


def test_endpoint_price_prices_tokens_per_million():
    reg = _registry({"a": {"price": {"input": 1.0, "output": 2.0}}})
    assert cost.price_tokens("a", 1000, 500, reg, {}) == pytest.approx(2000 / 1e6)


def test_catalog_record_prices_an_endpoint_without_its_own_price():
    reg = _registry()
    assert cost.price_tokens("a", 10, 10, reg, {"a": _record(3.0, 5.0)}) == pytest.approx(80 / 1e6)


def test_endpoint_price_wins_over_the_catalog():
    reg = _registry({"a": {"price": {"input": 1.0, "output": 1.0}}})
    got = cost.price_tokens("a", 10, 10, reg, {"a": _record(100.0, 100.0)})
    assert got == pytest.approx(20 / 1e6)


def test_free_endpoint_costs_zero():
    reg = _registry({"a": {"free": True}})
    assert cost.price_tokens("a", 1000, 1000, reg, {"a": _record(9.0, 9.0)}) == 0.0


def test_unpriced_endpoint_costs_null():
    assert cost.price_tokens("a", 1000, 1000, _registry(), {}) is None


def test_record_stating_no_price_costs_null():
    assert cost.price_tokens("a", 10, 10, _registry(), {"a": _record(None, None)}) is None


def test_unknown_name_and_no_registry_cost_null():
    assert cost.price_tokens("zzz", 10, 10, _registry(), {}) is None
    assert cost.price_tokens("a", 10, 10, None, None) is None


def test_no_usage_at_all_costs_null_never_an_estimate():
    reg = _registry({"a": {"price": {"input": 1.0, "output": 1.0}}})
    assert cost.price_tokens("a", None, None, reg, {}) is None


def test_one_side_of_usage_missing_counts_as_zero_tokens():
    reg = _registry({"a": {"price": {"input": 1.0, "output": 2.0}}})
    assert cost.price_tokens("a", 10, None, reg, {}) == pytest.approx(10 / 1e6)


# --- baseline ----------------------------------------------------------------


def test_baseline_side_is_the_entry_tiers_strong_endpoint():
    reg = _registry()
    path = [{"tier": "default", "picked": "b"}]
    assert cost.baseline_side(path, reg, None) == "a"


def test_baseline_side_is_null_when_the_strong_side_is_a_tier():
    tiers = {
        "top": {"router": "random", "strong": "inner", "weak": "c"},
        "inner": {"router": "random", "strong": "a", "weak": "b"},
    }
    reg = _registry(tiers=tiers)
    path = [{"tier": "top", "picked": "inner"}, {"tier": "inner", "picked": "a"}]
    assert cost.baseline_side(path, reg, None) is None


def test_baseline_side_of_a_flat_default_pair_is_its_strong_side():
    path = [{"tier": None, "picked": "b"}]
    assert cost.baseline_side(path, _registry(), ModelPair(strong="a", weak="b")) == "a"


def test_baseline_side_of_a_bypassed_pair_is_the_strong_side_it_recorded():
    pair = {"strong": "b", "weak": "a"}
    for source in ("traffic_rule", "middleware"):
        path = [{"tier": None, "picked": "a", "pair_from": source, "pair": pair, "side": "weak"}]
        # The pair the request was routed against, not the controller's default one.
        assert cost.baseline_side(path, _registry(), ModelPair(strong="a", weak="b")) == "b"


def test_baseline_side_of_a_bypassed_pair_without_its_pair_is_null():
    path = [{"tier": None, "picked": "b", "pair_from": "traffic_rule"}]
    assert cost.baseline_side(path, _registry(), ModelPair(strong="a", weak="b")) is None


def test_baseline_side_without_a_decision_is_null():
    assert cost.baseline_side([], _registry(), None) is None
    assert cost.baseline_side(None, _registry(), None) is None
    assert cost.baseline_side([{"tier": None, "picked": "b"}], _registry(), None) is None


# --- request cost ------------------------------------------------------------

PRICED = {
    "a": {"price": {"input": 4.0, "output": 4.0}},
    "b": {"price": {"input": 1.0, "output": 1.0}},
}
TIER_PATH = [{"tier": "default", "picked": "b"}]


def test_request_cost_prices_the_served_endpoint_and_the_strong_baseline():
    got = cost.request_cost(_host(PRICED), "b", 3, 3, TIER_PATH)
    assert got["cost_usd"] == pytest.approx(6 / 1e6)
    assert got["baseline_cost_usd"] == pytest.approx(24 / 1e6)


def test_request_cost_baseline_is_null_when_the_strong_side_is_unpriced():
    host = _host({"b": {"price": {"input": 1.0, "output": 1.0}}})
    got = cost.request_cost(host, "b", 3, 3, TIER_PATH)
    assert got["cost_usd"] == pytest.approx(6 / 1e6)
    assert got["baseline_cost_usd"] is None


def test_request_cost_of_a_cache_hit_is_zero():
    got = cost.request_cost(_host(PRICED), "b", 3, 3, TIER_PATH, cached=True)
    assert got["cost_usd"] == 0.0
    assert got["baseline_cost_usd"] == pytest.approx(24 / 1e6)


def test_request_cost_without_usage_is_null_on_both_sides():
    got = cost.request_cost(_host(PRICED), "b", None, None, TIER_PATH)
    assert got == {"cost_usd": None, "baseline_cost_usd": None}


def test_request_cost_without_an_endpoint_is_null():
    got = cost.request_cost(_host(PRICED), None, 3, 3, TIER_PATH)
    assert got == {"cost_usd": None, "baseline_cost_usd": None}


# --- usage -------------------------------------------------------------------


def test_stream_usage_is_the_last_usage_a_chunk_carried():
    chunks = [
        SimpleNamespace(usage=None),
        SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2)),
        SimpleNamespace(),
    ]
    assert cost.stream_usage(chunks) == (1, 2)


def test_stream_usage_without_any_is_null():
    assert cost.stream_usage([SimpleNamespace(usage=None), SimpleNamespace()]) == (None, None)


def test_response_usage_reads_an_object_or_a_mapping():
    assert cost.usage_tokens(SimpleNamespace(prompt_tokens=4, completion_tokens=5)) == (4, 5)
    assert cost.usage_tokens({"prompt_tokens": 4, "completion_tokens": 5}) == (4, 5)
    assert cost.usage_tokens(None) == (None, None)


def test_response_usage_of_a_response_carrying_none_is_null():
    class NoUsage:  # a pydantic model raises AttributeError for an unset field
        @property
        def usage(self):
            raise AttributeError("usage")

    assert cost.response_usage(NoUsage()) == (None, None)
    assert cost.response_usage(SimpleNamespace(usage={"prompt_tokens": 1})) == (1, None)


# --- ledger ------------------------------------------------------------------


def test_ledger_totals_requests_tokens_and_cost_per_principal_and_endpoint():
    ledger = cost.Ledger()
    ledger.record("team-a", "b", 3, 4, 0.5)
    ledger.record("team-a", "b", 1, 1, 0.25)
    ledger.record("team-a", "a", 1, 1, None)
    ledger.record(None, "b", 2, None, 1.0)
    snap = ledger.snapshot()
    assert snap[("team-a", "b")] == cost.LedgerEntry(
        requests=2, tokens_in=4, tokens_out=5, cost_usd=0.75, unpriced=0
    )
    assert snap[("team-a", "a")] == cost.LedgerEntry(
        requests=1, tokens_in=1, tokens_out=1, cost_usd=0.0, unpriced=1
    )
    assert snap[(None, "b")].tokens_out == 0 and snap[(None, "b")].cost_usd == 1.0


def test_ledger_snapshot_is_a_read_only_copy():
    ledger = cost.Ledger()
    ledger.record("p", "e", 1, 1, 1.0)
    snap = ledger.snapshot()
    snap.clear()
    assert ledger.snapshot()[("p", "e")].requests == 1
    with pytest.raises(FrozenInstanceError):
        ledger.snapshot()[("p", "e")].requests = 9


def test_ledger_is_thread_safe():
    ledger = cost.Ledger()

    def work():
        for _ in range(2000):
            ledger.record("p", "e", 1, 2, 0.5)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    entry = ledger.snapshot()[("p", "e")]
    assert (entry.requests, entry.tokens_in, entry.tokens_out) == (16000, 16000, 32000)
    assert entry.cost_usd == pytest.approx(8000.0)


def test_charge_records_the_response_on_the_ledger():
    ledger = cost.Ledger()
    res = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=3),
        _hidden_params={"routellm_endpoint": "b", "routellm_path": TIER_PATH},
    )
    got = cost.charge_response(_host(PRICED), res, "team-a", ledger=ledger)
    assert got["cost_usd"] == pytest.approx(6 / 1e6)
    assert ledger.snapshot()[("team-a", "b")].requests == 1


def test_stream_charger_records_at_stream_end_and_passes_the_cost_on():
    ledger = cost.Ledger()
    res = SimpleNamespace(_hidden_params={"routellm_endpoint": "b", "routellm_path": TIER_PATH})
    seen = []

    def then(outcome, reason, tokens_in, tokens_out, **fields):
        seen.append((outcome, tokens_in, tokens_out, fields))

    done = cost.stream_charger(_host(PRICED), res, "team-a", then, ledger=ledger)
    done("served", None, 3, 3)
    ((outcome, tin, tout, fields),) = seen
    assert (outcome, tin, tout) == ("served", 3, 3)
    assert fields["cost_usd"] == pytest.approx(6 / 1e6)
    assert fields["baseline_cost_usd"] == pytest.approx(24 / 1e6)
    assert ledger.snapshot()[("team-a", "b")].tokens_in == 3


def test_stream_charger_without_a_trail_still_records():
    ledger = cost.Ledger()
    res = SimpleNamespace(_hidden_params={"routellm_endpoint": "b", "routellm_path": TIER_PATH})
    cost.stream_charger(_host(PRICED), res, None, None, ledger=ledger)("failed", "x", None, None)
    entry = ledger.snapshot()[(None, "b")]
    assert entry.requests == 1 and entry.unpriced == 1


def test_without_a_ledger_charges_record_on_the_module_default():
    principal = "library-default-caller"  # a key no other test records under
    res = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=3),
        _hidden_params={"routellm_endpoint": "b", "routellm_path": TIER_PATH},
    )
    cost.charge_response(_host(PRICED), res, principal)
    cost.stream_charger(_host(PRICED), res, principal, None)("served", None, 3, 3)
    entry = cost.LEDGER.snapshot()[(principal, "b")]
    assert entry.requests == 2 and entry.tokens_in == 6
