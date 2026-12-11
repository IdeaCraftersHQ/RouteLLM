"""Cached prompt tokens priced at their own rates.

Pure pricing over hand-written usage, the endpoint `price` keys, the
catalog fallback, the stream-end path, and what the installed litellm
puts on its usage object per provider family (by way of the loopback
fake in `test_prompt_cache`). The server and quota paths are in
`test_request_cost_server.py` and `test_quota_server.py`.
"""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from routellm import cost, pairing
from routellm.endpoints import Endpoint, EndpointRegistry
from routellm.metrics import observe_stream_end
from routellm.stream_guard import StreamGuard

# USD per 1M tokens.
CACHED = {"input": 2.0, "output": 4.0, "cache_read": 0.5, "cache_write": 2.5}


def _registry(**prices):
    endpoints = {
        name: {"model": f"openai/model-{name}", **({"price": p} if p else {})}
        for name, p in {"a": None, "b": None, **prices}.items()
    }
    return EndpointRegistry.from_config(
        {
            "endpoints": endpoints,
            "tiers": {"default": {"router": "random", "strong": "a", "weak": "b"}},
        }
    )


def _usage(prompt, completion, read=None, write=None, write_1h=None):
    details = {"cached_tokens": read, "cache_write_tokens": write}
    if write_1h is not None:
        details["cache_creation_token_details"] = {
            "ephemeral_5m_input_tokens": (write or 0) - write_1h,
            "ephemeral_1h_input_tokens": write_1h,
        }
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "prompt_tokens_details": details,
    }


def _obj(value):
    """A usage mapping as the attribute object a stream chunk carries."""
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _obj(v) for k, v in value.items()})
    return value


def _price(name, usage, reg, records=None):
    tokens_in, tokens_out = cost.usage_tokens(usage)
    return cost.price_tokens(
        name, tokens_in, tokens_out, reg, records or {}, cache=cost.cache_usage(usage)
    )


# --- the formula ---------------------------------------------------------------


def test_reads_and_writes_are_priced_at_their_own_rates():
    # 300 uncached x 2 + 600 reads x 0.5 + 100 writes x 2.5 + 10 out x 4
    got = _price("a", _usage(1000, 10, read=600, write=100), _registry(a=CACHED))
    assert got == pytest.approx(1190 / 1e6)


def test_without_cache_counts_the_whole_prompt_is_input():
    got = _price("a", _usage(1000, 10), _registry(a=CACHED))
    assert got == pytest.approx(2040 / 1e6)


def test_a_missing_cache_price_falls_back_to_the_input_price():
    usage = _usage(1000, 10, read=600, write=100)
    plain = _registry(a={"input": 2.0, "output": 4.0})
    assert _price("a", usage, plain) == pytest.approx(2040 / 1e6)
    reads_only = _registry(a={"input": 2.0, "output": 4.0, "cache_read": 0.5})
    # 300 x 2 + 600 x 0.5 + 100 writes at input x 2 + 40
    assert _price("a", usage, reads_only) == pytest.approx(1140 / 1e6)


def test_a_free_endpoint_prices_cached_tokens_at_zero():
    reg = EndpointRegistry.from_config({"endpoints": {"a": {"model": "openai/m", "free": True}}})
    assert _price("a", _usage(1000, 10, read=600, write=100), reg) == 0.0


def test_one_hour_writes_take_their_own_rate_then_the_write_rate_then_input():
    usage = _usage(1000, 10, read=600, write=100, write_1h=60)
    split = _registry(a={**CACHED, "cache_write_1h": 4.0})
    # 300 x 2 + 600 x 0.5 + 40 x 2.5 + 60 x 4 + 40
    assert _price("a", usage, split) == pytest.approx(1280 / 1e6)
    assert _price("a", usage, _registry(a=CACHED)) == pytest.approx(1190 / 1e6)
    plain = _registry(a={"input": 2.0, "output": 4.0})
    assert _price("a", usage, plain) == pytest.approx(2040 / 1e6)


def test_counts_beyond_the_prompt_are_taken_as_reported_beside_it():
    # 80 reads + 50 writes > 100 prompt tokens: the prompt is all uncached.
    got = _price("a", _usage(100, 0, read=80, write=50), _registry(a=CACHED))
    assert got == pytest.approx((100 * 2 + 80 * 0.5 + 50 * 2.5) / 1e6)
    # Never below what the reads alone cost, never a negative uncached count.
    assert got > 0


def test_one_hour_count_above_the_write_count_is_capped_at_it():
    usage = _usage(1000, 0, write=10, write_1h=10)
    usage["prompt_tokens_details"]["cache_creation_token_details"]["ephemeral_1h_input_tokens"] = 50
    assert cost.cache_usage(usage) == cost.CacheUsage(read=0, write=10, write_1h=10)


def test_cache_usage_reads_objects_mappings_and_absence():
    assert cost.cache_usage(None) == cost.CacheUsage()
    assert cost.cache_usage({"prompt_tokens": 3}) == cost.CacheUsage()
    obj = _obj(_usage(9, 0, read=4, write=3, write_1h=2))
    assert cost.cache_usage(obj) == cost.CacheUsage(read=4, write=3, write_1h=2)
    top_level = {"cache_read_input_tokens": 5, "cache_creation_input_tokens": 6}
    assert cost.cache_usage(top_level) == cost.CacheUsage(read=5, write=6, write_1h=0)


# --- where the rates come from -----------------------------------------------


def _record(**kw):
    return SimpleNamespace(**{"cost_input": 2.0, "cost_output": 4.0, **kw})


def test_catalog_cache_rates_price_an_endpoint_without_its_own_price():
    record = _record(cost_cache_read=0.5, cost_cache_write=2.5)
    got = _price("a", _usage(1000, 10, read=600, write=100), _registry(), {"a": record})
    assert got == pytest.approx(1190 / 1e6)


def test_catalog_without_cache_rates_falls_back_to_its_input_price():
    got = _price("a", _usage(1000, 10, read=600, write=100), _registry(), {"a": _record()})
    assert got == pytest.approx(2040 / 1e6)


def test_an_endpoint_price_replaces_the_catalog_cache_rates_too():
    record = _record(cost_cache_read=0.0, cost_cache_write=0.0)
    reg = _registry(a={"input": 1.0, "output": 1.0})
    got = _price("a", _usage(1000, 0, read=600, write=100), reg, {"a": record})
    assert got == pytest.approx(1000 / 1e6)


def test_the_baseline_uses_the_baseline_endpoints_cache_rates():
    reg = _registry(a=CACHED, b={"input": 1.0, "output": 1.0, "cache_read": 0.1})
    host = SimpleNamespace(endpoints=reg, _catalog_records={}, default_model_pair=None)
    usage = _usage(1000, 10, read=600, write=100)
    got = cost.request_cost(
        host, "b", 1000, 10, [{"tier": "default", "picked": "b"}], cache=cost.cache_usage(usage)
    )
    # served b: 300 + 60 + 100 + 10; baseline a: 1190
    assert got["cost_usd"] == pytest.approx(470 / 1e6)
    assert got["baseline_cost_usd"] == pytest.approx(1190 / 1e6)


def test_price_takes_cache_keys_with_the_same_validation():
    ok = Endpoint(name="a", model="openai/m", price={**CACHED, "cache_write_1h": 4.0})
    assert (ok.price.cache_read, ok.price.cache_write, ok.price.cache_write_1h) == (0.5, 2.5, 4.0)
    plain = Endpoint(name="a", model="openai/m", price={"input": 1.0, "output": 1.0})
    assert plain.price.cache_read is None
    for bad in ({"cache_read": -1.0}, {"cache_write": float("inf")}, {"cache_write_1h": "1"}):
        with pytest.raises(ValidationError):
            Endpoint(name="a", model="openai/m", price={"input": 1.0, "output": 1.0, **bad})


def test_the_catalog_record_carries_models_dev_cache_rates(monkeypatch):
    model = SimpleNamespace(
        provider="p",
        id="m",
        cost=SimpleNamespace(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75),
        tool_call=True,
        reasoning=False,
        limit=None,
        release_date=None,
        modalities=None,
    )

    class Registry:
        def __init__(self, *args, **kwargs):
            pass

        async def models(self):
            return [model]

    monkeypatch.setattr(pairing, "_import_aim", lambda: SimpleNamespace(Registry=Registry))
    (record,) = pairing._fetch_catalog()
    assert (record.cost_cache_read, record.cost_cache_write) == (0.3, 3.75)
    assert pairing.ModelRecord(provider="p", id="old").cost_cache_read is None


# --- whole responses, streams and the ledger ------------------------------------


def _host():
    return SimpleNamespace(endpoints=_registry(a=CACHED, b=CACHED), _catalog_records={})


def test_charge_response_prices_cache_counts_and_totals_them_on_the_ledger():
    ledger = cost.Ledger()
    usage = _usage(1000, 10, read=600, write=100)
    res = SimpleNamespace(usage=usage, _hidden_params={"routellm_endpoint": "b"})
    got = cost.charge_response(_host(), res, "p", ledger=ledger)
    cost.charge_response(_host(), res, "p", ledger=ledger)
    assert got["cost_usd"] == pytest.approx(1190 / 1e6)
    entry = ledger.snapshot()[("p", "b")]
    assert (entry.requests, entry.tokens_in) == (2, 2000)
    assert entry.cost_usd == pytest.approx(2 * 1190 / 1e6)


def test_the_stream_end_prices_the_final_chunks_cache_counts():
    received, ledger = [], cost.Ledger()

    def then(outcome, reason, tokens_in, tokens_out, **fields):
        received.append(fields)

    res = SimpleNamespace(_hidden_params={"routellm_endpoint": "b"})
    done = observe_stream_end(cost.stream_charger(_host(), res, "p", then, ledger=ledger))
    guard = StreamGuard(SimpleNamespace(), "rid", done)
    guard.saw(SimpleNamespace(usage=None))
    guard.saw(SimpleNamespace(usage=_obj(_usage(1000, 10, read=600, write=100, write_1h=60))))
    guard.ok()
    asyncio.run(guard.finish())
    (fields,) = received
    assert "usage" not in fields
    assert (fields["cache_read_tokens"], fields["cache_write_tokens"]) == (600, 100)
    assert fields["cost_usd"] == pytest.approx(1190 / 1e6)
    assert ledger.snapshot()[("p", "b")].cost_usd == pytest.approx(1190 / 1e6)


def test_served_cost_reads_the_cache_counts_of_a_usage_object():
    usage = _usage(1000, 10, read=600, write=100)
    assert cost.served_cost(_host(), "b", usage) == pytest.approx(1190 / 1e6)
    assert cost.served_cost(_host(), "b", usage, cached=True) == 0.0
    assert cost.served_cost(_host(), "b", None) is None


def test_stream_usage_object_is_the_last_one_a_chunk_carried():
    last = _usage(5, 1, read=2)
    chunks = [SimpleNamespace(usage=_usage(1, 1)), SimpleNamespace(usage=last), SimpleNamespace()]
    assert cost.last_usage(chunks) is last


# --- what the installed litellm reports, per provider family ---------------------


class TestLitellmCacheUsage:
    """Cached counts sit inside `prompt_tokens`; the write split is on the usage."""

    @staticmethod
    def _sent(model, native):
        from routellm.tests.test_prompt_cache import _sent

        return _sent(model, tools=False, native=native)[1].usage

    def test_anthropic_reports_the_one_hour_write_split_inside_prompt_tokens(self):
        from routellm.tests.test_prompt_cache import _ANTHROPIC_ANSWER

        split = {"ephemeral_5m_input_tokens": 40, "ephemeral_1h_input_tokens": 60}
        answer = {
            **_ANTHROPIC_ANSWER,
            "usage": {**_ANTHROPIC_ANSWER["usage"], "cache_creation": split},
        }
        usage = self._sent("anthropic/claude-sonnet-4-5", answer)
        assert usage.prompt_tokens == 310  # 10 uncached + 200 reads + 100 writes
        assert cost.cache_usage(usage) == cost.CacheUsage(read=200, write=100, write_1h=60)

    def test_bedrock_converse_reports_the_split_inside_prompt_tokens(self, aws):
        from routellm.tests.test_prompt_cache import _CONVERSE_ANSWER

        details = [{"ttl": "5m", "inputTokens": 40}, {"ttl": "1h", "inputTokens": 60}]
        answer = {
            **_CONVERSE_ANSWER,
            "usage": {**_CONVERSE_ANSWER["usage"], "cacheDetails": details},
        }
        usage = self._sent("bedrock/anthropic.claude-3-7-sonnet-20250219-v1:0", answer)
        assert usage.prompt_tokens == 310
        assert cost.cache_usage(usage) == cost.CacheUsage(read=200, write=100, write_1h=60)

    def test_gemini_reads_are_inside_prompt_tokens(self):
        from routellm.tests.test_prompt_cache import _GEMINI_ANSWER

        usage = self._sent("gemini/gemini-2.5-flash", _GEMINI_ANSWER)
        assert usage.prompt_tokens == 210  # promptTokenCount, which counts the 200 cached
        assert cost.cache_usage(usage) == cost.CacheUsage(read=200, write=0, write_1h=0)


@pytest.fixture
def aws(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-secret")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
