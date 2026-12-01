"""Cost, token counts and prompt-cache counts from real upstream usage.

The fake-based tests (test_request_cost_server.py, test_prompt_cache.py)
pin the arithmetic against a usage object written by hand. These run
the same paths on usage a real model server produced, replayed by xrr
(see xrr_upstream.py): the server runs in a subprocess, both endpoints
point at the proxy. Assertions compare what the gateway reports with
what the upstream sent, never the model's wording.
"""

import pytest

from routellm.tests.cassette_world import MODEL, SAMPLING, openai_ep, sse_data, stream_usage
from routellm.tests.test_audit_server import KEY_A, _run

pytestmark = pytest.mark.slow

# USD per 1M tokens. Threshold 1 sends the random router to the weak
# side, `b`; the baseline is the strong side, `a`.
PRICE = {"a": 4.0, "b": 1.0}
TIERS = {
    "tiers": {"default": {"router": "random", "threshold": 1.0, "strong": "a", "weak": "b"}},
    "cache": {"enabled": False},
}
ASK = [{"role": "user", "content": "Reply with the single word: ready."}]


def _priced(url):
    return {
        name: openai_ep(url, price={"input": price, "output": price})
        for name, price in PRICE.items()
    }


def _cost(usage, price):
    return (usage["prompt_tokens"] + usage["completion_tokens"]) * price / 1e6


def _positive_ints(usage):
    return all(
        isinstance(usage[k], int) and usage[k] > 0 for k in ("prompt_tokens", "completion_tokens")
    )


def test_cost_and_tokens_are_computed_from_the_real_usage(tmp_path, xrr_upstream):
    body = {"model": "default", "messages": ASK, "max_tokens": 8, **SAMPLING}
    out = _run(
        tmp_path,
        f"""
r = client.post("/v1/chat/completions", json={body!r}, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
emit({{"status": r.status_code, "body": r.json(), "events": events()}})
""",
        ep_extra=_priced(xrr_upstream.url),
        config_extra=TIERS,
    )
    xrr_upstream.check()
    (answer,) = xrr_upstream.served()
    usage = answer.json()["usage"]
    assert _positive_ints(usage)

    assert out["status"] == 200
    assert {k: out["body"]["usage"][k] for k in ("prompt_tokens", "completion_tokens")} == {
        k: usage[k] for k in ("prompt_tokens", "completion_tokens")
    }
    (event,) = out["events"]
    assert event["endpoint"] == "b" and event["outcome"] == "served"
    assert (event["tokens_in"], event["tokens_out"]) == (
        usage["prompt_tokens"],
        usage["completion_tokens"],
    )
    assert event["cost_usd"] == pytest.approx(_cost(usage, PRICE["b"]))
    assert event["baseline_cost_usd"] == pytest.approx(_cost(usage, PRICE["a"]))
    assert out["body"]["routellm"]["cost_usd"] == pytest.approx(_cost(usage, PRICE["b"]))


def test_streamed_cost_comes_from_the_real_usage_chunk_at_stream_end(tmp_path, xrr_upstream):
    body = {
        "model": "default",
        "messages": ASK,
        "max_tokens": 8,
        "stream": True,
        "stream_options": {"include_usage": True},
        **SAMPLING,
    }
    out = _run(
        tmp_path,
        f"""
h = H("{KEY_A}", **{{"X-Data-Class": "open"}})
with client.stream("POST", "/v1/chat/completions", json={body!r}, headers=h) as r:
    lines = list(r.iter_lines())
emit({{"status": r.status_code, "lines": lines, "events": events()}})
""",
        ep_extra=_priced(xrr_upstream.url),
        config_extra=TIERS,
    )
    xrr_upstream.check()
    (answer,) = xrr_upstream.served()
    upstream_chunks = answer.chunks()
    usage = stream_usage(upstream_chunks)
    # The real stream: content chunks first, usage alone in the last one.
    assert usage and _positive_ints(usage)
    assert upstream_chunks[-1]["usage"] == usage and upstream_chunks[-1]["choices"] == []

    assert out["status"] == 200
    relayed = stream_usage(sse_data(out["lines"]))
    assert relayed and (relayed["prompt_tokens"], relayed["completion_tokens"]) == (
        usage["prompt_tokens"],
        usage["completion_tokens"],
    )
    decision, outcome = out["events"]
    assert decision["phase"] == "decision" and decision["cost_usd"] is None
    assert outcome["phase"] == "outcome" and outcome["outcome"] == "served"
    assert (outcome["tokens_in"], outcome["tokens_out"]) == (
        usage["prompt_tokens"],
        usage["completion_tokens"],
    )
    assert outcome["cost_usd"] == pytest.approx(_cost(usage, PRICE["b"]))
    assert outcome["baseline_cost_usd"] == pytest.approx(_cost(usage, PRICE["a"]))


# -- prompt-cache token counts ---------------------------------------------------------


def _cache_event(tmp_path, url, endpoint):
    body = {"model": "default", "messages": ASK, "max_tokens": 8, **SAMPLING}
    out = _run(
        tmp_path,
        f"""
r = client.post("/v1/chat/completions", json={body!r}, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
emit({{"status": r.status_code, "events": events()}})
""",
        ep_extra={"a": endpoint, "b": endpoint},
        config_extra=TIERS,
    )
    assert out["status"] == 200
    (event,) = out["events"]
    assert event["outcome"] == "served"
    return event


def test_native_ollama_usage_carries_no_cache_fields_so_both_counts_are_null(
    tmp_path, xrr_upstream
):
    """The `ollama_chat/` route: litellm's usage has no cache field.

    The real native answer may count cached prompt tokens itself
    (`prompt_eval_cached_count` in the recording), but litellm's
    `ollama_chat` usage does not carry it, so nothing reaches routellm:
    not reported is null, never 0.
    """
    endpoint = {"model": f"ollama_chat/{MODEL}", "api_base": xrr_upstream.url}
    event = _cache_event(tmp_path, xrr_upstream.url, endpoint)
    xrr_upstream.check()
    (chat,) = [a for a in xrr_upstream.served() if a.path == "/api/chat"]
    native = chat.json()
    assert isinstance(native["prompt_eval_count"], int) and native["prompt_eval_count"] > 0
    assert event["tokens_in"] == native["prompt_eval_count"]
    assert event["tokens_out"] == native["eval_count"]
    assert event["cache_read_tokens"] is None and event["cache_write_tokens"] is None


def test_openai_compatible_usage_reports_cache_reads_and_no_writes(tmp_path, xrr_upstream):
    price = {"input": 2.0, "output": 4.0, "cache_read": 0.5, "cache_write": 2.5}
    event = _cache_event(tmp_path, xrr_upstream.url, openai_ep(xrr_upstream.url, price=price))
    xrr_upstream.check()
    (answer,) = xrr_upstream.served()
    usage = answer.json()["usage"]
    # Ollama's OpenAI-compatible API reports reads under
    # prompt_tokens_details.cached_tokens and has no field for writes.
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    assert isinstance(cached, int) and 0 < cached <= usage["prompt_tokens"]
    assert "cache_write_tokens" not in usage["prompt_tokens_details"]
    assert event["cache_read_tokens"] == cached
    assert event["cache_write_tokens"] is None
    # The reads are inside prompt_tokens and priced at the read rate.
    uncached = usage["prompt_tokens"] - cached
    expected = uncached * 2.0 + cached * 0.5 + usage["completion_tokens"] * 4.0
    assert event["cost_usd"] == pytest.approx(expected / 1e6)
