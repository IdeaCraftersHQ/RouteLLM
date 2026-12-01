"""Usage on streams, in process: what the consumer reads, what is recorded.

The gateway asks the upstream for usage on every streamed call. A
consumer that did not ask never reads the usage-only chunk, nor a
`usage` field on any chunk; the end-of-stream bookkeeping (cost,
`StreamGuard`, the trace) reads it all the same. Each consumer of a
stream's end is driven here through `Controller.acompletion` against
local fake upstreams that report 3 prompt and 3 completion tokens.
Nothing leaves the machine.
"""

import asyncio
import json
import os
from pathlib import Path

import pytest

from routellm.auth import Principal
from routellm.caching import CacheConfig
from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.policy import parse_policy
from routellm.quality import CanaryConfig, FineTuneConfig, QualityManager
from routellm.session_affinity import SessionAffinityConfig
from routellm.stream_guard import StreamGuard
from routellm.streaming import RoutedStream
from routellm.tests.fake_upstream import FakeUpstream

USER = [{"role": "user", "content": "hello there, how are you today?"}]
ASKED = {"include_usage": True}
PRICE = {"a": 4.0, "b": 1.0, "c": 2.0}  # USD per 1M tokens, in and out
COST = {name: 6 * p / 1e6 for name, p in PRICE.items()}


@pytest.fixture
def ups():
    made = {name: FakeUpstream(name) for name in "abc"}
    yield made
    for fake in made.values():
        fake.server.shutdown()
        fake.server.server_close()


def _controller(ups, tmp_path, ep=None, **kwargs):
    os.environ["FAKE_UPSTREAM_KEY"] = "sk-fake"
    endpoints = {
        name: {
            "model": f"openai/model-{name}",
            "api_base": ups[name].base,
            "api_key_env": "FAKE_UPSTREAM_KEY",
            "extra": {"max_retries": 0},
            "price": {"input": PRICE[name], "output": PRICE[name]},
            **((ep or {}).get(name) or {}),
        }
        for name in ups
    }
    # Threshold 0: the suite's "random" router picks the weak side, `b`.
    tiers = {"default": {"router": "random", "threshold": 0.0, "strong": "a", "weak": "b"}}
    kwargs.setdefault(
        "quality_manager",
        QualityManager(
            fine_tune_config=FineTuneConfig(
                enabled=True, trace_dir=str(tmp_path / "traces"), capture_content=True
            )
        ),
    )
    controller = Controller(
        routers=["random"],
        endpoints=EndpointRegistry.from_config({"endpoints": endpoints, "tiers": tiers}),
        cache_config=CacheConfig(enabled=False),
        **kwargs,
    )
    controller.resilience.config.max_retries = 0
    return controller


def _stream(controller, **kwargs):
    """`(chunks the consumer read, the stream)`; waits for the trace write."""

    async def go():
        stream = await controller.acompletion(model="default", messages=USER, stream=True, **kwargs)
        chunks = [chunk async for chunk in stream]
        await asyncio.gather(*controller._trace_writes)
        return chunks, stream

    return asyncio.run(go())


def _traces(tmp_path):
    folder = Path(tmp_path / "traces")
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def _usage_seen(chunks):
    return [c for c in chunks if "usage" in c.model_dump()]


def _asked(fake):
    return [body.get("stream_options") for _, _, body in fake.hits]


# --- what the consumer reads, what the trace records -------------------------


def test_a_consumer_that_did_not_ask_reads_no_usage_and_the_trace_is_priced(ups, tmp_path):
    chunks, stream = _stream(_controller(ups, tmp_path))

    assert _asked(ups["b"]) == [ASKED]
    assert _usage_seen(chunks) == []
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "hello from b"
    assert chunks[-1].choices[0].finish_reason == "stop"
    (trace,) = _traces(tmp_path)
    assert trace["routellm"]["cost_usd"] == pytest.approx(COST["b"])
    assert trace["frontier"]["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 3,
        "total_tokens": 6,
    }
    assert trace["frontier"]["output_len"] == len("hello from b")
    # Withheld from the consumer, kept for the stream's end.
    assert stream._hidden_params["routellm_usage"].prompt_tokens == 3


def test_a_consumer_that_asked_reads_the_usage_chunk(ups, tmp_path):
    chunks, stream = _stream(_controller(ups, tmp_path), stream_options=ASKED)

    assert _asked(ups["b"]) == [ASKED]
    (last,) = _usage_seen(chunks)
    assert last is chunks[-1] and last.usage.prompt_tokens == 3
    assert stream._hidden_params["routellm_usage"].prompt_tokens == 3
    (trace,) = _traces(tmp_path)
    assert trace["routellm"]["cost_usd"] == pytest.approx(COST["b"])


def test_a_stream_without_reported_usage_has_a_counted_trace_and_no_cost(ups, tmp_path):
    ups["b"].stream_usage = False
    chunks, stream = _stream(_controller(ups, tmp_path))

    assert _usage_seen(chunks) == []
    (trace,) = _traces(tmp_path)
    assert trace["routellm"]["cost_usd"] is None
    assert stream._hidden_params["routellm_usage"] is None
    # LiteLLM's own count of the text, never a 0/0 standing in for a report.
    usage = trace["frontier"]["usage"]
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0


def test_a_count_litellm_makes_up_reaches_a_consumer_that_asked_but_is_never_priced(ups, tmp_path):
    ups["b"].stream_usage = False
    chunks, stream = _stream(_controller(ups, tmp_path), stream_options=ASKED)

    # Asked, LiteLLM yields a usage chunk of its own count; the consumer
    # reads it as before, and nothing prices it as a report.
    (last,) = _usage_seen(chunks)
    assert last.usage.completion_tokens > 0
    assert stream._hidden_params["routellm_usage"] is None
    (trace,) = _traces(tmp_path)
    assert trace["routellm"]["cost_usd"] is None


# --- each consumer of a stream's end --------------------------------------------


def test_the_first_token_cutoff_does_not_take_the_usage_chunk_for_content(ups, tmp_path):
    controller = _controller(ups, tmp_path, ep={"b": {"ttft_timeout_ms": 30_000}})
    chunks, _ = _stream(controller)

    assert _usage_seen(chunks) == []
    assert chunks[0].choices[0].delta.content == "hello from b"
    (trace,) = _traces(tmp_path)
    assert trace["routellm"]["cost_usd"] == pytest.approx(COST["b"])


def test_a_sibling_that_takes_over_is_priced_and_its_usage_withheld(ups, tmp_path):
    ups["b"].mode = "500"
    chunks, stream = _stream(_controller(ups, tmp_path))

    assert stream._hidden_params["routellm_endpoint"] == "a"
    assert _usage_seen(chunks) == []
    (trace,) = _traces(tmp_path)
    assert trace["routellm"]["endpoint"] == "a"
    assert trace["routellm"]["cost_usd"] == pytest.approx(COST["a"])


def test_a_request_fallback_that_serves_is_priced_and_its_usage_withheld(ups, tmp_path):
    policy = parse_policy(
        {
            "classes": {"open": {"treatment": "raw", "reach": ["local"], "tiers": ["default"]}},
            "principals": {"p": {"classes": ["open"], "fallbacks": True}},
        },
        "p.yaml",
    )
    local = {"tags": ["local"]}
    controller = _controller(ups, tmp_path, ep=dict.fromkeys(ups, local), policy=policy)
    ups["a"].mode = ups["b"].mode = "500"
    chunks, stream = _stream(
        controller, fallbacks=["c"], declared_class="open", principal=Principal("p")
    )

    assert stream._hidden_params["routellm_endpoint"] == "c"
    assert _asked(ups["c"]) == [ASKED]
    assert _usage_seen(chunks) == []
    (trace,) = _traces(tmp_path)
    assert trace["routellm"]["cost_usd"] == pytest.approx(COST["c"])


def test_a_canary_stream_is_priced_and_its_usage_withheld(ups, tmp_path):
    quality = QualityManager(
        canary_config=CanaryConfig(enabled=True, canary_model="c", weight=1.0),
        fine_tune_config=FineTuneConfig(enabled=True, trace_dir=str(tmp_path / "traces")),
    )
    chunks, stream = _stream(_controller(ups, tmp_path, quality_manager=quality))

    assert stream._hidden_params["routellm_endpoint"] == "c"
    assert _usage_seen(chunks) == []
    (trace,) = _traces(tmp_path)
    assert trace["routellm"]["is_canary"] is True
    assert trace["routellm"]["cost_usd"] == pytest.approx(COST["c"])


def test_a_bound_session_streams_twice_with_usage_withheld_and_priced(ups, tmp_path):
    affinity = SessionAffinityConfig(enabled=True, ttl_s=60, max_sessions=10)
    controller = _controller(ups, tmp_path, session_affinity=affinity)
    first, _ = _stream(controller, session="conv-1")
    second, stream = _stream(controller, session="conv-1")

    assert stream._hidden_params["routellm_endpoint"] == "b"
    assert _usage_seen(first) == _usage_seen(second) == []
    assert [t["routellm"]["cost_usd"] for t in _traces(tmp_path)] == [pytest.approx(COST["b"])] * 2


def test_stream_guard_reports_the_usage_withheld_from_the_consumer(ups, tmp_path):
    seen = []

    async def go():
        controller = _controller(ups, tmp_path)
        stream = await controller.acompletion(model="default", messages=USER, stream=True)
        guard = StreamGuard(stream, "rid", lambda *a, **kw: seen.append((a, kw)))
        async for chunk in stream:
            guard.saw(chunk)
        guard.ok()
        await guard.finish()

    asyncio.run(go())
    ((args, kwargs),) = seen
    assert args == ("served", None, 3, 3)
    assert kwargs["usage"].total_tokens == 6


# --- RoutedStream on its own ----------------------------------------------------


class _Source:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.chunks:
            raise StopAsyncIteration
        return self.chunks.pop(0)


TEXT = {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]}
USAGE = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
LAST = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": USAGE}
USAGE_ONLY = {"choices": [], "usage": USAGE}


def _drain(chunks, hide_usage):
    ended = []

    async def go():
        stream = await RoutedStream.open(
            _Source(chunks), on_end=lambda c, e: ended.append(list(c)), hide_usage=hide_usage
        )
        return [c async for c in stream], stream

    out, stream = asyncio.run(go())
    return out, ended[0], stream


def test_hidden_usage_drops_the_usage_only_chunk_and_strips_the_field_elsewhere():
    out, ended, stream = _drain([TEXT, LAST, USAGE_ONLY], hide_usage=True)

    assert out == [TEXT, {"choices": LAST["choices"]}]
    # The end hooks read every chunk as the upstream sent it.
    assert ended == [TEXT, LAST, USAGE_ONLY]
    assert stream._hidden_params["routellm_usage"] == USAGE


def test_without_hiding_every_chunk_passes_untouched():
    out, ended, stream = _drain([TEXT, LAST, USAGE_ONLY], hide_usage=False)

    assert out == ended == [TEXT, LAST, USAGE_ONLY]
    assert stream._hidden_params["routellm_usage"] == USAGE


# --- the synchronous path ---------------------------------------------------------


def test_a_sync_stream_is_passed_through_as_asked(ups, tmp_path):
    controller = _controller(ups, tmp_path)
    stream = controller.completion(model="default", messages=USER, stream=True)
    chunks = list(stream)

    # Nothing records a sync stream's end, so nothing is added to it.
    assert _asked(ups["b"]) == [None]
    assert _usage_seen(chunks) == []
