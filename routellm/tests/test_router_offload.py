"""Router scoring runs off the event loop on the async path.

`Controller.acompletion` drives the routing walk with `scoring.run_async`,
which runs each router's own call in a worker thread; `completion` drives
the same walk inline. These tests pin what that must and must not change:
scores of an opted-in router overlap, a default router never overlaps
itself, the loop keeps running while a score is in flight, an exception
and a cancellation come out as before, and both drivers produce the same
decision path for the same input.

Routers are stubs injected into the dict the controller imports (the root
conftest stubs the ML router module). Scores block on threading events,
never on timed sleeps that a test then measures: a wait only has a
timeout so that a broken implementation fails instead of hanging.
"""

import asyncio
import hashlib
import threading
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock

import pytest

import routellm.controller
from routellm import requirements as requirements_module
from routellm.caching import CacheConfig
from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.routers.base import Router
from routellm.scoring import run_async, run_sync
from routellm.tests import optional
from routellm.tests.test_tiers import CONFIG, _inheritance_registry

GUARD_S = 10  # a wait that times out means the behaviour under test is broken
TEXT = [{"role": "user", "content": "hard"}]


class Probe:
    """Records how many scores are in flight at once and on which threads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.threads: set[int] = set()
        self.calls = 0

    def enter(self):
        with self.lock:
            self.active += 1
            self.calls += 1
            self.peak = max(self.peak, self.active)
            self.threads.add(threading.get_ident())

    def leave(self):
        with self.lock:
            self.active -= 1


def _stub(score, concurrent=False):
    """A router class whose score is `score(prompt)`, wrapped in a `Probe`.

    Registered as `hi`, the router the tier fixtures of `test_tiers` name.
    """

    class Stub(Router):
        CONCURRENT_SCORING = concurrent
        probe: ClassVar[Probe] = Probe()

        def calculate_strong_win_rate(self, prompt):
            type(self).probe.enter()
            try:
                return score(prompt)
            finally:
                type(self).probe.leave()

    return Stub


def _register(monkeypatch, name, cls):
    monkeypatch.setitem(routellm.controller.ROUTER_CLS, name, lambda **kw: cls())


@pytest.fixture
def upstream(monkeypatch):
    res = MagicMock()
    res._hidden_params = {}
    res.model_dump.return_value = {"choices": []}
    monkeypatch.setattr(routellm.controller, "acompletion", AsyncMock(return_value=res))
    monkeypatch.setattr(routellm.controller, "completion", MagicMock(return_value=res))
    return res


def _controller(router="hi", registry=None, **kwargs):
    kwargs.setdefault("strong_model", None)
    kwargs.setdefault("weak_model", None)
    return Controller(
        config={},
        routers=[router],
        endpoints=registry or EndpointRegistry.from_config(CONFIG),
        cache_config=CacheConfig(enabled=False),
        default_router=router,
        default_threshold=0.5,
        **kwargs,
    )


def _ask(controller, content="hard"):
    return controller.acompletion(model="premium", messages=[{"role": "user", "content": content}])


# --- where the score runs -------------------------------------------------------


def test_async_path_scores_in_a_worker_thread_and_sync_path_inline(monkeypatch, upstream):
    cls = _stub(lambda prompt: 0.9)
    _register(monkeypatch, "hi", cls)
    controller = _controller()

    controller.completion(model="premium", messages=TEXT)
    assert cls.probe.threads == {threading.get_ident()}

    cls.probe.threads.clear()

    async def ask():
        await _ask(controller)
        return threading.get_ident()

    loop_thread = asyncio.run(ask())
    assert len(cls.probe.threads) == 1
    assert loop_thread not in cls.probe.threads


def test_scores_of_a_concurrent_router_overlap(monkeypatch, upstream):
    n = 4
    # Every score waits until all n are in flight: only overlapping
    # scores get past the barrier.
    barrier = threading.Barrier(n, timeout=GUARD_S)

    def score(prompt):
        barrier.wait()
        return 0.9

    cls = _stub(score, concurrent=True)
    _register(monkeypatch, "hi", cls)
    controller = _controller()

    async def burst():
        return await asyncio.gather(*(_ask(controller, f"p{i}") for i in range(n)))

    results = asyncio.run(burst())
    assert len(results) == n
    assert cls.probe.peak == n


def test_a_default_router_never_scores_two_prompts_at_once(monkeypatch, upstream):
    n = 6
    gate = threading.Event()

    def score(prompt):
        # The first score holds until every request has reached the
        # router, so the others are all waiting to score at once.
        gate.wait(GUARD_S)
        return 0.9

    cls = _stub(score)
    _register(monkeypatch, "hi", cls)
    controller = _controller()

    async def burst():
        tasks = [asyncio.create_task(_ask(controller, f"p{i}")) for i in range(n)]
        for _ in range(50):
            await asyncio.sleep(0)
        gate.set()
        return await asyncio.gather(*tasks)

    results = asyncio.run(burst())
    assert len(results) == n
    assert cls.probe.calls == n
    assert cls.probe.peak == 1
    assert len(cls.probe.threads) == 1


def test_the_event_loop_runs_while_a_score_is_in_flight(monkeypatch, upstream):
    started = threading.Event()
    release = threading.Event()
    released_while_scoring = []

    def score(prompt):
        started.set()
        # Released only by a coroutine on the loop: if the score held
        # the loop, nothing could set it and this wait would time out.
        released_while_scoring.append(release.wait(GUARD_S))
        return 0.9

    _register(monkeypatch, "hi", _stub(score))
    controller = _controller()

    async def scenario():
        request = asyncio.create_task(_ask(controller))

        async def other_work():
            while not started.is_set():
                await asyncio.sleep(0.001)
            release.set()

        await asyncio.gather(request, other_work())

    asyncio.run(scenario())
    assert released_while_scoring == [True]


@pytest.mark.parametrize("concurrent", [False, True])
def test_a_router_exception_surfaces_as_on_the_sync_path(monkeypatch, upstream, concurrent):
    class Boom(ValueError):
        pass

    def score(prompt):
        raise Boom("router failed: " + prompt)

    _register(monkeypatch, "hi", _stub(score, concurrent))
    controller = _controller()

    with pytest.raises(Boom) as sync_err:
        controller.completion(model="premium", messages=TEXT)
    with pytest.raises(Boom) as async_err:
        asyncio.run(_ask(controller))
    assert str(async_err.value) == str(sync_err.value) == "router failed: hard"


def test_a_cancelled_request_leaves_no_stuck_slot(monkeypatch, upstream):
    started = threading.Event()
    release = threading.Event()

    def score(prompt):
        if prompt == "first":
            started.set()
            release.wait(GUARD_S)
        return 0.9

    cls = _stub(score)
    _register(monkeypatch, "hi", cls)
    controller = _controller()

    async def scenario():
        first = asyncio.create_task(_ask(controller, "first"))
        while not started.is_set():
            await asyncio.sleep(0.001)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        # The cancelled score is still running in its thread; the next
        # one queues behind it rather than beside it, then runs.
        second = asyncio.create_task(_ask(controller, "second"))
        await asyncio.sleep(0)
        release.set()
        return await asyncio.wait_for(second, GUARD_S)

    res = asyncio.run(scenario())
    assert res._hidden_params["routellm_path"][-1]["picked"] == "cloud_strong"
    assert cls.probe.calls == 2
    assert cls.probe.peak == 1


# --- what the walk records --------------------------------------------------------


def _hashed(prompt):
    """A deterministic score that differs from prompt to prompt."""
    return int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _flat_registry():
    return EndpointRegistry.from_config(
        {"endpoints": {"a": {"model": "m_a"}, "b": {"model": "m_b"}}}
    )


def _vision_registry():
    return EndpointRegistry.from_config(
        {
            "endpoints": {
                "seeing": {"model": "m_s", "capabilities": {"vision": True}},
                "blind": {"model": "m_b", "capabilities": {"vision": False}},
            },
            "tiers": {"default": {"strong": "blind", "weak": "seeing"}},
        }
    )


VISION = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
        ],
    }
]

LEAVES = {"strong_model": "strong_leaf", "weak_model": "weak_leaf"}
WALKS = {
    "two_levels": (lambda: EndpointRegistry.from_config(CONFIG), "default", {}),
    "inherited": (lambda: _inheritance_registry({}), "root", LEAVES),
    "child_own_router": (
        lambda: _inheritance_registry({"router": "hi", "threshold": 0.9}),
        "root",
        LEAVES,
    ),
    "flat_pair": (_flat_registry, None, {"strong_model": "a", "weak_model": "b"}),
    "capability_forced": (_vision_registry, "default", {}),
}


@pytest.mark.parametrize("walk", sorted(WALKS))
@pytest.mark.parametrize("prompt", ["hard", "easy", "x" * 40, "what is this"])
def test_both_drivers_produce_the_same_path(monkeypatch, walk, prompt):
    _register(monkeypatch, "hi", _stub(_hashed))
    build, tier, extra = WALKS[walk]
    controller = _controller(registry=build(), **extra)
    messages = VISION if walk == "capability_forced" else [{"role": "user", "content": prompt}]
    reqs = requirements_module.derive(
        messages, {}, tier or "x", controller.endpoints.audio_tokens_per_second
    )
    args = (prompt, {}, tier, None, None, reqs)

    inline = controller._route(*args)
    awaited = asyncio.run(run_async(controller._route_steps(*args), controller._scorer))
    assert awaited == inline


def test_run_sync_and_run_async_throw_a_failure_into_the_walk_at_the_same_point():
    seen = []

    def walk():
        try:
            yield _call(lambda: 1 / 0)
        except ZeroDivisionError as exc:
            seen.append(type(exc))
        return (yield _call(lambda: "after"))

    from routellm.scoring import Score, Scorer

    def _call(fn):
        return Score(object(), fn, ())

    assert run_sync(walk()) == "after"
    assert asyncio.run(run_async(walk(), Scorer())) == "after"
    assert seen == [ZeroDivisionError, ZeroDivisionError]


# --- span, steering ---------------------------------------------------------------


def test_the_router_span_is_current_inside_the_score_and_records_the_same(monkeypatch, upstream):
    optional.importorskip("opentelemetry.sdk", "telemetry")
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from routellm import telemetry

    exporter = InMemorySpanExporter()
    monkeypatch.setattr(telemetry, "_exporter", lambda config: exporter)
    telemetry.configure(telemetry.TelemetryConfig(enabled=True))
    try:
        inside = []

        def score(prompt):
            inside.append(trace.get_current_span().name)
            return 0.9

        _register(monkeypatch, "hi", _stub(score))
        controller = _controller()

        def routed():
            telemetry._provider.force_flush()
            spans = [
                s for s in exporter.get_finished_spans() if s.name.startswith("routellm.route")
            ]
            exporter.clear()
            return [(s.name, dict(s.attributes)) for s in spans]

        controller.completion(model="premium", messages=TEXT)
        sync_spans = routed()
        asyncio.run(_ask(controller))
        async_spans = routed()
    finally:
        telemetry.shutdown()

    assert inside == ["routellm.route hi", "routellm.route hi"]
    assert async_spans == sync_spans
    ((_, attrs),) = sync_spans
    assert attrs["routellm.router.win_rate"] == 0.9
    assert attrs["routellm.router.picked"] == "cloud_strong"


def test_a_sticky_session_still_takes_its_side_without_scoring(monkeypatch, upstream):
    from routellm.session_affinity import SessionAffinityConfig

    scores = iter([0.9, 0.0])
    cls = _stub(lambda prompt: next(scores))
    _register(monkeypatch, "hi", cls)
    controller = _controller(
        session_affinity=SessionAffinityConfig(
            enabled=True, mode="floor", ttl_s=60, max_sessions=10
        ),
    )

    async def turns():
        first = await controller.acompletion(model="premium", messages=TEXT, session="s1")
        second = await controller.acompletion(model="premium", messages=TEXT, session="s1")
        return first, second

    first, second = asyncio.run(turns())
    assert first._hidden_params["routellm_path"][0]["picked"] == "cloud_strong"
    level = second._hidden_params["routellm_path"][0]
    assert level["picked"] == "cloud_strong"
    assert level["win_rate"] is None
    assert cls.probe.calls == 1
