"""Per-endpoint concurrency limit (`max_concurrency`) and spill to the next candidate.

Request cases run the controller in process against fakes on 127.0.0.1.
A slot is usually held by taking it directly from the controller's
limits, so "the endpoint is busy" costs no upstream call and no sleep.
The random router takes the weak side: `a` is the pick, `b` its sibling.
Elapsed-time bounds are generous because the test host may be shared.
"""

import asyncio
import contextlib
import time

import pytest
from pydantic import ValidationError

from routellm.audit import AuditRecord, _walk_view, current_audit
from routellm.concurrency import ConcurrencyLimits, EndpointSaturated, EndpointsSaturated
from routellm.controller import Controller
from routellm.endpoints import Endpoint, EndpointRegistry
from routellm.failures import NOT_RETRIED, FailureClass, classify
from routellm.resilience import CircuitState, ResilienceConfig
from routellm.tests.fake_upstream import FakeUpstream

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "sk-fake")
    monkeypatch.setenv("KEY_A", "sk-fake-a")
    monkeypatch.setenv("KEY_B", "sk-fake-b")


def _ep(fake, **extra):
    return {"model": "openai/m", "api_base": fake.base, "api_key_env": "FAKE_KEY", **extra}


def _controller(config, **resilience):
    resilience.setdefault("max_retries", 0)
    controller = Controller(
        routers=["random"],
        endpoints=EndpointRegistry.from_config(config),
        default_router="random",
        default_threshold=0.0,
        resilience_config=ResilienceConfig(initial_backoff_ms=1, retry_jitter=0, **resilience),
        progress_bar=False,
    )
    controller.cache.config.enabled = False
    controller.pick_random = lambda: 0.0
    return controller


def _world(a=None, b=None, **resilience):
    A, B = FakeUpstream("A"), FakeUpstream("B")
    config = {
        "endpoints": {"a": _ep(A, **(a or {})), "b": _ep(B, **(b or {}))},
        "tiers": {"default": {"router": "random", "threshold": 0.0, "strong": "b", "weak": "a"}},
    }
    return _controller(config, **resilience), A, B


async def _ask(controller, **kwargs):
    return await controller.acompletion(model="default", messages=MESSAGES, **kwargs)


async def _hold(controller, name):
    """Take one slot of `name` as a busy request would."""
    return await controller.concurrency.acquire(name, controller.endpoints.resolve(name))


async def _until(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        await asyncio.sleep(0.005)
    return cond()


def _served(res):
    return res._hidden_params["routellm_endpoint"]


def _walk(res):
    walk = res._hidden_params["routellm_path"][-1].get("walk", [])
    return [(w["endpoint"], w["outcome"]) for w in walk]


@pytest.fixture(scope="module", autouse=True)
def _warm():
    """Pay litellm's lazy imports once, before anything is timed.

    These tests drive the controller in process, so the server's startup
    warm-up never runs; the same warm-up is run here instead.
    """
    from routellm.warmup import warm_up

    assert asyncio.run(warm_up()) is not None


# --- config ------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2", True])
def test_max_concurrency_must_be_a_positive_integer(bad):
    with pytest.raises(ValidationError):
        Endpoint(name="a", model="m", max_concurrency=bad)


def test_wait_and_line_bounds_need_a_limit_and_take_zero():
    for key in ("concurrency_wait_ms", "max_waiting"):
        with pytest.raises(ValidationError, match=f"{key} requires max_concurrency"):
            Endpoint(name="a", model="m", **{key: 10})
        with pytest.raises(ValidationError):
            Endpoint(name="a", model="m", max_concurrency=1, **{key: -1})
    ep = Endpoint(name="a", model="m", max_concurrency=2, concurrency_wait_ms=0, max_waiting=0)
    assert (ep.max_concurrency, ep.concurrency_wait_ms, ep.max_waiting) == (2, 0, 0)
    assert Endpoint(name="a", model="m").max_concurrency is None


def test_saturation_has_its_own_class_and_is_never_retried():
    error = EndpointSaturated("a", 1, "busy")
    assert classify(error) is FailureClass.SATURATED
    assert FailureClass.SATURATED in NOT_RETRIED


# --- the limit itself --------------------------------------------------------------------


def _limited(**extra):
    return Endpoint(name="a", model="m", max_concurrency=1, **extra)


def _one_slot(**a):
    return _world(a={"max_concurrency": 1, "concurrency_wait_ms": 0, **a})


def test_wait_zero_refuses_at_once_and_a_wait_is_bounded():
    async def run():
        limits = ConcurrencyLimits()
        held = await limits.acquire("a", _limited())
        with pytest.raises(EndpointSaturated, match="no wait"):
            await limits.acquire("a", _limited(concurrency_wait_ms=0))
        started = time.monotonic()
        with pytest.raises(EndpointSaturated, match="within 200 ms"):
            await limits.acquire("a", _limited(concurrency_wait_ms=200))
        elapsed = time.monotonic() - started
        held.release()
        held.release()  # idempotent
        return elapsed, limits.in_use("a"), limits.waiting("a")

    elapsed, in_use, waiting = asyncio.run(run())
    assert 0.19 <= elapsed < 2.0
    assert (in_use, waiting) == (0, 0)


def test_a_cancelled_waiter_leaves_the_line_and_a_handed_slot_is_passed_on():
    async def run():
        limits = ConcurrencyLimits()
        ep = _limited(concurrency_wait_ms=5000, max_waiting=2)
        held = await limits.acquire("a", ep)
        first = asyncio.create_task(limits.acquire("a", ep))
        second = asyncio.create_task(limits.acquire("a", ep))
        assert await _until(lambda: limits.waiting("a") == 2)
        held.release()  # handed to `first`, which is cancelled before it runs
        first.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await first
        lease = await asyncio.wait_for(second, 2.0)
        assert limits.in_use("a") == 1
        lease.release()
        return limits.in_use("a"), limits.waiting("a")

    assert asyncio.run(run()) == (0, 0)


# --- spill, wait and the line bound through the controller -------------------------------


def test_beyond_the_limit_a_request_waits_out_the_bound_then_spills():
    controller, A, B = _world(a={"max_concurrency": 1, "concurrency_wait_ms": 300})

    async def run():
        held = await _hold(controller, "a")
        started = time.monotonic()
        res = await _ask(controller)
        elapsed = time.monotonic() - started
        held.release()
        return res, elapsed

    res, elapsed = asyncio.run(run())
    assert _served(res) == "b"
    assert _walk(res) == [("a", "saturated"), ("b", "served")]
    assert res._hidden_params["routellm_path"][-1]["walk"][0]["failure_class"] == "saturated"
    assert 0.29 <= elapsed < 3.0
    assert (len(A.hits), len(B.hits)) == (0, 1)
    # Not an upstream failure: no breaker failure, no cooldown.
    breaker = controller.resilience.get_cb("a")
    assert breaker.failures == 0 and breaker.state is CircuitState.CLOSED
    assert controller.resilience.cooldowns == {}
    assert controller.concurrency.in_use("a") == 0


def test_a_slot_freed_within_the_bound_goes_to_the_waiter():
    controller, A, B = _world(a={"max_concurrency": 1, "concurrency_wait_ms": 5000})

    async def run():
        held = await _hold(controller, "a")
        asyncio.get_running_loop().call_later(0.2, held.release)
        started = time.monotonic()
        res = await _ask(controller)
        return res, time.monotonic() - started

    res, elapsed = asyncio.run(run())
    assert _served(res) == "a" and _walk(res) == []
    assert (len(A.hits), len(B.hits)) == (1, 0)
    assert 0.19 <= elapsed < 4.0
    assert controller.concurrency.in_use("a") == 0


def test_the_waiting_line_never_exceeds_its_bound_under_a_burst():
    controller, A, _ = _world(
        a={"max_concurrency": 1, "max_waiting": 2, "concurrency_wait_ms": 8000}
    )
    A.delay = 0.2

    async def run():
        held = await _hold(controller, "a")
        peak = 0
        stop = asyncio.Event()

        async def sample():
            nonlocal peak
            while not stop.is_set():
                peak = max(peak, controller.concurrency.waiting("a"))
                await asyncio.sleep(0.002)

        sampler = asyncio.create_task(sample())
        started = time.monotonic()
        burst = [asyncio.create_task(_ask(controller)) for _ in range(12)]
        # Ten spill at once; two wait.
        assert await _until(lambda: sum(t.done() for t in burst) == 10)
        assert controller.concurrency.waiting("a") == 2
        held.release()
        results = await asyncio.gather(*burst)
        elapsed = time.monotonic() - started
        stop.set()
        await sampler
        return results, peak, elapsed

    results, peak, elapsed = asyncio.run(run())
    served = [_served(r) for r in results]
    assert served.count("a") == 2 and served.count("b") == 10
    assert peak == 2
    assert elapsed < 6.0
    assert (controller.concurrency.in_use("a"), controller.concurrency.waiting("a")) == (0, 0)


def test_the_fake_upstream_takes_a_burst_of_simultaneous_connections():
    """A listen backlog of 5 resets the surplus of a burst on a loaded host."""
    import socket

    fake = FakeUpstream("A")
    host, port = fake.server.server_address
    socks = []
    try:
        for _ in range(64):
            s = socket.socket()
            s.setblocking(False)
            s.connect_ex((host, port))
            socks.append(s)
        for s in socks:
            s.setblocking(True)
            s.settimeout(5)
            s.sendall(b"GET /v1/models HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n")
            assert s.recv(16).startswith(b"HTTP/1.")
    finally:
        for s in socks:
            s.close()


def test_every_candidate_saturated_is_endpoints_saturated_in_the_walk_and_audit():
    controller, A, B = _world(
        a={"max_concurrency": 1, "concurrency_wait_ms": 0},
        b={"max_concurrency": 1, "concurrency_wait_ms": 0},
    )

    async def run():
        record = AuditRecord(request_id="r1")
        current_audit.set(record)
        held = [await _hold(controller, "a"), await _hold(controller, "b")]
        with pytest.raises(EndpointsSaturated) as info:
            await _ask(controller)
        for lease in held:
            lease.release()
        return info.value, record

    error, record = asyncio.run(run())
    assert error.endpoints == ["a", "b"] and error.retry_after == 1
    assert (len(A.hits), len(B.hits)) == (0, 0)
    view = _walk_view(record.walk)
    assert [(w["endpoint"], w["outcome"], w["failure_class"]) for w in view] == [
        ("a", "saturated", "saturated"),
        ("b", "saturated", "saturated"),
    ]


def test_a_real_failure_after_saturation_is_what_the_walk_raises():
    controller, _, B = _world(a={"max_concurrency": 1, "concurrency_wait_ms": 0})
    B.mode = "500"

    async def run():
        held = await _hold(controller, "a")
        try:
            await _ask(controller)
        finally:
            held.release()

    with pytest.raises(Exception) as info:
        asyncio.run(run())
    assert not isinstance(info.value, EndpointsSaturated)


def test_unset_limit_is_unlimited():
    controller, A, _ = _world()
    A.delay = 0.6

    async def run():
        started = time.monotonic()
        results = await asyncio.gather(*(_ask(controller) for _ in range(4)))
        return results, time.monotonic() - started

    results, elapsed = asyncio.run(run())
    assert [_served(r) for r in results] == ["a"] * 4
    assert all(_walk(r) == [] for r in results)
    assert elapsed < 2.0  # concurrent; four in a row would take 2.4 s
    assert controller.concurrency.names() == []


# --- keys and groups ---------------------------------------------------------------------


def test_the_limit_is_per_endpoint_not_per_key():
    A, B = FakeUpstream("A"), FakeUpstream("B")
    keyed = {
        "model": "openai/m",
        "api_base": A.base,
        "keys": [{"api_key_env": "KEY_A"}, {"api_key_env": "KEY_B"}],
        "max_concurrency": 1,
        "concurrency_wait_ms": 0,
    }
    controller = _controller(
        {
            "endpoints": {"a": keyed, "b": _ep(B)},
            "tiers": {
                "default": {"router": "random", "threshold": 0.0, "strong": "b", "weak": "a"}
            },
        }
    )

    async def run():
        held = await _hold(controller, "a")
        res = await _ask(controller)
        held.release()
        return res

    res = asyncio.run(run())
    # One saturated entry for the endpoint: its second key is not tried.
    assert _walk(res) == [("a", "saturated"), ("b", "served")]
    assert (len(A.hits), len(B.hits)) == (0, 1)


def test_a_saturated_group_member_is_skipped_for_the_next():
    fakes = {name: FakeUpstream(name) for name in ("g1", "g2", "spare")}
    endpoints = {name: _ep(fake) for name, fake in fakes.items()}
    endpoints["g1"].update(max_concurrency=1, concurrency_wait_ms=0)
    controller = _controller(
        {
            "endpoints": endpoints,
            "groups": {"pool": {"members": {"g1": 1, "g2": 1}}},
            "tiers": {
                "default": {
                    "router": "random",
                    "threshold": 0.0,
                    "strong": "spare",
                    "weak": "pool",
                }
            },
        }
    )

    async def run():
        held = await _hold(controller, "g1")
        res = await _ask(controller)
        held.release()
        return res

    res = asyncio.run(run())
    walk = res._hidden_params["routellm_path"][-1]["walk"]
    assert [(w["endpoint"], w.get("group"), w["outcome"]) for w in walk] == [
        ("g1", "pool", "saturated"),
        ("g2", "pool", "served"),
    ]
    assert [len(fakes[n].hits) for n in ("g1", "g2", "spare")] == [0, 1, 0]
