"""Upstream attempts: numbering, reasons, and which calls count as a retry.

In process, no extra needed: the observers are stand-ins.
"""

import asyncio

import pytest

from routellm import metrics
from routellm.attempts import Attempts
from routellm.resilience import Resilience, ResilienceConfig


class Transient(Exception):
    status_code = 503


class Denied(Exception):
    status_code = 401


def test_reasons_and_numbers_follow_the_walk():
    tries = Attempts()
    first = tries.next("a")
    assert (first.number, first.reason, first.retry) == (1, "initial", False)
    tries.failed("a", None, Transient())
    again = tries.next("a")
    assert (again.number, again.reason, again.retry) == (2, "retry", True)
    assert (again.after_error, again.after_class) == ("Transient", "transient")
    tries.failed("a", None, Transient())
    other = tries.next("b")
    assert (other.number, other.reason, other.retry) == (1, "fallback", False)


def test_the_next_key_of_the_same_endpoint_is_not_a_retry():
    tries = Attempts()
    tries.next("a", "k1")
    tries.failed("a", "k1", Denied())
    handover = tries.next("a", "k2")
    # Tracing still calls it the same endpoint again; it is a walk step, not a retry.
    assert handover.reason == "retry" and handover.retry is False
    assert handover.after_class == "credential"
    tries.failed("a", "k2", Transient())
    assert tries.next("a", "k2").retry is True


def test_both_observers_off_returns_the_call_unwrapped():
    async def call():
        return "ok"

    assert metrics.observing() is False
    assert Attempts().observe(call, endpoint="a") is call


def _counted(coro_fn):
    """Run `coro_fn()` as a request metrics is counting; return what it noted."""
    obs = metrics.Observation()

    async def go():
        metrics._CURRENT.set(obs)
        return await coro_fn()

    asyncio.run(go())  # the task's context: the set does not leak out
    return obs


def test_retries_in_place_are_noted_with_their_failure_class():
    hits = []

    async def call():
        hits.append(1)
        if len(hits) <= 2:
            raise Transient("busy")
        return "ok"

    async def go():
        config = ResilienceConfig(max_retries=3, initial_backoff_ms=0, cb_enabled=False)
        traced = Attempts().observe(call, endpoint="a")
        assert traced is not call
        return await Resilience(config).wrap_acompletion("a", traced)

    obs = _counted(go)
    assert len(hits) == 3
    assert obs.retries == [("a", "transient"), ("a", "transient")]


def test_a_fallback_after_retries_is_not_a_retry():
    async def fails():
        raise Transient("down")

    async def serves():
        return "ok"

    async def go():
        tries = Attempts()
        resilience = Resilience(ResilienceConfig(max_retries=1, initial_backoff_ms=0))
        with pytest.raises(Transient):
            await resilience.wrap_acompletion("a", tries.observe(fails, endpoint="a"))
        return await resilience.wrap_acompletion("b", tries.observe(serves, endpoint="b"))

    assert _counted(go).retries == [("a", "transient")]


def test_a_span_observer_sees_every_attempt_with_metrics_off():
    seen = []

    async def span(call, attempt):
        seen.append((attempt.number, attempt.reason))
        return await call()

    hits = []

    async def call():
        hits.append(1)
        if len(hits) == 1:
            raise Transient("busy")
        return "ok"

    async def go():
        config = ResilienceConfig(max_retries=1, initial_backoff_ms=0, cb_enabled=False)
        return await Resilience(config).wrap_acompletion(
            "a", Attempts().observe(call, endpoint="a", span=span)
        )

    assert asyncio.run(go()) == "ok"
    assert seen == [(1, "initial"), (2, "retry")]
