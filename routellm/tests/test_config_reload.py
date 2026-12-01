"""Config reload, the parts that need no server: coalescing, the signal, carried state.

The reload through a real server and a real SIGHUP is in
`test_config_reload_server.py`.
"""

import asyncio
import signal
from collections import defaultdict
from types import SimpleNamespace

import pytest

from routellm import reload as rl
from routellm.concurrency import ConcurrencyLimits, EndpointSaturated
from routellm.endpoints import EndpointRegistry
from routellm.payment.limits import PaymentLimits
from routellm.resilience import CircuitState, Resilience, ResilienceConfig
from routellm.session_affinity import Binding, SessionAffinity, SessionAffinityConfig


def registry(**endpoints) -> EndpointRegistry:
    return EndpointRegistry.from_config(
        {
            "endpoints": {
                name: {"model": f"openai/{name}", **spec} for name, spec in endpoints.items()
            }
        }
    )


KEYED = {"keys": [{"name": "k1", "api_key_env": "K1"}, {"name": "k2", "api_key_env": "K2"}]}


# --- coalescing -----------------------------------------------------------


def test_signals_during_a_reload_fold_into_one_more_and_never_overlap():
    async def scenario():
        release = asyncio.Event()
        running, peak, runs = 0, 0, 0

        async def reload():
            nonlocal running, peak, runs
            running += 1
            runs += 1
            peak = max(peak, running)
            await release.wait()
            running -= 1

        reloader = rl.Reloader(reload)
        reloader.request()
        await asyncio.sleep(0)
        for _ in range(3):  # three more signals while the first runs
            reloader.request()
        await asyncio.sleep(0)
        during = runs
        release.set()
        await reloader.wait()
        return during, runs, peak, reloader.running

    during, runs, peak, still = asyncio.run(scenario())
    assert during == 1
    assert runs == 2  # the three became one reload after the first
    assert peak == 1
    assert not still


def test_a_failing_reload_does_not_stop_later_ones():
    async def scenario():
        calls = []

        async def reload():
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("boom")

        reloader = rl.Reloader(reload)
        reloader.request()
        await reloader.wait()
        reloader.request()
        await reloader.wait()
        return len(calls)

    assert asyncio.run(scenario()) == 2


def test_no_sighup_means_no_reload_and_no_error(monkeypatch):
    monkeypatch.delattr(signal, "SIGHUP", raising=False)

    async def scenario():
        return rl.install(rl.Reloader(lambda: asyncio.sleep(0)))

    assert asyncio.run(scenario()) is None


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform")
def test_a_loop_off_the_main_thread_installs_nothing():
    import threading

    out = []

    def run():
        async def scenario():
            return rl.install(rl.Reloader(lambda: asyncio.sleep(0)))

        out.append(asyncio.run(scenario()))

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert out == [None]


# --- what changed ---------------------------------------------------------


def test_changed_sections_are_names_only():
    old = {"endpoints": {"a": {"api_key": "sk-old"}}, "tiers": {"t": 1}, "cache": {}}
    new = {"endpoints": {"a": {"api_key": "sk-new"}}, "tiers": {"t": 1}, "metrics": {}}
    assert rl.changed_sections(old, new) == ["cache", "endpoints", "metrics"]


def test_payment_scope_compares_bases_and_caps():
    a = rl.payment_scope(["https://x"], PaymentLimits("$0.01", {"https://x": "$0.005"}))
    assert a == rl.payment_scope(["https://x"], PaymentLimits("$0.01", {"https://x": "$0.005"}))
    assert a != rl.payment_scope(["https://x", "https://y"], PaymentLimits("$0.01"))
    assert a != rl.payment_scope(["https://x"], PaymentLimits("$0.02", {"https://x": "$0.005"}))


# --- breakers and cooldowns -----------------------------------------------


def _tripped(res: Resilience, name: str):
    cb = res.get_cb(name)
    cb.state = CircuitState.OPEN
    return cb


def test_breakers_and_cooldowns_survive_for_endpoints_that_remain_only():
    old = Resilience(ResilienceConfig(cb_fail_max=5))
    kept = _tripped(old, "a")
    _tripped(old, "gone")
    _tripped(old, "keyed#k1")
    _tripped(old, "keyed#dropped")
    old.cooldowns.update({"a": 2e9, "gone": 2e9, "keyed#k2": 2e9})

    new_registry = registry(a={}, keyed=KEYED)
    controller = SimpleNamespace(endpoints=new_registry, default_model_pair=None)
    new = Resilience(ResilienceConfig(cb_fail_max=9))
    new.adopt(old, rl.kept_names(controller))

    assert sorted(new.cb_map) == ["a", "keyed#k1"]
    assert new.cb_map["a"] is kept  # the same breaker: in-flight requests keep feeding it
    assert kept.state == CircuitState.OPEN and kept.fail_max == 9
    assert sorted(new.cooldowns) == ["a", "keyed#k2"]


def test_raw_names_of_the_flat_pair_keep_their_breakers():
    old = Resilience()
    _tripped(old, "openai/raw-strong")
    _tripped(old, "openai/raw-gone")
    pair = SimpleNamespace(strong="openai/raw-strong", weak="openai/raw-weak")
    controller = SimpleNamespace(endpoints=registry(), default_model_pair=pair)
    new = Resilience()
    new.adopt(old, rl.kept_names(controller))
    assert sorted(new.cb_map) == ["openai/raw-strong"]


# --- session bindings -----------------------------------------------------


def _affinity(reg, **cfg):
    return SessionAffinity(SessionAffinityConfig(enabled=True, **cfg), reg)


def test_a_binding_to_a_removed_endpoint_is_dropped_never_carried():
    old = _affinity(registry(a={}, b={}, keyed=KEYED))
    old.store.update("s-a", lambda _: Binding(endpoint="a", floors={"a\0b": "strong"}))
    old.store.update("s-b", lambda _: Binding(endpoint="b"))
    old.store.update("s-k", lambda _: Binding(endpoint="keyed", key="k1"))
    old.store.update("s-k2", lambda _: Binding(endpoint="keyed", key="k2"))
    old.store.update("s-floor", lambda _: Binding(floors={"a\0b": "strong", "b\0keyed": "weak"}))

    # `a` is removed; `keyed` keeps only k1.
    new = _affinity(registry(b={}, keyed={"keys": [{"name": "k1", "api_key_env": "K1"}]}))
    dropped = new.adopt(old)

    assert dropped == 1
    assert new.store.get("s-a") is None
    assert new.store.get("s-b") == Binding(endpoint="b")
    assert new.store.get("s-k") == Binding(endpoint="keyed", key="k1")
    assert new.store.get("s-k2") == Binding(endpoint="keyed", key=None)
    assert new.store.get("s-floor").floors == {"b\0keyed": "weak"}


def test_carry_state_moves_breakers_bindings_and_counts():
    def controller(reg, affinity):
        return SimpleNamespace(
            endpoints=reg,
            default_model_pair=None,
            resilience=Resilience(),
            concurrency=ConcurrencyLimits(),
            session_affinity=affinity,
            model_counts=defaultdict(lambda: defaultdict(int)),
        )

    old_reg = registry(a={}, b={"max_concurrency": 1})
    new_reg = registry(b={"max_concurrency": 1})
    old = controller(old_reg, _affinity(old_reg))
    _tripped(old.resilience, "a")
    _tripped(old.resilience, "b")
    old.session_affinity.store.update("s", lambda _: Binding(endpoint="a"))
    old.model_counts["router"]["b"] = 3
    asyncio.run(old.concurrency.acquire("b", _limited(1)))
    new = controller(new_reg, _affinity(new_reg))
    rl.carry_state(old, new)
    assert new.concurrency.in_use("b") == 1
    assert list(new.resilience.cb_map) == ["b"]
    assert len(new.session_affinity.store) == 0
    assert new.model_counts["router"]["b"] == 3


# --- concurrency slots ----------------------------------------------------


def _limited(limit, wait_ms=0):
    return SimpleNamespace(max_concurrency=limit, concurrency_wait_ms=wait_ms, max_waiting=None)


def test_a_slot_taken_before_a_reload_is_released_into_the_slots_new_requests_use():
    async def scenario():
        old, new = ConcurrencyLimits(), ConcurrencyLimits()
        lease = await old.acquire("a", _limited(1))
        gone = await old.acquire("gone", _limited(1))
        reg = registry(a={"max_concurrency": 1}, b={})
        new.adopt(old, rl.limit_of(SimpleNamespace(endpoints=reg)))
        assert new.names() == ["a"]
        # The bound holds across the overlap: the in-flight slot still counts.
        with pytest.raises(EndpointSaturated):
            await new.acquire("a", _limited(1))
        lease.release()  # the request in flight ends, on the old controller
        assert new.in_use("a") == 0
        again = await new.acquire("a", _limited(1))
        gone.release()  # an endpoint that is gone: releases harmlessly
        again.release()
        return old.in_use("gone"), new.in_use("a")

    assert asyncio.run(scenario()) == (0, 0)


def test_a_raised_limit_hands_the_new_slots_to_waiters():
    async def scenario():
        old = ConcurrencyLimits()
        held = await old.acquire("a", _limited(1))
        waiter = asyncio.create_task(old.acquire("a", _limited(1, wait_ms=5000)))
        await asyncio.sleep(0.01)
        new = ConcurrencyLimits()
        reg = registry(a={"max_concurrency": 2})
        new.adopt(old, rl.limit_of(SimpleNamespace(endpoints=reg)))
        lease = await asyncio.wait_for(waiter, 1)
        in_use = new.in_use("a")
        lease.release()
        held.release()
        return in_use, new.in_use("a")

    assert asyncio.run(scenario()) == (2, 0)
