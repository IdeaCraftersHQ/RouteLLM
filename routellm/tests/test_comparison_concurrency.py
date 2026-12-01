"""Shadow comparison calls under an endpoint's `max_concurrency`.

A comparison takes a slot on the endpoint it calls, without waiting, or
is skipped and recorded `saturated`. Its slot counts like a routed
call's and goes back however the call ends. The controller runs in
process against fakes on 127.0.0.1 (see `test_comparison`): the primary
is always `a`; `c` is the limited endpoint, and tier `to_c` routes to
it with `b` as its sibling.
"""

import asyncio
import time

from routellm.tests.test_comparison import (  # noqa: F401  (fixtures: env key, fakes)
    MESSAGES,
    _key,
    build,
    shadows,
    ups,
)

#: `max_retries: 0`: one upstream hit per call, no SDK retry of a 500.
LIMITED = {"c": {"max_concurrency": 1, "concurrency_wait_ms": 0, "extra": {"max_retries": 0}}}
TIERS = {
    "default": {"router": "pin_strong", "threshold": 0.0, "strong": "a", "weak": "b"},
    "to_c": {"router": "pin_strong", "threshold": 0.0, "strong": "c", "weak": "b"},
}


def _limited(ups, tmp_path, **comparison):
    return build(ups, {"enabled": True, **comparison}, tmp_path, extra=LIMITED, tiers=TIERS)


async def _until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        await asyncio.sleep(0.005)
    return cond()


def test_a_shadow_to_a_saturated_endpoint_is_skipped_and_recorded(ups, tmp_path):
    controller = _limited(ups, tmp_path)

    async def go():
        held = await controller.concurrency.acquire("c", controller.endpoints.resolve("c"))
        started = time.monotonic()
        res = await controller.acompletion(model="default", messages=MESSAGES, compare="c")
        await controller.comparison.drain()
        took = time.monotonic() - started
        held.release()
        return res, took

    res, took = asyncio.run(go())
    assert res.choices[0].message.content == "hello from a"
    assert len(ups["c"].hits) == 0  # no call beyond the limit
    (row,) = shadows(tmp_path)
    assert row["routellm"]["endpoint"] == "c"
    assert row["routellm"]["comparison"]["error"] == "saturated"
    assert took < 2.0  # skipped at once, not after a wait
    assert controller.concurrency.in_use("c") == 0


def test_a_shadow_in_flight_holds_a_slot_that_routed_calls_count(ups, tmp_path):
    controller = _limited(ups, tmp_path)
    ups["c"].delay = 0.5

    async def go():
        await controller.acompletion(model="default", messages=MESSAGES, compare="c")
        held = await _until(lambda: controller.concurrency.in_use("c") == 1)
        # The shadow has c's only slot: a request routed to c spills.
        res = await controller.acompletion(model="to_c", messages=MESSAGES)
        await controller.comparison.drain()
        return held, res

    held, res = asyncio.run(go())
    assert held
    walk = res._hidden_params["routellm_path"][-1]["walk"]
    assert [(w["endpoint"], w["outcome"]) for w in walk] == [("c", "saturated"), ("b", "served")]
    assert len(ups["c"].hits) == 1  # the shadow's call only
    assert controller.concurrency.in_use("c") == 0


def test_the_slot_goes_back_when_the_shadow_fails_or_times_out(ups, tmp_path):
    controller = _limited(ups, tmp_path, timeout_ms=200)

    async def once():
        await controller.acompletion(model="default", messages=MESSAGES, compare="c")
        await controller.comparison.drain()
        return controller.concurrency.in_use("c")

    ups["c"].mode = "500"
    assert asyncio.run(once()) == 0
    ups["c"].mode, ups["c"].delay = "ok", 2.0  # cut off at 200 ms: cancelled
    assert asyncio.run(once()) == 0
    errors = [row["routellm"]["comparison"]["error"] for row in shadows(tmp_path)]
    assert sorted(errors) == ["timeout", "upstream_error"]


def test_a_compare_candidate_is_held_to_the_limit_too(ups, tmp_path):
    controller = _limited(ups, tmp_path, allow_untiered_compare=True)

    async def go():
        held = await controller.concurrency.acquire("c", controller.endpoints.resolve("c"))
        out = await controller.comparison.compare(["b", "c"], {"messages": MESSAGES})
        held.release()
        return out

    results = {r["endpoint"]: r for r in asyncio.run(go())["results"]}
    assert results["b"]["error"] is None
    assert results["c"]["error"] == "saturated"
    assert len(ups["c"].hits) == 0
