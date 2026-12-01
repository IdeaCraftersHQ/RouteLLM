"""Per-endpoint concurrency: every way a held slot is given back.

A slot taken for a request goes back on completion, at the end of a
stream, on a client disconnect or a dropped stream, on an upstream
error, and at once on cancellation; a retry of the same endpoint keeps
it, and `try_acquire` never overtakes the line. Same world as
`test_endpoint_concurrency`: the controller in process against fakes on
127.0.0.1, `a` the pick and `b` its sibling.
"""

import asyncio
import contextlib
import gc

from routellm.concurrency import ConcurrencyLimits
from routellm.endpoints import Endpoint
from routellm.tests.test_endpoint_concurrency import (  # noqa: F401  (autouse fixtures)
    _ask,
    _keys,
    _limited,
    _one_slot,
    _served,
    _until,
    _walk,
    _warm,
    _world,
)

# --- every way a slot is given back ------------------------------------------------------


def test_released_on_normal_completion():
    controller, _, _ = _one_slot()
    res = asyncio.run(_ask(controller))
    assert _served(res) == "a"
    assert controller.concurrency.names() == ["a"]
    assert controller.concurrency.in_use("a") == 0


def test_a_stream_holds_its_slot_until_it_ends():
    controller, _, _ = _one_slot()

    async def run():
        stream = await _ask(controller, stream=True)
        during = controller.concurrency.in_use("a")
        chunks = [c async for c in stream]
        return during, chunks, controller.concurrency.in_use("a")

    during, chunks, after = asyncio.run(run())
    assert during == 1 and chunks and after == 0


def test_released_when_the_client_disconnects_mid_stream():
    controller, A, _ = _one_slot()
    A.first_delay = 5.0  # role chunk at once, the text much later

    async def run():
        stream = await _ask(controller, stream=True)
        await stream.__anext__()
        during = controller.concurrency.in_use("a")
        await stream.aclose()
        return during, controller.concurrency.in_use("a")

    assert asyncio.run(run()) == (1, 0)


def test_released_when_a_stream_is_dropped_unclosed():
    controller, A, _ = _one_slot()
    A.first_delay = 5.0

    async def run():
        stream = await _ask(controller, stream=True)
        during = controller.concurrency.in_use("a")
        del stream
        gc.collect()
        return during, controller.concurrency.in_use("a")

    assert asyncio.run(run()) == (1, 0)


def test_released_on_an_upstream_error_before_and_after_the_first_chunk():
    controller, A, _ = _one_slot()
    A.mode = "500"
    res = asyncio.run(_ask(controller))
    assert _served(res) == "b" and _walk(res) == [("a", "failed"), ("b", "served")]
    assert controller.concurrency.in_use("a") == 0

    A.mode = "die_after"

    async def run():
        stream = await _ask(controller, stream=True)
        failed = None
        try:
            async for _ in stream:
                pass
        except Exception as e:
            failed = e
        return failed, controller.concurrency.in_use("a")

    failed, in_use = asyncio.run(run())
    assert failed is not None and in_use == 0


def test_released_at_once_when_the_request_is_cancelled():
    controller, A, _ = _one_slot()
    A.delay = 5.0

    async def run():
        task = asyncio.create_task(_ask(controller))
        assert await _until(lambda: controller.concurrency.in_use("a") == 1)
        await asyncio.sleep(0.1)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return controller.concurrency.in_use("a")

    assert asyncio.run(run()) == 0


def test_a_retry_of_the_same_endpoint_keeps_its_slot():
    calls = []

    def mode(_body):
        calls.append(1)
        return "500" if len(calls) == 1 else "ok"

    controller, A, B = _one_slot()
    controller.resilience.config.max_retries = 2
    A.mode = mode

    async def run():
        return await asyncio.wait_for(_ask(controller), 10.0)

    res = asyncio.run(run())
    assert _served(res) == "a" and _walk(res) == []
    assert (len(A.hits), len(B.hits)) == (2, 0)
    assert controller.concurrency.in_use("a") == 0


def test_a_retry_keeps_its_slot_while_another_request_waits_for_it():
    # The router's own retry, not the provider SDK's (`max_retries: 0`).
    # Were the slot given back between attempts, the waiting request
    # would take it and be called before the retry.
    controller, A, _ = _world(
        a={
            "max_concurrency": 1,
            "concurrency_wait_ms": 8000,
            "max_waiting": 1,
            "extra": {"max_retries": 0},
        }
    )
    controller.resilience.config.max_retries = 1
    order = []

    def mode(body):
        text = body["messages"][-1]["content"]
        order.append(text)
        return "500" if order == ["first"] else "ok"

    A.mode, A.delay = mode, 0.3

    async def ask(text):
        return await controller.acompletion(
            model="default", messages=[{"role": "user", "content": text}]
        )

    async def run():
        first = asyncio.create_task(ask("first"))
        assert await _until(lambda: controller.concurrency.in_use("a") == 1)
        second = asyncio.create_task(ask("second"))
        assert await _until(lambda: controller.concurrency.waiting("a") == 1)
        return await asyncio.wait_for(asyncio.gather(first, second), 15.0)

    results = asyncio.run(run())
    assert [_served(r) for r in results] == ["a", "a"]
    assert order == ["first", "first", "second"]
    assert controller.concurrency.in_use("a") == 0


def test_try_acquire_never_waits_and_never_overtakes_the_line():
    async def run():
        limits = ConcurrencyLimits()
        ep = _limited(concurrency_wait_ms=5000)
        assert limits.try_acquire("free", Endpoint(name="free", model="m")) is not None
        lease = limits.try_acquire("a", ep)
        assert lease is not None and limits.in_use("a") == 1
        assert limits.try_acquire("a", ep) is None  # full: no wait
        waiter = asyncio.create_task(limits.acquire("a", ep))
        assert await _until(lambda: limits.waiting("a") == 1)
        lease.release()  # handed to the waiter, not to a later try
        assert limits.try_acquire("a", ep) is None
        (await waiter).release()
        again = limits.try_acquire("a", ep)
        assert again is not None
        again.release()
        return limits.in_use("a"), limits.waiting("a")

    assert asyncio.run(run()) == (0, 0)
