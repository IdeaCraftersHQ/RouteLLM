"""Router scoring as a step the routing walk yields.

The walk that turns a prompt into an endpoint (`Controller._route_steps`,
`routing.walk_tier`) is written once, as a generator. Where a router must
score the prompt it yields a `Score` and is sent back what the call
returned, or has the call's exception thrown in at the same point. Two
drivers run it:

- `run_sync` makes each call inline. `Controller.completion` and every
  sync entry point use it, so they behave as they always did.
- `run_async` awaits each call through a `Scorer`, which runs it in a
  worker thread. `Controller.acompletion` uses it, so a router that
  computes or blocks on I/O no longer holds the event loop; everything
  else the walk does (traffic rules, middleware, policy and capability
  checks, session steering, span bookkeeping) stays on the loop.

A router scores one prompt at a time per instance unless its class sets
`CONCURRENT_SCORING = True` (see `routellm.routers.base.Router`).
"""

import asyncio
import contextvars
import dataclasses
import inspect
import os
import weakref
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

#: Worker threads shared by routers that opt into concurrent scoring:
#: the standard library's default bound for I/O-bound pools, since the
#: routers that opt in mostly wait on an embedding call or release the
#: GIL in native inference.
POOL_WORKERS = min(32, (os.cpu_count() or 1) + 4)


@dataclasses.dataclass(frozen=True)
class Score:
    """One router call the walk needs: `call(*args)` on behalf of `router`."""

    router: Any
    call: Callable[..., Any]
    args: tuple


Steps = Generator[Score, Any, Any]


def steps_of(run: Callable[..., Any], *args: Any) -> Steps:
    """Call `run(*args)` as a step: yield from it if it yields, else return its value.

    Lets a wrapper such as `Steer.wrap` return a plain result (a side
    taken without scoring) or the wrapped steps, unchanged.
    """
    result = run(*args)
    if inspect.isgenerator(result):
        return (yield from result)
    return result


def run_sync(steps: Steps) -> Any:
    """Drive `steps` to its return value, making every `Score` call inline."""
    send, value = steps.send, None
    while True:
        try:
            score = send(value)
        except StopIteration as stop:
            return stop.value
        try:
            value, send = score.call(*score.args), steps.send
        except BaseException as exc:
            value, send = exc, steps.throw


async def run_async(steps: Steps, scorer: "Scorer") -> Any:
    """Drive `steps` to its return value, awaiting every `Score` through `scorer`.

    A call's exception, or the request's cancellation while a call is in
    flight, is thrown into the walk where the call was yielded, as
    `run_sync` does with a call that raises.
    """
    send, value = steps.send, None
    while True:
        try:
            score = send(value)
        except StopIteration as stop:
            return stop.value
        try:
            value, send = await scorer(score), steps.send
        except BaseException as exc:
            value, send = exc, steps.throw


def concurrent_scoring(router: Any) -> bool:
    """Whether `router` declared that it may score several prompts at once."""
    return getattr(router, "CONCURRENT_SCORING", False) is True


class _Serial:
    """One router's single-worker executor, shut down once no scorer holds it.

    Holds the router, so its id, the key it is filed under, is never
    reused by another object while this lives.
    """

    __slots__ = ("__weakref__", "executor", "router")

    def __init__(self, router: Any):
        self.router = router
        name = f"routellm-score-{type(router).__name__}"
        self.executor = ThreadPoolExecutor(1, thread_name_prefix=name)
        weakref.finalize(self, self.executor.shutdown, wait=False)


class Scorer:
    """Runs `Score` calls in worker threads, off the event loop.

    A router that opts into concurrent scoring uses one shared pool of
    `POOL_WORKERS` threads. Any other router gets a single-worker
    executor of its own, so its calls run one at a time, in the order
    they were requested. A request cancelled while its call runs leaves
    that call to finish in its thread; the next call for the router
    queues behind it, so a serialised router never overlaps itself and
    no slot is left held. A router a config reload reuses keeps its
    executor (`adopt`), so requests on the old and the new runtime queue
    on the same thread.

    Each call runs in a copy of the caller's context, so the request's
    trace span, audit record and other context variables are visible to
    the router as they were when it ran on the loop. A variable the
    router sets is not seen by the caller afterwards.
    """

    def __init__(self, pool_workers: int = POOL_WORKERS):
        self._pool_workers = pool_workers
        self._pool: ThreadPoolExecutor | None = None
        self._serial: dict[int, _Serial] = {}

    def _executor(self, router: Any) -> ThreadPoolExecutor:
        if concurrent_scoring(router):
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    self._pool_workers, thread_name_prefix="routellm-score"
                )
                weakref.finalize(self, self._pool.shutdown, wait=False)
            return self._pool
        return self._serial_for(router).executor

    def _serial_for(self, router: Any) -> _Serial:
        held = self._serial.get(id(router))
        if held is None:
            held = self._serial[id(router)] = _Serial(router)
        return held

    def adopt(self, old: "Scorer", routers: Iterable[Any]) -> None:
        """Score each of `routers` on the executor `old` scores it on.

        For the routers a reload reuses: a serialised one must not score
        for the old runtime and the new one at once. One `old` has not
        scored on yet gets its executor now, so a request still on the
        old runtime queues on it too. Concurrent routers need nothing.
        """
        for router in routers:
            if not concurrent_scoring(router):
                self._serial[id(router)] = old._serial_for(router)

    async def __call__(self, score: Score) -> Any:
        loop = asyncio.get_running_loop()
        context = contextvars.copy_context()
        return await loop.run_in_executor(
            self._executor(score.router), context.run, score.call, *score.args
        )
