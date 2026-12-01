"""A per-endpoint concurrency limit, for upstreams of finite capacity.

An endpoint with `max_concurrency: N` serves at most N calls at once from
this process. A request that finds every slot taken waits for one, up to
`concurrency_wait_ms` (default `DEFAULT_WAIT_MS`), in a line at most
`max_waiting` long (default N). A request that finds the line full, or
that waits out the bound, gets `EndpointSaturated`: the fallback walk
records the endpoint as `saturated` and moves to the next candidate. No
request ever waits unbounded, and the line never grows past its bound.

Saturation is the gateway's own bound, not an upstream failure: it
never reaches the resilience layer, so it is never retried, never
counted by the circuit breaker and never starts a cooldown.

A slot is taken just before the upstream call and held until the
response is complete: across the resilience layer's retries of the
same endpoint, and for a stream until it ends, fails or is closed (a
client that goes away closes it). A freed slot is handed straight to
the first waiter, so a new arrival cannot overtake the line.

Optional work (a comparison call) uses `try_acquire`: a free slot now,
when nobody is waiting, or nothing.

State is per process; see docs/resilience.md.
"""

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from typing import Any

__all__ = [
    "DEFAULT_WAIT_MS",
    "ConcurrencyLimits",
    "EndpointSaturated",
    "EndpointsSaturated",
    "Lease",
]

logger = logging.getLogger(__name__)

#: Wait for a free slot when an endpoint sets none, in milliseconds.
DEFAULT_WAIT_MS = 1000


class EndpointSaturated(Exception):
    """One endpoint had no free slot within its wait bound.

    Attributes
    ----------
    endpoint : str
        The endpoint name.
    limit : int
        Its `max_concurrency`.
    """

    def __init__(self, endpoint: str, limit: int, reason: str):
        self.endpoint = endpoint
        self.limit = limit
        super().__init__(f"endpoint {endpoint} is at its concurrency limit ({limit}): {reason}")


class EndpointsSaturated(Exception):
    """Every candidate a request reached was saturated, none failed.

    Attributes
    ----------
    endpoints : list[str]
        The saturated endpoints, in walk order.
    retry_after : int
        Seconds a client should wait before trying again.
    """

    retry_after = 1

    def __init__(self, endpoints: list[str]):
        self.endpoints = list(dict.fromkeys(endpoints))
        super().__init__(
            "every candidate is at its concurrency limit: " + ", ".join(self.endpoints)
        )


class Lease:
    """One held slot; `release` gives it back, once, however often it is called."""

    __slots__ = ("_released", "_slots")

    def __init__(self, slots: "_Slots | None"):
        self._slots = slots
        self._released = slots is None

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._slots.give_back()

    def bind(self, stream: Any) -> None:
        """Release when `stream` ends, fails or is closed.

        `stream` is a `RoutedStream`. Its end hook covers a stream read
        to the end or failing; its close hook covers a consumer that
        stops early (a client that disconnects) and a stream dropped
        unclosed, which is closed when it is collected.
        """
        if self._released:
            return
        stream.also_on_end(lambda _chunks, _error: self.release())
        stream.also_on_close(self.release)


#: A lease on an endpoint without a limit: nothing to give back.
UNLIMITED = Lease(None)


class _Slots:
    """The slots and the waiting line of one endpoint."""

    def __init__(self, limit: int):
        self.limit = limit
        self.in_use = 0
        self.waiters: deque[asyncio.Future] = deque()
        self.loop: asyncio.AbstractEventLoop | None = None

    def waiting(self) -> int:
        return sum(1 for fut in self.waiters if not fut.done())

    async def take(self, wait_s: float, max_waiting: int) -> str | None:
        """Take a slot; None when one was taken, else why not."""
        self.loop = asyncio.get_running_loop()
        if self.in_use < self.limit and not self.waiting():
            self.in_use += 1
            return None
        if wait_s <= 0:
            return "no wait configured"
        if self.waiting() >= max_waiting:
            return f"{max_waiting} already waiting"
        fut = self.loop.create_future()
        self.waiters.append(fut)
        try:
            async with asyncio.timeout(wait_s):
                await fut
            return None
        except TimeoutError:
            if fut.done() and not fut.cancelled():
                # Handed over as the wait ran out: the slot is ours.
                return None
            return f"no slot freed within {int(wait_s * 1000)} ms"
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                # Handed over, then the caller went away: pass it on.
                self.give_back()
            raise
        finally:
            fut.cancel()
            try:
                self.waiters.remove(fut)
            except ValueError:
                pass

    def give_back(self) -> None:
        """Hand the slot to the first live waiter, else free it."""
        loop = self.loop
        if loop is not None and not loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is not loop:
                # A stream collected off the loop's thread: hand over there.
                loop.call_soon_threadsafe(self._give_back)
                return
        self._give_back()

    def resize(self, limit: int) -> None:
        """Take `limit` as the bound; slots it adds go to waiters first."""
        self.limit = limit
        while self.in_use < self.limit:
            fut = next((f for f in self.waiters if not f.done()), None)
            if fut is None:
                return
            self.in_use += 1
            fut.set_result(None)

    def _give_back(self) -> None:
        while self.waiters:
            fut = self.waiters.popleft()
            if not fut.done():
                fut.set_result(None)
                return
        self.in_use = max(0, self.in_use - 1)


class ConcurrencyLimits:
    """The per-endpoint slots of one controller, made on first use."""

    def __init__(self) -> None:
        self._slots: dict[str, _Slots] = {}

    async def acquire(self, name: str, endpoint: Any) -> Lease:
        """Take a slot on `endpoint` (registered as `name`), waiting within its bound.

        Returns a no-op lease for an endpoint without `max_concurrency`.

        Raises
        ------
        EndpointSaturated
            No slot within the wait bound, or the waiting line is full.
        """
        limit = getattr(endpoint, "max_concurrency", None)
        if limit is None:
            return UNLIMITED
        slots = self._slots.get(name)
        if slots is None:
            slots = self._slots[name] = _Slots(limit)
        slots.limit = limit
        wait_ms = endpoint.concurrency_wait_ms
        wait_s = (DEFAULT_WAIT_MS if wait_ms is None else wait_ms) / 1000
        max_waiting = limit if endpoint.max_waiting is None else endpoint.max_waiting
        started = time.monotonic()
        refused = await slots.take(wait_s, max_waiting)
        if refused is not None:
            logger.info("endpoint %s saturated: %s", name, refused)
            raise EndpointSaturated(name, limit, refused)
        waited = time.monotonic() - started
        if waited >= 0.001:
            logger.debug("endpoint %s: slot taken after %.0f ms", name, waited * 1000)
        return Lease(slots)

    def try_acquire(self, name: str, endpoint: Any) -> Lease | None:
        """Take a free slot on `endpoint` now, or None; never waits.

        For optional work (a shadow comparison call): it takes a slot
        only when one is free and nobody is waiting, so it never joins
        or overtakes the line. A slot it holds counts like any other.
        Must be called on the event loop the slots are used from.
        """
        limit = getattr(endpoint, "max_concurrency", None)
        if limit is None:
            return UNLIMITED
        slots = self._slots.get(name)
        if slots is None:
            slots = self._slots[name] = _Slots(limit)
        slots.limit = limit
        slots.loop = asyncio.get_running_loop()
        if slots.in_use >= slots.limit or slots.waiting():
            return None
        slots.in_use += 1
        return Lease(slots)

    def adopt(self, old: "ConcurrencyLimits", limit_of: Callable[[str], int | None]) -> None:
        """Take over `old`'s slots of endpoints that still have a limit.

        Used when the config is reloaded. A kept endpoint's slots are the
        same object, so a request still running on `old` gives its slot
        back to the count new requests take from, and the bound holds
        across the overlap; it takes the new `max_concurrency`. An
        endpoint that is gone, or no longer limited, is left behind:
        leases taken on it still release into it.
        """
        for name, slots in list(old._slots.items()):
            limit = limit_of(name)
            if limit is not None:
                slots.resize(limit)
                self._slots[name] = slots

    def in_use(self, name: str) -> int:
        """Slots of `name` held now; 0 for an endpoint never limited."""
        slots = self._slots.get(name)
        return slots.in_use if slots is not None else 0

    def waiting(self, name: str) -> int:
        """Requests waiting for a slot of `name` now."""
        slots = self._slots.get(name)
        return slots.waiting() if slots is not None else 0

    def names(self) -> list[str]:
        """Endpoints that have had a limit applied, sorted."""
        return sorted(self._slots)
