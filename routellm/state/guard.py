"""What the gateway holds: a backend behind a namespace, a timeout and a breaker.

Every call goes to the backend under `prefix` and must finish within
`timeout_ms`; a timeout or a store error raises `StateUnavailable`. After
`failure_threshold` such failures in a row the backend is skipped for
`open_s` seconds: calls raise `StateUnavailable` at once, so an outage
costs each request nothing rather than a timeout. The first call after
that window is a trial; it closes the breaker on success and reopens it
on failure.

Invalid arguments (`TypeError`, `ValueError`) are the caller's mistake,
not the store's, and pass through without counting.

What a failure says about the call (`StateUnavailable.unchanged`):

- skipped by the open breaker: never reached the backend, `unchanged`;
- the backend's own `StateUnavailable`: passed through as raised, so a
  backend that knows it changed nothing says so;
- the timeout, or any other error: outcome unknown. The guard stops
  waiting but cannot stop a call the backend is already running, which
  may still apply afterwards; it cannot tell that call from one the
  backend dropped unrun, so both are unknown.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

from routellm.state.base import StateStore, StateUnavailable

__all__ = ["GuardedStore"]

T = TypeVar("T")

#: Store errors a backend may let escape; counted like `StateUnavailable`.
_STORE_ERRORS = (StateUnavailable, TimeoutError, OSError, ConnectionError)


class GuardedStore:
    """A backend with a key prefix, a per-call timeout and a breaker.

    Parameters
    ----------
    inner : StateStore
        The backend.
    backend : str
        The backend's name in the registry.
    prefix : str
        Prepended to every key, so several gateways can share a backend.
    timeout_ms : int
        Longest a single call may take.
    refresh_ms : int
        How stale a holder's local copy of shared state may get; kept
        here for the holders, unused by the store itself.
    failure_threshold : int
        Failures in a row that open the breaker.
    open_s : float
        Seconds the backend is skipped once the breaker opens.
    clock : callable
        Monotonic seconds; tests replace it.
    """

    def __init__(
        self,
        inner: StateStore,
        *,
        backend: str,
        prefix: str = "",
        timeout_ms: int = 50,
        refresh_ms: int = 1000,
        failure_threshold: int = 3,
        open_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.inner = inner
        self.backend = backend
        self.atomic = bool(getattr(inner, "atomic", False))
        self.prefix = prefix
        self.timeout_s = timeout_ms / 1000
        self.refresh_s = refresh_ms / 1000
        self.failure_threshold = failure_threshold
        self.open_s = open_s
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until = 0.0
        self.closed = False

    # -- the breaker ---------------------------------------------------------

    def _admit(self) -> None:
        with self._lock:
            if self._failures >= self.failure_threshold and self._clock() < self._open_until:
                raise StateUnavailable(
                    f"state backend `{self.backend}` skipped after repeated failures",
                    unchanged=True,
                )

    def _record(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._failures = 0
                return
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._open_until = self._clock() + self.open_s

    async def _call(self, op: Callable[[], Awaitable[T]]) -> T:
        self._admit()
        try:
            result = await asyncio.wait_for(op(), self.timeout_s)
        except TimeoutError:
            self._record(False)
            raise StateUnavailable(
                f"state backend `{self.backend}` timed out after {self.timeout_s * 1000:g} ms"
            ) from None
        except StateUnavailable:
            self._record(False)
            raise
        except _STORE_ERRORS as exc:
            self._record(False)
            raise StateUnavailable(f"state backend `{self.backend}`: {exc}") from exc
        self._record(True)
        return result

    # -- the protocol, namespaced --------------------------------------------

    async def get(self, key: str) -> bytes | None:
        return await self._call(lambda: self.inner.get(self.prefix + key))

    async def get_many(self, keys: Sequence[str]) -> dict[str, bytes]:
        keys = list(keys)
        found = await self._call(lambda: self.inner.get_many([self.prefix + k for k in keys]))
        cut = len(self.prefix)
        return {k[cut:]: v for k, v in found.items()}

    async def list(self, prefix: str) -> list[str]:
        keys = await self._call(lambda: self.inner.list(self.prefix + prefix))
        cut = len(self.prefix)
        return [k[cut:] for k in keys]

    async def put(self, key: str, value: bytes, ttl_s: float | None = None) -> None:
        await self._call(lambda: self.inner.put(self.prefix + key, value, ttl_s))

    async def delete(self, key: str) -> None:
        await self._call(lambda: self.inner.delete(self.prefix + key))

    async def cas(
        self, key: str, expected: bytes | None, value: bytes, ttl_s: float | None = None
    ) -> bool:
        return await self._call(lambda: self.inner.cas(self.prefix + key, expected, value, ttl_s))

    async def incr(
        self,
        key: str,
        delta: int,
        *,
        ttl_s: float | None = None,
        ceiling: int | None = None,
    ) -> tuple[int, bool]:
        return await self._call(
            lambda: self.inner.incr(self.prefix + key, delta, ttl_s=ttl_s, ceiling=ceiling)
        )

    async def close(self) -> None:
        """Close the backend; idempotent."""
        if self.closed:
            return
        self.closed = True
        await self.inner.close()
