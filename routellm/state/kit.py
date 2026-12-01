"""The `sqlite` state backend: one SQLite file shared by the worker processes of a host.

`SqliteStore` adapts the key-value store of `hop_top_kit.kv` (the `state`
extra) to the gateway's async `StateStore`. kit keeps every entry in one
table of a SQLite file in write-ahead-log mode, so every process that
opens the file sees the same state; `cas` is one statement and `incr`
one `BEGIN IMMEDIATE` transaction, so both are atomic across all of them
and the backend declares itself atomic.

kit's calls are synchronous. Each is a single statement taking tens of
microseconds, but one that meets another process's write lock waits for
it, up to the busy timeout, and a call that never yields would stall the
event loop and could not be timed out by the guard. So every call runs on
one worker thread owned by the store: the event loop only awaits it, the
guard's timeout applies, and a call still queued when its caller gives up
is dropped without running. The busy timeout is three quarters of the
section's `timeout_ms`, so a call stuck behind another process's lock
usually fails, having changed nothing, before the guard gives up on it,
rather than holding the thread, and every call queued behind it, for
kit's default of five seconds. Such a failure raises `StateUnavailable`
with `unchanged` set: the lock was never taken, so nothing was written
and the call may be repeated. A call that times out in the guard
instead (it was queued, or the lock came free at the last moment) may
still apply after its caller has given up: its outcome is unknown.

Where kit's corners differ from the gateway's contract, the adapter
holds the contract:

- a TTL must be positive, as everywhere; kit reads zero or less as "no
  expiry" in `cas` and `incr`, so the adapter refuses it before kit sees
  it. An infinite TTL means no expiry, as in the memory backend; kit
  refuses it, so the adapter passes "no expiry" instead;
- kit lists keys in no order; `list` sorts them;
- kit has no batch read; `get_many` reads key by key in one trip to the
  worker thread, which is not a snapshot: a key written meanwhile by
  another process may read before or after that write;
- a value that is not a counter, or an overflow, is a `ValueError`;
  every other kit failure (a locked or unreadable file, a closed store)
  is `StateUnavailable`, `unchanged` only for a busy or locked file and
  a closed store.

Expiry uses the wall clock, as kit does, so processes agree on it; a
clock step moves every expiry with it.
"""

from __future__ import annotations

import asyncio
import math
import sqlite3
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from hop_top_kit import kv

from routellm.config import ConfigError
from routellm.state.base import INT64_MAX, INT64_MIN, StateUnavailable

__all__ = ["SqliteStore"]

T = TypeVar("T")

#: SQLite's primary result codes for "another connection holds the lock".
_SQLITE_BUSY, _SQLITE_LOCKED = 5, 6


def busy_timeout_ms(timeout_ms: int) -> int:
    """How long a call waits for the write lock: three quarters of the guard's timeout."""
    return max(1, timeout_ms * 3 // 4)


def _check_key(key: Any) -> str:
    if not isinstance(key, str):
        raise TypeError(f"state keys are str, got {type(key).__name__}")
    return key


def _check_value(value: Any) -> bytes:
    if not isinstance(value, bytes | bytearray | memoryview):
        raise TypeError(f"state values are bytes, got {type(value).__name__}")
    return bytes(value)


def _ttl(ttl_s: float | None) -> float | None:
    """kit's TTL for the gateway's `ttl_s`: None for no expiry, else the positive seconds.

    Never zero or negative: kit reads those as "no expiry" in `cas` and
    `incr`, and as "already expired" in a plain put. Never infinite: kit
    refuses that, and the protocol reads it as no expiry.
    """
    if ttl_s is None:
        return None
    if isinstance(ttl_s, bool) or not isinstance(ttl_s, int | float):
        raise TypeError(f"ttl_s is a number of seconds, got {type(ttl_s).__name__}")
    if not ttl_s > 0:
        raise ValueError(f"ttl_s must be positive, got {ttl_s!r}")
    if math.isinf(ttl_s):
        return None
    return float(ttl_s)


def _never_took_the_lock(exc: BaseException) -> bool:
    """Whether kit failed because the file was busy or locked: then nothing was written.

    Every write is one autocommit statement, or for `incr` a transaction
    that takes the write lock first and is rolled back on any error, so a
    busy or locked failure leaves the file as it was. Any other failure
    may come after the write, and its outcome is unknown.
    """
    cause = exc.__cause__
    if not isinstance(cause, sqlite3.Error):
        return False
    code = getattr(cause, "sqlite_errorcode", None)
    return isinstance(code, int) and code & 0xFF in (_SQLITE_BUSY, _SQLITE_LOCKED)


def _ceiling(ceiling: int | None) -> int:
    """kit's ceiling: `NO_CEILING` for none, else clamped to int64 (same refusals)."""
    if ceiling is None:
        return kv.NO_CEILING
    if not isinstance(ceiling, int) or isinstance(ceiling, bool):
        raise TypeError(f"ceiling is an int, got {type(ceiling).__name__}")
    return min(max(ceiling, INT64_MIN), INT64_MAX)


class SqliteStore:
    """The gateway's state in a SQLite file, through kit's key-value store.

    Parameters
    ----------
    path : Path
        The database file; the registry has created it 0600 in a 0700
        directory.
    busy_timeout_ms : int
        How long one call waits for another process's write lock before
        failing.
    """

    atomic: ClassVar[bool] = True

    def __init__(self, path: Path, *, busy_timeout_ms: int = 50):
        try:
            # kit sets a new file up (write-ahead logging, the table) under a
            # wait of at least five seconds, so workers starting together on
            # one new file all open it; calls then wait `busy_timeout_ms`.
            self._store = kv.SqliteStore(str(path), busy_timeout=max(1, int(busy_timeout_ms)))
        except kv.KvError as exc:
            raise ConfigError(f"state file {path}: {exc}") from None
        self.path = path
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="routellm-state")
        self._lock = threading.Lock()
        self.closed = False

    @classmethod
    def from_config(cls, config: Any, path: Path | None) -> SqliteStore:
        """Build from the `state:` section: its file, and a busy timeout inside `timeout_ms`."""
        if path is None:
            raise ConfigError("state backend `sqlite` keeps a file: set state.path")
        return cls(path, busy_timeout_ms=busy_timeout_ms(config.timeout_ms))

    async def _run(self, op: Callable[[], T]) -> T:
        """Run `op` on the store's thread, translating kit's errors."""
        with self._lock:
            if self.closed:
                raise StateUnavailable("state store is closed", unchanged=True)
            try:
                future = self._executor.submit(op)
            except RuntimeError as exc:  # shut down meanwhile
                raise StateUnavailable("state store is closed", unchanged=True) from exc
        try:
            return await asyncio.wrap_future(future)
        except (kv.NotIntegerError, kv.IntegerOverflowError) as exc:
            raise ValueError(str(exc)) from exc
        except kv.KvError as exc:
            raise StateUnavailable(
                f"sqlite state store: {exc}", unchanged=_never_took_the_lock(exc)
            ) from exc

    # -- the protocol -------------------------------------------------------

    async def get(self, key: str) -> bytes | None:
        key = _check_key(key)
        return await self._run(lambda: self._store.get(key))

    async def get_many(self, keys: Sequence[str]) -> dict[str, bytes]:
        keys = [_check_key(k) for k in keys]
        if not keys:
            return {}

        def read() -> dict[str, bytes]:
            found = {}
            for key in keys:
                value = self._store.get(key)
                if value is not None:
                    found[key] = value
            return found

        return await self._run(read)

    async def list(self, prefix: str) -> list[str]:
        prefix = _check_key(prefix)
        return sorted(await self._run(lambda: self._store.list(prefix)))

    async def put(self, key: str, value: bytes, ttl_s: float | None = None) -> None:
        key, value, ttl = _check_key(key), _check_value(value), _ttl(ttl_s)
        if ttl is None:
            await self._run(lambda: self._store.put(key, value))
        else:
            await self._run(lambda: self._store.put_with_ttl(key, value, ttl))

    async def delete(self, key: str) -> None:
        key = _check_key(key)
        await self._run(lambda: self._store.delete(key))

    async def cas(
        self, key: str, expected: bytes | None, value: bytes, ttl_s: float | None = None
    ) -> bool:
        key, value, ttl = _check_key(key), _check_value(value), _ttl(ttl_s)
        if expected is not None:
            expected = _check_value(expected)
        return await self._run(lambda: self._store.compare_and_swap(key, expected, value, ttl))

    async def incr(
        self,
        key: str,
        delta: int,
        *,
        ttl_s: float | None = None,
        ceiling: int | None = None,
    ) -> tuple[int, bool]:
        key, ttl, bound = _check_key(key), _ttl(ttl_s), _ceiling(ceiling)
        if not isinstance(delta, int) or isinstance(delta, bool):
            raise TypeError(f"delta is an int, got {type(delta).__name__}")
        if not INT64_MIN <= delta <= INT64_MAX:
            raise ValueError("delta is outside the signed 64-bit range")
        return await self._run(lambda: self._store.increment(key, delta, bound, ttl))

    async def close(self) -> None:
        """Close kit's store once the calls already queued have run; idempotent."""
        with self._lock:
            if self.closed:
                return
            self.closed = True
            future = self._executor.submit(self._store.close)
        try:
            await asyncio.wrap_future(future)
        finally:
            self._executor.shutdown(wait=False)
