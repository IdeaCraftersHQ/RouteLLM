"""The default state store: a dictionary in this process.

`MemoryStore` keeps every entry in the memory of the process that
created it. It is correct for any number of tasks and threads in that
process, since every operation reads and writes under one lock with no
await in between, so it declares itself atomic. It shares nothing with
any other process: several workers each have their own store and see
none of each other's state, which is exactly how the gateway behaves
without a store at all. A restart empties it.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

from routellm.state.base import (
    INT64_MAX,
    INT64_MIN,
    StateUnavailable,
    decode_int,
    encode_int,
)

__all__ = ["MemoryStore"]

#: Writes between two sweeps of expired entries.
_SWEEP_EVERY = 1024


def _check_value(value: Any) -> bytes:
    if not isinstance(value, bytes | bytearray | memoryview):
        raise TypeError(f"state values are bytes, got {type(value).__name__}")
    return bytes(value)


def _check_ttl(ttl_s: float | None) -> None:
    if ttl_s is not None and not ttl_s > 0:
        raise ValueError(f"ttl_s must be positive, got {ttl_s!r}")


class MemoryStore:
    """Entries in a dictionary, with expiries; atomic within one process only.

    Parameters
    ----------
    clock : callable, optional
        Monotonic seconds; expiries are measured on it. Tests replace it.
    """

    atomic: ClassVar[bool] = True

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        # key -> (value, expires_at or None)
        self._data: dict[str, tuple[bytes, float | None]] = {}
        self._writes = 0
        self.closed = False

    @classmethod
    def from_config(cls, config: Any, path: Path | None) -> MemoryStore:
        """Build from the `state:` section; the memory backend reads none of it."""
        return cls()

    # -- helpers, called with the lock held --------------------------------

    def _live(self, key: str, now: float) -> tuple[bytes, float | None] | None:
        if self.closed:
            raise StateUnavailable("state store is closed", unchanged=True)
        entry = self._data.get(key)
        if entry is None:
            return None
        if entry[1] is not None and entry[1] <= now:
            del self._data[key]
            return None
        return entry

    def _write(self, key: str, value: bytes, expires: float | None, now: float) -> None:
        self._data[key] = (value, expires)
        self._writes += 1
        if self._writes % _SWEEP_EVERY == 0:
            for stale in [k for k, e in self._data.items() if e[1] is not None and e[1] <= now]:
                del self._data[stale]

    @staticmethod
    def _expiry(ttl_s: float | None, now: float) -> float | None:
        return None if ttl_s is None else now + ttl_s

    # -- the protocol -------------------------------------------------------

    async def get(self, key: str) -> bytes | None:
        with self._lock:
            entry = self._live(key, self._clock())
        return None if entry is None else entry[0]

    async def get_many(self, keys: Sequence[str]) -> dict[str, bytes]:
        found = {}
        with self._lock:
            now = self._clock()
            for key in keys:
                entry = self._live(key, now)
                if entry is not None:
                    found[key] = entry[0]
        return found

    async def list(self, prefix: str) -> list[str]:
        with self._lock:
            now = self._clock()
            keys = [k for k in list(self._data) if k.startswith(prefix)]
            return sorted(k for k in keys if self._live(k, now) is not None)

    async def put(self, key: str, value: bytes, ttl_s: float | None = None) -> None:
        value = _check_value(value)
        _check_ttl(ttl_s)
        with self._lock:
            now = self._clock()
            self._live(key, now)
            self._write(key, value, self._expiry(ttl_s, now), now)

    async def delete(self, key: str) -> None:
        with self._lock:
            if self._live(key, self._clock()) is not None:
                del self._data[key]

    async def cas(
        self, key: str, expected: bytes | None, value: bytes, ttl_s: float | None = None
    ) -> bool:
        value = _check_value(value)
        if expected is not None:
            expected = _check_value(expected)
        _check_ttl(ttl_s)
        with self._lock:
            now = self._clock()
            entry = self._live(key, now)
            current = None if entry is None else entry[0]
            if current != expected:
                return False
            self._write(key, value, self._expiry(ttl_s, now), now)
            return True

    async def incr(
        self,
        key: str,
        delta: int,
        *,
        ttl_s: float | None = None,
        ceiling: int | None = None,
    ) -> tuple[int, bool]:
        if not isinstance(delta, int) or isinstance(delta, bool):
            raise TypeError(f"delta is an int, got {type(delta).__name__}")
        if not INT64_MIN <= delta <= INT64_MAX:
            raise ValueError("delta is outside the signed 64-bit range")
        _check_ttl(ttl_s)
        with self._lock:
            now = self._clock()
            entry = self._live(key, now)
            current = 0 if entry is None else decode_int(entry[0])
            updated = current + delta
            if not INT64_MIN <= updated <= INT64_MAX:
                raise ValueError("incr would overflow the signed 64-bit range")
            if ceiling is not None and delta > 0 and updated > ceiling:
                return current, False
            # A new entry takes the TTL; a live counter keeps its expiry.
            expires = self._expiry(ttl_s, now) if entry is None else entry[1]
            self._write(key, encode_int(updated), expires, now)
            return updated, True

    async def close(self) -> None:
        with self._lock:
            self.closed = True
            self._data.clear()
