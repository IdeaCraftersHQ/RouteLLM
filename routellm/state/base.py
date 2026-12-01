"""The state store interface, its error, and which state may live where.

A state store holds the gateway's runtime state under string keys, as
bytes, each with an optional expiry. Everything is async so a backend
reached over the network never blocks the event loop.

Two operations check and update in one step, and are what money and
privacy state rely on:

- `cas` writes only when the entry is still what the caller read: absent,
  or present with exactly the expected bytes;
- `incr` adds a signed 64-bit delta to a counter, refusing a positive
  delta that would take it past a ceiling, and changing nothing when it
  refuses.

A backend that cannot do both atomically across every process that
shares it declares `atomic = False`, and `check_holders` keeps money and
privacy state off it.

Counters are stored as canonical ASCII decimal bytes (`-?(0|[1-9][0-9]*)`,
no `-0`), so a value written by `incr` reads back with `get` and serves
as a `cas` expectation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import ClassVar, Protocol, runtime_checkable

from routellm.config import ConfigError

__all__ = [
    "ATOMIC_HOLDERS",
    "HOLDERS",
    "INT64_MAX",
    "INT64_MIN",
    "StateStore",
    "StateUnavailable",
    "check_holders",
    "decode_int",
    "encode_int",
]

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1

_CANONICAL = re.compile(rb"-?(0|[1-9][0-9]*)")


class StateUnavailable(Exception):
    """The store failed, timed out, or is being skipped after repeated failures.

    Whether the call took effect is unknown unless `unchanged` is True:
    a call that timed out may still be applied afterwards, and a failure
    may come after the write. `unchanged` is True only when the store
    certainly changed nothing (the call never reached it, or the backend
    failed before it could write); such a call may be repeated as is.
    See `StateStore` for how a holder recovers from an unknown outcome.

    Parameters
    ----------
    message : str
        What failed.
    unchanged : bool
        True only when the call certainly changed nothing.
    """

    def __init__(self, message: str = "", *, unchanged: bool = False):
        super().__init__(message)
        self.unchanged = unchanged


def encode_int(value: int) -> bytes:
    """The canonical bytes of a counter value."""
    return str(value).encode("ascii")


def decode_int(value: bytes) -> int:
    """The counter held in `value`; `ValueError` unless canonical and within 64 bits."""
    if not _CANONICAL.fullmatch(value) or value == b"-0":
        raise ValueError("value is not a canonical ASCII decimal integer")
    number = int(value)
    if not INT64_MIN <= number <= INT64_MAX:
        raise ValueError("value is outside the signed 64-bit range")
    return number


@runtime_checkable
class StateStore(Protocol):
    """What every backend provides.

    Keys are strings; values are bytes. An entry whose TTL has passed is
    absent to every operation. A TTL is in seconds and must be positive;
    None, or an infinite TTL, means no expiry. Store failures raise `StateUnavailable`;
    invalid arguments, and an `incr` that cannot apply (overflow, a
    value that is not a counter), raise `TypeError` or `ValueError` and
    change nothing.

    The holder contract for `StateUnavailable`. When `unchanged` is set,
    the call changed nothing and may be repeated as is. Otherwise its
    outcome is unknown: it may have been applied, or may still be
    applied after the caller has given up. Then:

    - `get`, `get_many` and `list` read only; repeat them freely.
    - `put` and `delete` may land late, over a newer write. Repeat them
      only where the last write winning is acceptable; otherwise write
      with `cas`.
    - `incr` must never be repeated blindly: the first may have counted,
      and the repeat would count twice. A limit (budget, quota) treats
      the step as spent and does not refund it: refusing early is the
      safe side, and a refund for a step that never landed would let the
      limit be exceeded. A counter that must count exactly once is kept
      with `cas` instead, as below.
    - `cas` is resolved by reading again. A value carrying the caller's
      own token (a request or operation id inside the value) means the
      swap applied. Any other value means it has not applied yet, but
      it still may while the entry holds the expected bytes; before
      acting on "not applied", the caller moves the entry off those
      bytes with a `cas` of its own (to a value with a fresh token), so
      the first can no longer land. With `expected=None`, that is a
      `cas(key, None, <void marker>)`; when it fails, the entry is
      there, and its value says who wrote it.

    Every holder of money or privacy state fails closed on an unknown
    outcome: the request is refused (or the stricter class applies)
    whatever the late call does.
    """

    #: True when `cas` and `incr` are atomic across every process the store is shared with.
    atomic: ClassVar[bool]

    async def get(self, key: str) -> bytes | None:
        """The value under `key`, or None when there is none."""

    async def get_many(self, keys: Sequence[str]) -> dict[str, bytes]:
        """The values under `keys` that exist; absent keys are left out."""

    async def list(self, prefix: str) -> list[str]:
        """The keys starting with `prefix`, sorted."""

    async def put(self, key: str, value: bytes, ttl_s: float | None = None) -> None:
        """Write `value` under `key`, replacing any entry and its expiry."""

    async def delete(self, key: str) -> None:
        """Remove the entry under `key`; nothing happens when there is none."""

    async def cas(
        self, key: str, expected: bytes | None, value: bytes, ttl_s: float | None = None
    ) -> bool:
        """Write `value` only if the entry is still `expected`; return whether it did.

        `expected=None` means the key must be absent (an expired entry
        counts as absent); bytes mean present with exactly those bytes.
        The new value takes `ttl_s` (None: no expiry). A refused swap
        changes nothing.

        Values are compared, not versions, so the same bytes written
        twice compare equal (the ABA case): a holder that must tell those
        writes apart puts a counter inside its value.
        """

    async def incr(
        self,
        key: str,
        delta: int,
        *,
        ttl_s: float | None = None,
        ceiling: int | None = None,
    ) -> tuple[int, bool]:
        """Add `delta` to the counter under `key`; return `(value, applied)`.

        A missing or expired key counts as 0. `ttl_s` applies only when
        this call creates the entry; a live counter keeps its expiry, so
        a TTL gives a fixed window. With a `ceiling`, a positive delta
        whose result would exceed it is refused: nothing changes, a
        missing key is not created, and the current value comes back
        with `applied=False`. A zero or negative delta always applies,
        even above the ceiling. A result outside the signed 64-bit range
        is a `ValueError`, checked before the ceiling; so is a value that
        is not a canonical counter. Neither changes anything.
        """

    async def close(self) -> None:
        """Release the backend; later calls raise `StateUnavailable`."""


#: Every state holder the gateway may keep in the store, and whether it
#: needs `cas` and `incr` to be atomic. Quality state only steers routing
#: and tolerates a lost update; money and privacy state does not.
HOLDERS: dict[str, bool] = {
    "cooldowns": False,
    "breakers": False,
    "sessions": False,
    "payment_budget": True,
    "comparison_budget": True,
    "quota": True,
    "sticky_floor": True,
}

#: The holders a non-atomic backend must never hold.
ATOMIC_HOLDERS = frozenset(name for name, needs in HOLDERS.items() if needs)


def check_holders(holders: Iterable[str], backend: str, atomic: bool) -> None:
    """Refuse a backend that cannot check and update atomically for the holders that need it.

    Parameters
    ----------
    holders : iterable of str
        The holders the configuration turns on, by name in `HOLDERS`.
    backend : str
        The backend's name, for the message.
    atomic : bool
        Whether the backend declares atomic `cas` and `incr`.

    Raises
    ------
    ConfigError
        If the backend is not atomic and a holder needs it to be.
        Falling back to read-then-write would let concurrent workers
        overspend or lower a class floor without any error.
    ValueError
        If a holder name is not in `HOLDERS`.
    """
    holders = list(holders)
    unknown = sorted(set(holders) - set(HOLDERS))
    if unknown:
        raise ValueError(f"unknown state holder(s): {', '.join(unknown)}")
    if atomic:
        return
    refused = sorted(set(holders) & ATOMIC_HOLDERS)
    if refused:
        raise ConfigError(
            f"state backend `{backend}` cannot check and update atomically, so it cannot "
            f"hold {', '.join(refused)}; use an atomic backend or turn those off"
        )
