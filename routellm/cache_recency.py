"""Recency of cache hits, recorded in memory and written in batches.

A hit counts as a use for least-recently-used eviction. Writing that use
at once would take SQLite's write lock on every hit, and a hit would
then wait behind any other process's write. Instead each process keeps
the keys it has served since its last flush, in hit order, and writes
them later in short transactions:

- on a timer (`FLUSH_INTERVAL`), run by the server's cache sweeper task
  in a worker thread;
- inside the next write the process makes anyway (`Cache.put`), before
  it evicts, so this process never evicts an entry it has just served
  as if it were cold;
- early, in a background thread, when the pending set reaches half its
  bound;
- at shutdown.

A key hit several times before a flush is written once, with its latest
place in the order. The pending set holds at most `MAX_PENDING` keys;
past that the oldest pending use is dropped, as a failed write would
drop it, and a hit never waits. A flush updates rows by key and never
inserts, so a use of an entry deleted since (evicted, expired,
invalidated) changes nothing.
"""

import logging
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from routellm import cache_store

logger = logging.getLogger(__name__)

#: Seconds between two timed flushes of one process. Another process may
#: evict an entry served here up to about this long after the hit.
FLUSH_INTERVAL = 1.0
#: Keys written per transaction of a flush.
FLUSH_BATCH = 100
#: Distinct keys pending at most; an early flush starts at half of it.
MAX_PENDING = 4096


class Pending:
    """Keys served since the last flush, oldest use first; thread-safe.

    Parameters
    ----------
    limit : int, optional
        Distinct keys held at most; `MAX_PENDING` when None, read at
        each call so a test can lower it.
    """

    def __init__(self, limit: int | None = None):
        self._keys: dict[str, None] = {}
        self._lock = threading.Lock()
        self._limit = limit
        self._early = False
        #: Uses dropped because the set was full.
        self.dropped = 0

    @property
    def limit(self) -> int:
        return self._limit if self._limit is not None else MAX_PENDING

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key: str) -> bool:
        return key in self._keys

    def record(self, key: str) -> bool:
        """Note a use of `key`; True when the caller should start an early flush.

        Never blocks on anything but this set's own lock.
        """
        with self._lock:
            self._keys.pop(key, None)
            self._keys[key] = None
            self._trim()
            if not self._early and len(self._keys) >= max(1, self.limit // 2):
                self._early = True
                return True
            return False

    def take(self, limit: int) -> list[str]:
        """Remove and return up to `limit` keys, oldest use first."""
        with self._lock:
            keys = []
            for key in self._keys:
                if len(keys) >= limit:
                    break
                keys.append(key)
            for key in keys:
                del self._keys[key]
            return keys

    def give_back(self, keys: Iterable[str]) -> None:
        """Return keys a failed flush took; they are older than any held now."""
        with self._lock:
            merged = {key: None for key in keys if key not in self._keys}
            merged.update(self._keys)
            self._keys = merged
            self._trim()

    def early_done(self) -> None:
        """Allow the next early flush."""
        with self._lock:
            self._early = False

    def _trim(self) -> None:
        while len(self._keys) > self.limit:
            del self._keys[next(iter(self._keys))]
            self.dropped += 1


def apply(conn: sqlite3.Connection, keys: list[str]) -> None:
    """Give `keys`, in order, the next clock values; inside an open write.

    Rows that no longer exist are left alone: an update never inserts.
    """
    if not keys:
        return
    base = conn.execute(cache_store.CLOCK_SQL).fetchone()[0]
    conn.execute(cache_store.ADVANCE_SQL, (len(keys),))
    conn.executemany(cache_store.USED_SQL, [(base + i + 1, key) for i, key in enumerate(keys)])


def flush(conn: sqlite3.Connection, pending: Pending) -> int:
    """Write what `pending` holds, `FLUSH_BATCH` keys per transaction.

    Returns the number of keys written. Takes no lock when nothing is
    pending. Writes at most what was pending when it started (plus
    rounding to a batch), so a steady stream of hits cannot keep it
    going. On error the batch in hand goes back to `pending` and the
    error is raised; the next flush retries it.
    """
    budget = len(pending)
    written = 0
    while written < budget:
        keys: list[str] = []
        try:
            with cache_store.write(conn):
                # Taken once the lock is held: hits made while waiting
                # for it go in this batch too.
                keys = pending.take(FLUSH_BATCH)
                apply(conn, keys)
        except BaseException:
            pending.give_back(keys)
            raise
        if not keys:
            break
        written += len(keys)
    return written


@contextmanager
def write_with(conn: sqlite3.Connection, pending: Pending) -> Iterator[sqlite3.Connection]:
    """`cache_store.write` that first writes every use `pending` holds.

    For a write the process makes anyway: its evictions then see this
    process's hits. On error the uses go back to `pending`.
    """
    keys: list[str] = []
    try:
        with cache_store.write(conn):
            keys = pending.take(pending.limit)
            apply(conn, keys)
            yield conn
    except BaseException:
        pending.give_back(keys)
        raise


def flush_soon(cache) -> None:
    """Run `cache.flush_recency()` in a background thread; nobody waits for it.

    For a pending set filling faster than the timer drains it. The next
    early flush is allowed once this one ends, whether it wrote or failed.
    """

    def run():
        try:
            cache.flush_recency()
        except Exception as exc:
            logger.warning("cache recency flush failed: %s: %s", type(exc).__name__, exc)
        finally:
            cache.recency.early_done()

    threading.Thread(target=run, name="cache-recency-flush", daemon=True).start()
