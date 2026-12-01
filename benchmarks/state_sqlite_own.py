"""The `state_sqlite` benchmark's own connection, for the disk-sync comparison.

kit's store keeps SQLite's default `synchronous` and does not expose it;
this runs kit's statements for the calls the benchmark makes on a
connection the benchmark opens, at a level it chooses. Benchmark only.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path


class OwnKv:
    """kit's statements for the calls the mix makes, on a connection opened here.

    Same table, same SQL, same autocommit and `BEGIN IMMEDIATE`, so the
    only difference from kit's store is `PRAGMA synchronous`.
    """

    def __init__(self, path: Path, busy_timeout_ms: int, synchronous: str):
        from hop_top_kit import kv

        self._kv = kv
        self._conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        # Under sqlite3's own wait (5 s), as kit sets up; then the short one.
        self._conn.execute(f"PRAGMA synchronous={synchronous}")
        self._conn.execute("SELECT count(*) FROM kv").fetchone()
        self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")

    def _now_ms(self) -> int:
        return time.time_ns() // 1_000_000

    def _sql(self, sql: str, params: tuple) -> sqlite3.Cursor:
        try:
            return self._conn.execute(sql, params)
        except sqlite3.Error as err:
            raise self._kv.KvError(f"sqlite kv: {err}") from err

    def get(self, key: str) -> bytes | None:
        row = self._sql(
            "SELECT value FROM kv WHERE key = CAST(? AS TEXT) "
            "AND (expires_at IS NULL OR expires_at > ?)",
            (key.encode(), self._now_ms()),
        ).fetchone()
        return None if row is None else bytes(row[0])

    def put_with_ttl(self, key: str, value: bytes, ttl: float) -> None:
        self._sql(
            "INSERT OR REPLACE INTO kv (key, value, expires_at) VALUES (CAST(? AS TEXT), ?, ?)",
            (key.encode(), value, self._now_ms() + int(ttl * 1000)),
        )

    def compare_and_swap(self, key: str, expected, value: bytes, ttl) -> bool:
        k, now = key.encode(), self._now_ms()
        if expected is None:
            cur = self._sql(
                "INSERT INTO kv (key, value, expires_at) VALUES (CAST(? AS TEXT), ?, NULL) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "expires_at = excluded.expires_at "
                "WHERE kv.expires_at IS NOT NULL AND kv.expires_at <= ?",
                (k, value, now),
            )
        else:
            cur = self._sql(
                "UPDATE kv SET value = ?, expires_at = NULL WHERE key = CAST(? AS TEXT) "
                "AND value = ? AND (expires_at IS NULL OR expires_at > ?)",
                (value, k, expected, now),
            )
        return cur.rowcount > 0

    def increment(self, key: str, delta: int, ceiling: int, ttl) -> tuple[int, bool]:
        k = key.encode()
        self._sql("BEGIN IMMEDIATE", ())
        try:
            row = self._sql(
                "SELECT CAST(value AS BLOB), expires_at FROM kv WHERE key = CAST(? AS TEXT) "
                "AND (expires_at IS NULL OR expires_at > ?)",
                (k, self._now_ms()),
            ).fetchone()
            current, exp = (0, None) if row is None else (int(bytes(row[0])), row[1])
            result = current + delta
            applied = delta <= 0 or result <= ceiling
            if applied:
                self._sql(
                    "INSERT OR REPLACE INTO kv (key, value, expires_at) "
                    "VALUES (CAST(? AS TEXT), ?, ?)",
                    (k, str(result).encode(), exp),
                )
                self._sql("COMMIT", ())
            return (result if applied else current), applied
        finally:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")

    def close(self) -> None:
        self._conn.close()
