"""SQLite-backed counters and spend ledger shared across worker processes.

Every counter mutation (`usage`, `group_usage`, `spend_ledger`, and
`rate_window`) executes as a single atomic SQLite upsert in WAL mode so
multiple worker processes sharing one database file never lose counts or
over-admit RPM/TPM rate limits.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from routellm.config import ConfigError, private_file

__all__ = [
    "QuotaError",
    "QuotaStore",
    "SpendRow",
    "Usage",
    "period_end",
    "period_key",
]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage (
    principal TEXT NOT NULL,
    period TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    unpriced INTEGER NOT NULL DEFAULT 0,
    estimated INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (principal, period));
CREATE TABLE IF NOT EXISTS group_usage (
    group_name TEXT NOT NULL,
    period TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    unpriced INTEGER NOT NULL DEFAULT 0,
    estimated INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (group_name, period));
CREATE TABLE IF NOT EXISTS spend_ledger (
    period TEXT NOT NULL,
    principal TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT '',
    groups_csv TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT '',
    credential TEXT NOT NULL DEFAULT '',
    endpoint TEXT NOT NULL DEFAULT '',
    requests INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    unpriced INTEGER NOT NULL DEFAULT 0,
    estimated INTEGER NOT NULL DEFAULT 0,
    estimator TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (period, principal, provider, credential, endpoint));
CREATE TABLE IF NOT EXISTS rate_window (
    principal TEXT PRIMARY KEY,
    minute INTEGER NOT NULL,
    requests INTEGER NOT NULL,
    tokens INTEGER NOT NULL DEFAULT 0);
"""

_CHARGE_USER = """
INSERT INTO usage (
    principal, period, requests, tokens_in, tokens_out, cost_usd, unpriced, estimated
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (principal, period) DO UPDATE SET
    requests = requests + excluded.requests,
    tokens_in = tokens_in + excluded.tokens_in,
    tokens_out = tokens_out + excluded.tokens_out,
    cost_usd = cost_usd + excluded.cost_usd,
    unpriced = unpriced + excluded.unpriced,
    estimated = estimated + excluded.estimated
"""

_CHARGE_GROUP = """
INSERT INTO group_usage (
    group_name, period, requests, tokens_in, tokens_out, cost_usd, unpriced, estimated
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (group_name, period) DO UPDATE SET
    requests = requests + excluded.requests,
    tokens_in = tokens_in + excluded.tokens_in,
    tokens_out = tokens_out + excluded.tokens_out,
    cost_usd = cost_usd + excluded.cost_usd,
    unpriced = unpriced + excluded.unpriced,
    estimated = estimated + excluded.estimated
"""

_RECORD_SPEND = """
INSERT INTO spend_ledger (
    period, principal, kind, groups_csv, provider, credential, endpoint,
    requests, tokens_in, tokens_out, cost_usd, unpriced, estimated, estimator
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (period, principal, provider, credential, endpoint) DO UPDATE SET
    kind = CASE WHEN excluded.kind <> '' THEN excluded.kind ELSE kind END,
    groups_csv = CASE WHEN excluded.groups_csv <> '' THEN excluded.groups_csv ELSE groups_csv END,
    requests = requests + excluded.requests,
    tokens_in = tokens_in + excluded.tokens_in,
    tokens_out = tokens_out + excluded.tokens_out,
    cost_usd = cost_usd + excluded.cost_usd,
    unpriced = unpriced + excluded.unpriced,
    estimated = estimated + excluded.estimated,
    estimator = CASE
        WHEN excluded.estimator = '' THEN estimator
        WHEN estimator = '' THEN excluded.estimator
        WHEN instr(',' || estimator || ',', ',' || excluded.estimator || ',') > 0 THEN estimator
        ELSE estimator || ',' || excluded.estimator
    END
"""

# Atomic RPM + TPM gate in one statement: a new minute resets both counters;
# within the minute the row updates only while both RPM and TPM remain under
# their ceilings, so a refused request touches neither counter.
_ADMIT_RATE = """
INSERT INTO rate_window (principal, minute, requests, tokens)
VALUES (?, ?, 1, ?)
ON CONFLICT (principal) DO UPDATE SET
    requests = CASE WHEN minute = excluded.minute THEN requests + 1 ELSE 1 END,
    tokens = CASE
        WHEN minute = excluded.minute THEN tokens + excluded.tokens
        ELSE excluded.tokens
    END,
    minute = excluded.minute
WHERE minute <> excluded.minute
   OR (
       (? IS NULL OR requests < ?)
       AND (? IS NULL OR (tokens < ? AND tokens + excluded.tokens <= ?))
   )
RETURNING requests, tokens
"""

_RECONCILE_TOKENS = """
INSERT INTO rate_window (principal, minute, requests, tokens)
VALUES (?, ?, 0, MAX(0, ?))
ON CONFLICT (principal) DO UPDATE SET
    requests = CASE WHEN minute = excluded.minute THEN requests ELSE 0 END,
    tokens = CASE
        WHEN minute = excluded.minute THEN MAX(0, tokens + ?)
        ELSE MAX(0, ?)
    END,
    minute = excluded.minute
"""


class QuotaError(ConfigError):
    """The quota store cannot be opened safely; the message names the path."""


@dataclass(frozen=True)
class Usage:
    """Counters for one principal or group in one period.

    `cost_usd` sums the priced requests; `unpriced` counts the requests
    whose cost was unknown and so are not in it; `estimated` counts the
    requests whose tokens the gateway counted itself (they are in
    `cost_usd` and the token counts).
    """

    requests: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    unpriced: int = 0
    estimated: int = 0


@dataclass(frozen=True)
class SpendRow:
    """One aggregated row from `spend_ledger`."""

    period: str
    principal: str
    kind: str
    groups_csv: str
    provider: str
    credential: str
    endpoint: str
    requests: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    unpriced: int
    estimated: int = 0
    estimator: str = ""


def _utc(now: float) -> datetime:
    return datetime.fromtimestamp(now, UTC)


def period_key(period: str, now: float) -> str:
    """The counter key of the calendar `period` (`month` or `day`, UTC) holding `now`."""
    moment = _utc(now)
    return moment.strftime("%Y-%m") if period == "month" else moment.strftime("%Y-%m-%d")


def period_end(period: str, now: float) -> float:
    """When the calendar `period` holding `now` ends: the next one's start, UTC."""
    moment = _utc(now)
    if period == "day":
        start = moment.replace(hour=0, minute=0, second=0, microsecond=0)
        return start.timestamp() + 86400
    year, month = (moment.year + 1, 1) if moment.month == 12 else (moment.year, moment.month + 1)
    return datetime(year, month, 1, tzinfo=UTC).timestamp()


def _private(path: Path) -> None:
    """Create `path` 0600 in a 0700 directory; refuse a symlink or anything wider."""
    private_file(path, "quota", QuotaError)


class QuotaStore:
    """Concurrency-safe SQLite store shared by every worker process."""

    def __init__(self, path: str | os.PathLike[str]):
        raw = os.fspath(path)
        self.is_memory = raw == ":memory:"
        self.path = Path(":memory:") if self.is_memory else Path(raw)
        if not self.is_memory:
            _private(self.path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            ":memory:" if self.is_memory else self.path,
            timeout=30,
            isolation_level=None,
            check_same_thread=False,
        )
        with self._lock:
            if not self.is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.executescript(_SCHEMA)
            self._migrate_rate_window()
            self._migrate_estimates()

    def _migrate_rate_window(self) -> None:
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(rate_window)").fetchall()}
        if "tokens" not in cols:
            self._conn.execute(
                "ALTER TABLE rate_window ADD COLUMN tokens INTEGER NOT NULL DEFAULT 0"
            )

    def _migrate_estimates(self) -> None:
        """Add the estimate counters to a store written before they existed."""
        for table, column, ddl in (
            ("usage", "estimated", "INTEGER NOT NULL DEFAULT 0"),
            ("group_usage", "estimated", "INTEGER NOT NULL DEFAULT 0"),
            ("spend_ledger", "estimated", "INTEGER NOT NULL DEFAULT 0"),
            ("spend_ledger", "estimator", "TEXT NOT NULL DEFAULT ''"),
        ):
            cols = {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in cols:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def _run(self, sql: str, params: tuple) -> list[tuple]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def charge(
        self,
        principal: str,
        period: str,
        tokens_in: int | None,
        tokens_out: int | None,
        cost_usd: float | None,
        *,
        estimated: bool = False,
        requests: int = 1,
    ) -> None:
        """Add one answered request (`requests=0`: a correction) to `principal`'s counters."""
        unpriced = int(cost_usd is None)
        self._run(
            _CHARGE_USER,
            (
                principal,
                period,
                requests,
                tokens_in or 0,
                tokens_out or 0,
                cost_usd or 0.0,
                unpriced,
                int(estimated),
            ),
        )

    def charge_group(
        self,
        group_name: str,
        period: str,
        tokens_in: int | None,
        tokens_out: int | None,
        cost_usd: float | None,
        *,
        estimated: bool = False,
        requests: int = 1,
    ) -> None:
        """Add one answered request (`requests=0`: a correction) to `group_name`'s pool."""
        unpriced = int(cost_usd is None)
        self._run(
            _CHARGE_GROUP,
            (
                group_name,
                period,
                requests,
                tokens_in or 0,
                tokens_out or 0,
                cost_usd or 0.0,
                unpriced,
                int(estimated),
            ),
        )

    def record_spend(
        self,
        *,
        period: str,
        principal: str,
        kind: str = "",
        groups: Iterable[str] = (),
        provider: str = "",
        credential: str = "",
        endpoint: str = "",
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        cost_usd: float | None = None,
        estimator: str | None = None,
        requests: int = 1,
        estimated: bool | None = None,
    ) -> None:
        """Atomically upsert one completed call into `spend_ledger`.

        `estimator` is set when the gateway counted the tokens itself;
        `estimated` (default: whether `estimator` is set) says whether the
        call counts as estimated. A correction passes `requests=0` and
        `estimated=False`.
        """
        groups_csv = ",".join(sorted({g for g in groups if g}))
        unpriced = int(cost_usd is None)
        self._run(
            _RECORD_SPEND,
            (
                period,
                principal,
                kind or "",
                groups_csv,
                provider or "",
                credential or "",
                endpoint or "",
                requests,
                tokens_in or 0,
                tokens_out or 0,
                cost_usd or 0.0,
                unpriced,
                int(bool(estimator) if estimated is None else estimated),
                estimator or "",
            ),
        )

    def count_request(self, principal: str, minute: int, limit: int) -> bool:
        """Count one request into `principal`'s `minute`; False, counting nothing, at `limit`."""
        return self.admit_rate(principal, minute, rpm=limit) is None

    def admit_rate(
        self,
        principal: str,
        minute: int,
        *,
        rpm: int | None = None,
        tpm: int | None = None,
        estimated_tokens: int = 0,
    ) -> str | None:
        """Atomically check and consume RPM and TPM for `principal` in `minute`.

        Returns None when admitted, `"rpm"` when the request-per-minute limit
        was reached, or `"tpm"` when the token-per-minute limit was reached.
        """
        est = max(0, int(estimated_tokens))
        if tpm is not None and est > tpm:
            return "tpm"
        rows = self._run(
            _ADMIT_RATE,
            (principal, minute, est, rpm, rpm, tpm, tpm, tpm),
        )
        if rows:
            return None
        current = self._run(
            "SELECT requests, tokens FROM rate_window WHERE principal = ? AND minute = ?",
            (principal, minute),
        )
        if current and rpm is not None and current[0][0] >= rpm:
            return "rpm"
        if tpm is not None:
            return "tpm"
        return "rpm"

    def reconcile_tokens(
        self, principal: str, minute: int, delta: int, actual: int | None = None
    ) -> None:
        """Reconcile reserved tokens with actual usage in `rate_window`."""
        fresh = max(0, int(delta if actual is None else actual))
        if delta == 0 and fresh == 0:
            return
        self._run(_RECONCILE_TOKENS, (principal, minute, fresh, int(delta), fresh))

    def spent(self, principal: str, period: str) -> float:
        """The recorded cost of `principal` in `period`."""
        rows = self._run(
            "SELECT cost_usd FROM usage WHERE principal = ? AND period = ?", (principal, period)
        )
        return rows[0][0] if rows else 0.0

    def usage(self, principal: str, period: str) -> Usage:
        """Every counter of `principal` in `period`; zeros when it has none."""
        rows = self._run(
            "SELECT requests, tokens_in, tokens_out, cost_usd, unpriced, estimated FROM usage "
            "WHERE principal = ? AND period = ?",
            (principal, period),
        )
        return Usage(*rows[0]) if rows else Usage()

    def group_usage(self, group_name: str, period: str) -> Usage:
        """Every counter of `group_name` in `period`; zeros when it has none."""
        rows = self._run(
            "SELECT requests, tokens_in, tokens_out, cost_usd, unpriced, estimated "
            "FROM group_usage "
            "WHERE group_name = ? AND period = ?",
            (group_name, period),
        )
        return Usage(*rows[0]) if rows else Usage()

    def all_usage(self, period: str | None = None) -> list[tuple[str, str, Usage]]:
        """Return `(principal, period, Usage)` rows, optionally filtered by `period`."""
        if period is None:
            rows = self._run(
                "SELECT principal, period, requests, tokens_in, tokens_out, "
                "cost_usd, unpriced, estimated "
                "FROM usage ORDER BY period, principal",
                (),
            )
        else:
            rows = self._run(
                "SELECT principal, period, requests, tokens_in, tokens_out, "
                "cost_usd, unpriced, estimated "
                "FROM usage WHERE period = ? ORDER BY principal",
                (period,),
            )
        return [(r[0], r[1], Usage(*r[2:])) for r in rows]

    def all_group_usage(self, period: str | None = None) -> list[tuple[str, str, Usage]]:
        """Return `(group_name, period, Usage)` rows, optionally filtered by `period`."""
        if period is None:
            rows = self._run(
                "SELECT group_name, period, requests, tokens_in, tokens_out, "
                "cost_usd, unpriced, estimated "
                "FROM group_usage ORDER BY period, group_name",
                (),
            )
        else:
            rows = self._run(
                "SELECT group_name, period, requests, tokens_in, tokens_out, "
                "cost_usd, unpriced, estimated "
                "FROM group_usage WHERE period = ? ORDER BY group_name",
                (period,),
            )
        return [(r[0], r[1], Usage(*r[2:])) for r in rows]

    def spend_rows(
        self,
        *,
        period: str | None = None,
        principal: str | None = None,
        provider: str | None = None,
        credential: str | None = None,
    ) -> list[SpendRow]:
        """Return `SpendRow` entries filtered by any combination of dimensions."""
        clauses: list[str] = []
        params: list[str] = []
        for col, val in (
            ("period", period),
            ("principal", principal),
            ("provider", provider),
            ("credential", credential),
        ):
            if val is not None:
                clauses.append(f"{col} = ?")
                params.append(val)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT period, principal, kind, groups_csv, provider, credential, endpoint, "
            "requests, tokens_in, tokens_out, cost_usd, unpriced, estimated, estimator "
            f"FROM spend_ledger{where} ORDER BY period, principal, provider, credential, endpoint"
        )
        return [SpendRow(*row) for row in self._run(sql, tuple(params))]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
