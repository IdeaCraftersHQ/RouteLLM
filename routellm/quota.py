"""Per-principal quotas: a request rate and a spend budget that survive a restart.

The limits live on the principal in the policy file
(`principals.<name>.limits`); the counters live in a SQLite file named
by the server config's `quota: {path: ...}`. With no principal carrying
`limits` no store is opened and nothing here runs.

Admission (`Quota.admit`) happens before routing: a request is refused
when the principal's recorded cost for the current period has reached
`budget_usd`, or when it would be one too many in the current minute.
Charging (`Quota.charge`) happens where the request's cost is recorded
on the app's ledger, with the same numbers. Cost is known only once the
answer is, so requests already in flight when the budget is crossed
still complete and are charged: the overshoot is their own cost.

Every update is one SQL statement, an upsert keyed by principal and
period (or principal, for the minute window), so several worker
processes sharing the file never lose a count. Periods are calendar
months or days in UTC.
"""

from __future__ import annotations

import logging
import math
import os
import sqlite3
import stat
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from routellm.config import ConfigError, path_resolver

__all__ = [
    "Quota",
    "QuotaConfig",
    "QuotaError",
    "QuotaRefusal",
    "QuotaStore",
    "Usage",
    "build_quota",
    "compare_usage",
    "period_end",
    "period_key",
]

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage (
    principal TEXT NOT NULL,
    period TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    unpriced INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (principal, period));
CREATE TABLE IF NOT EXISTS rate_window (
    principal TEXT PRIMARY KEY,
    minute INTEGER NOT NULL,
    requests INTEGER NOT NULL);
"""

_CHARGE = """
INSERT INTO usage (principal, period, requests, tokens_in, tokens_out, cost_usd, unpriced)
VALUES (?, ?, 1, ?, ?, ?, ?)
ON CONFLICT (principal, period) DO UPDATE SET
    requests = requests + 1,
    tokens_in = tokens_in + excluded.tokens_in,
    tokens_out = tokens_out + excluded.tokens_out,
    cost_usd = cost_usd + excluded.cost_usd,
    unpriced = unpriced + excluded.unpriced
"""

# A new minute restarts the count at 1; within the minute the row is only
# updated while under the limit, so a refused request returns no row and
# counts nothing.
_COUNT = """
INSERT INTO rate_window (principal, minute, requests) VALUES (?, ?, 1)
ON CONFLICT (principal) DO UPDATE SET
    requests = CASE WHEN minute = excluded.minute THEN requests + 1 ELSE 1 END,
    minute = excluded.minute
WHERE minute <> excluded.minute OR requests < ?
RETURNING requests
"""


class QuotaError(ConfigError):
    """The quota store cannot be opened safely; the message names the path."""


class QuotaConfig(BaseModel):
    """The `quota:` section: `path` is the SQLite file the counters live in."""

    model_config = ConfigDict(extra="forbid")

    path: str | None = None


@dataclass(frozen=True)
class Usage:
    """One principal's counters for one period.

    `cost_usd` sums the priced requests; `unpriced` counts the requests
    whose cost was unknown and so are not in it.
    """

    requests: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    unpriced: int = 0


@dataclass(frozen=True)
class QuotaRefusal:
    """Why a request was refused, its status, and whole seconds until a retry may pass."""

    reason: str
    retry_after: int | None
    message: str
    status: int = 429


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
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise QuotaError(f"quota dir {path.parent}: {exc.strerror or exc}") from None
    if stat.S_IMODE(os.stat(path.parent).st_mode) & 0o077:
        raise QuotaError(f"quota dir {path.parent} must be 0700, it is wider")
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise QuotaError(f"quota file {path}: {exc.strerror or exc}") from None
    try:
        st = os.fstat(fd)
    finally:
        os.close(fd)
    if not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) & 0o077:
        raise QuotaError(f"quota file {path} must be a regular file, 0600")


class QuotaStore:
    """The counters, in a SQLite file shared by every worker process."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        _private(self.path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self.path, timeout=30, isolation_level=None, check_same_thread=False
        )
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)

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
    ) -> None:
        """Add one answered request to `principal`'s counters for `period`."""
        unpriced = int(cost_usd is None)
        self._run(
            _CHARGE,
            (principal, period, tokens_in or 0, tokens_out or 0, cost_usd or 0.0, unpriced),
        )

    def count_request(self, principal: str, minute: int, limit: int) -> bool:
        """Count one request into `principal`'s `minute`; False, counting nothing, at `limit`."""
        return bool(self._run(_COUNT, (principal, minute, limit)))

    def spent(self, principal: str, period: str) -> float:
        """The recorded cost of `principal` in `period`."""
        rows = self._run(
            "SELECT cost_usd FROM usage WHERE principal = ? AND period = ?", (principal, period)
        )
        return rows[0][0] if rows else 0.0

    def usage(self, principal: str, period: str) -> Usage:
        """Every counter of `principal` in `period`; zeros when it has none."""
        rows = self._run(
            "SELECT requests, tokens_in, tokens_out, cost_usd, unpriced FROM usage "
            "WHERE principal = ? AND period = ?",
            (principal, period),
        )
        return Usage(*rows[0]) if rows else Usage()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class _Charging:
    """A ledger that also charges the quota, with the numbers the ledger gets."""

    def __init__(self, ledger: Any, quota: Quota):
        self._ledger = ledger
        self._quota = quota

    def record(self, principal, endpoint, tokens_in, tokens_out, cost_usd) -> None:
        self._ledger.record(principal, endpoint, tokens_in, tokens_out, cost_usd)
        self._quota.charge(principal, tokens_in, tokens_out, cost_usd)

    def snapshot(self):
        return self._ledger.snapshot()


class Quota:
    """The limits of every limited principal, enforced against one store.

    `clock` returns epoch seconds; tests replace it.
    """

    def __init__(
        self,
        store: QuotaStore,
        limits: Mapping[str, Any],
        clock: Callable[[], float] = time.time,
    ):
        self.store = store
        self.limits = dict(limits)
        self.clock = clock

    def admit(self, principal: str | None) -> QuotaRefusal | None:
        """None when `principal` may send one more request now, which is then counted.

        A store that cannot be read refuses the request (503): a limit
        that cannot be checked is not waived.
        """
        limits = self.limits.get(principal) if principal is not None else None
        if limits is None:
            return None
        try:
            return self._admit(principal, limits, self.clock())
        except sqlite3.Error as exc:
            logger.error("quota store unavailable for %s: %s", principal, exc)
            return QuotaRefusal("quota:unavailable", None, "Quota store unavailable", 503)

    def _admit(self, principal: str, limits: Any, now: float) -> QuotaRefusal | None:
        if limits.budget_usd is not None:
            period = limits.budget_period
            if self.store.spent(principal, period_key(period, now)) >= limits.budget_usd:
                return QuotaRefusal(
                    "quota:budget",
                    max(1, math.ceil(period_end(period, now) - now)),
                    f"Budget of {limits.budget_usd:.2f} USD per {period} reached",
                )
        rpm = limits.requests_per_minute
        if rpm is not None and not self.store.count_request(principal, int(now // 60), rpm):
            return QuotaRefusal(
                "quota:rate",
                max(1, math.ceil(60 - now % 60)),
                f"Rate limit of {rpm} requests per minute reached",
            )
        return None

    def charge(
        self,
        principal: str | None,
        tokens_in: int | None,
        tokens_out: int | None,
        cost_usd: float | None,
    ) -> None:
        """Record one answered request against `principal`'s current period.

        A store failure is logged, never raised: the answer has already
        been produced and is not withheld for it.
        """
        limits = self.limits.get(principal) if principal is not None else None
        if limits is None:
            return
        period = period_key(limits.budget_period, self.clock())
        try:
            self.store.charge(principal, period, tokens_in, tokens_out, cost_usd)
        except sqlite3.Error as exc:
            logger.error("quota charge for %s not recorded: %s", principal, exc)

    def charging(self, ledger: Any) -> _Charging:
        """`ledger`, also charging this quota on every `record`."""
        return _Charging(ledger, self)

    def close(self) -> None:
        self.store.close()


def compare_usage(body: Mapping[str, Any]) -> tuple[int, int, float | None]:
    """`(tokens_in, tokens_out, cost_usd)` of a `/v1/compare` answer, summed over its models.

    The cost is what the comparison itself priced; None when no model's
    cost is known. A model whose cost is unknown adds its tokens only.
    """
    tokens_in = tokens_out = 0
    costs = []
    for result in body.get("results") or ():
        metrics = result.get("metrics") or {}
        tokens_in += metrics.get("prompt_tokens") or 0
        tokens_out += metrics.get("completion_tokens") or 0
        if metrics.get("cost_usd") is not None:
            costs.append(metrics["cost_usd"])
    return tokens_in, tokens_out, (sum(costs) if costs else None)


def build_quota(
    config: QuotaConfig, policy: Any, config_path: str | None = None, resolve_path=None
) -> Quota | None:
    """Return the quota the policy's `limits` ask for; None (no store opened) when none do.

    Raises
    ------
    ConfigError
        If a principal has `limits` and `quota.path` is not set, or the
        store cannot be opened safely.
    """
    principals = getattr(policy, "principals", None) or {}
    limits = {name: spec.limits for name, spec in principals.items() if spec.limits is not None}
    if not limits:
        return None
    if not config.path:
        named = ", ".join(f"principals.{name}.limits" for name in limits)
        raise ConfigError(
            f"policy {policy.source}: {named} set but the server config has no "
            "`quota.path`; set quota.path to the file the counters are kept in"
        )
    path = path_resolver(config_path, resolve_path)("quota.path", config.path)
    return Quota(QuotaStore(path), limits)
