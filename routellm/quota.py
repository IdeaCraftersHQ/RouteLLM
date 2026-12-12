"""Per-principal quotas: user/group pool budgets, RPM/TPM limits, and spend ledger.

Supports both legacy `policy.yaml` (`principals.<name>.limits`) and hierarchical
`access:` budgets (`usd`, `requests`, `tokens`, `period`, `final`) and rate
limits (`rpm`, `tpm`). Counters live in `QuotaStore` (`routellm.quota_store`).
"""

from __future__ import annotations

import logging
import math
import sqlite3
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel, ConfigDict

from routellm.config import ConfigError, path_resolver
from routellm.credentials import endpoint_credential_facts
from routellm.quota_store import (
    QuotaError,
    QuotaStore,
    SpendRow,
    Usage,
    period_end,
    period_key,
)

__all__ = [
    "Quota",
    "QuotaConfig",
    "QuotaError",
    "QuotaRefusal",
    "QuotaStore",
    "SpendRow",
    "Usage",
    "build_quota",
    "compare_usage",
    "period_end",
    "period_key",
]

logger = logging.getLogger(__name__)


class QuotaConfig(BaseModel):
    """The `quota:` section: `path` is the SQLite file the counters live in."""

    model_config = ConfigDict(extra="forbid")

    path: str | None = None


@dataclass(frozen=True)
class QuotaRefusal:
    """Why a request was refused, its status, and whole seconds until a retry may pass."""

    reason: str
    retry_after: int | None
    message: str
    status: int = 429


def _budget_exhausted(spec: Any, usage: Usage) -> str | None:
    """Return a human refusal message when `usage` has reached `spec`, else None."""
    if spec.usd is not None and usage.cost_usd >= spec.usd:
        return f"Budget of {spec.usd:.2f} USD per {spec.period} reached"
    if spec.usd is not None and spec.requests is None and usage.unpriced > 0:
        return (
            f"Budget of {spec.usd:.2f} USD per {spec.period} cannot count "
            f"{usage.unpriced} unpriced requests; set `requests` on the budget"
        )
    if spec.requests is not None and usage.requests >= spec.requests:
        return f"Budget of {spec.requests} requests per {spec.period} reached"
    if spec.tokens is not None and (usage.tokens_in + usage.tokens_out) >= spec.tokens:
        return f"Budget of {spec.tokens} tokens per {spec.period} reached"
    return None


def _principal_parts(
    principal: Any | None,
    groups: Iterable[str] | None = None,
    kind: str | None = None,
) -> tuple[str | None, tuple[str, ...], str]:
    if principal is None:
        return None, tuple(groups or ()), kind or ""
    if isinstance(principal, str):
        return principal, tuple(groups or ()), kind or ""
    name = getattr(principal, "principal", None)
    eff_groups = tuple(groups if groups is not None else getattr(principal, "groups", ()) or ())
    eff_kind = kind if kind is not None else (getattr(principal, "kind", None) or "")
    return name, eff_groups, eff_kind


def _access_has_limits(access_config: Any) -> bool:
    layers = [
        access_config.default,
        access_config.fallback,
        *access_config.groups.values(),
        *access_config.users.values(),
        *access_config.services.values(),
    ]
    return any(
        layer is not None and (layer.budget is not None or layer.rate_limit is not None)
        for layer in layers
    )


def _endpoint_facts(endpoints: Any, endpoint_name: str | None) -> tuple[str, str]:
    if endpoints is None or not endpoint_name or endpoint_name not in endpoints.names():
        return "", ""
    facts = endpoint_credential_facts(endpoints.get(endpoint_name), None)
    return facts.provider or "", facts.credential or ""


class _Charging:
    """A ledger that also charges the quota, with the numbers the ledger gets."""

    def __init__(
        self,
        ledger: Any,
        quota: Quota,
        *,
        principal_obj: Any = None,
        resolved_access: Any = None,
        reserved_tokens: int = 0,
        admit_minute: int | None = None,
        endpoints: Any = None,
    ):
        self._ledger = ledger
        self._quota = quota
        self._principal_obj = principal_obj
        self._resolved_access = resolved_access
        self._reserved_tokens = reserved_tokens
        self._admit_minute = admit_minute
        self._endpoints = endpoints

    def record(self, principal, endpoint, tokens_in, tokens_out, cost_usd) -> None:
        self.record_with_facts(principal, endpoint, tokens_in, tokens_out, cost_usd)

    def record_with_facts(
        self,
        principal,
        endpoint,
        tokens_in,
        tokens_out,
        cost_usd,
        *,
        provider: str | None = None,
        credential: str | None = None,
        estimator: str | None = None,
    ) -> None:
        extra = {"estimator": estimator} if estimator else {}
        self._ledger.record(principal, endpoint, tokens_in, tokens_out, cost_usd, **extra)
        if not provider and not credential:
            provider, credential = _endpoint_facts(self._endpoints, endpoint)
        who = self._principal_obj if self._principal_obj is not None else principal
        at = self._quota.clock()
        self._quota.charge(
            who,
            tokens_in,
            tokens_out,
            cost_usd,
            endpoint=endpoint,
            provider=provider,
            credential=credential,
            estimator=estimator,
            resolved_access=self._resolved_access,
            reserved_tokens=self._reserved_tokens,
            admit_minute=self._admit_minute,
            at=at,
        )
        return at

    def record_correction(
        self,
        principal,
        endpoint,
        tokens_in,
        cost_usd,
        *,
        estimator: str,
        provider: str | None = None,
        credential: str | None = None,
        at: float | None = None,
    ) -> None:
        """Adjust an estimate recorded at `at`: the same pools and periods, no request."""
        self._ledger.record_correction(
            principal, endpoint, tokens_in, cost_usd, estimator=estimator
        )
        if not provider and not credential:
            provider, credential = _endpoint_facts(self._endpoints, endpoint)
        who = self._principal_obj if self._principal_obj is not None else principal
        self._quota.charge(
            who,
            tokens_in,
            0,
            cost_usd,
            endpoint=endpoint,
            provider=provider,
            credential=credential,
            estimator=estimator,
            resolved_access=self._resolved_access,
            at=at,
            correction=True,
        )

    def snapshot(self):
        return self._ledger.snapshot()


class Quota:
    """Budgets and rate limits enforced against one `QuotaStore`.

    `clock` returns epoch seconds; tests replace it.
    """

    def __init__(
        self,
        store: QuotaStore,
        limits: Mapping[str, Any],
        clock: Callable[[], float] = time.time,
        *,
        access: Any = None,
        track_spend: bool = False,
    ):
        self.store = store
        self.limits = dict(limits)
        self.clock = clock
        self.access = access
        self.track_spend = bool(track_spend or access is not None)

    def _resolve_access(self, principal: Any | None, resolved_access: Any | None) -> Any | None:
        if resolved_access is not None:
            return resolved_access
        if self.access is not None and principal is not None:
            if isinstance(principal, str):
                stub = SimpleNamespace(principal=principal, groups=(), kind=None)
                return self.access.resolve(stub)
            return self.access.resolve(principal)
        return None

    def admit(
        self,
        principal: Any | None,
        *,
        resolved_access: Any | None = None,
        estimated_tokens: int = 0,
    ) -> QuotaRefusal | None:
        """None when `principal` may send one more request now, which is then counted.

        A store that cannot be read refuses the request (503): a limit
        that cannot be checked is not waived.
        """
        principal_name, _, _ = _principal_parts(principal)
        limits = self.limits.get(principal_name) if principal_name is not None else None
        resolved = self._resolve_access(principal, resolved_access)
        if limits is None and resolved is None:
            return None
        if principal_name is None:
            return None
        try:
            return self._admit(principal_name, limits, resolved, estimated_tokens, self.clock())
        except sqlite3.Error as exc:
            logger.error("quota store unavailable for %s: %s", principal_name, exc)
            return QuotaRefusal("quota:unavailable", None, "Quota store unavailable", 503)

    def _admit(
        self,
        principal: str,
        limits: Any | None,
        resolved: Any | None,
        estimated_tokens: int,
        now: float,
    ) -> QuotaRefusal | None:
        # 1. Legacy policy.principals.<p>.limits budget.
        if limits is not None and limits.budget_usd is not None:
            period = limits.budget_period
            if self.store.spent(principal, period_key(period, now)) >= limits.budget_usd:
                return QuotaRefusal(
                    "quota:budget",
                    max(1, math.ceil(period_end(period, now) - now)),
                    f"Budget of {limits.budget_usd:.2f} USD per {period} reached",
                )

        # 2. Hierarchical access budgets: final group pools -> own budget -> non-final group pools.
        if resolved is not None:
            refusal = self._check_access_budgets(principal, resolved, now)
            if refusal is not None:
                return refusal

        # 3. Rate limits (RPM + TPM), enforced atomically in one SQLite upsert.
        legacy_rpm = limits.requests_per_minute if limits is not None else None
        rl = resolved.rate_limit if resolved is not None else None
        access_rpm = rl.rpm if rl is not None else None
        rpm_candidates = [v for v in (legacy_rpm, access_rpm) if v is not None]
        rpm = min(rpm_candidates) if rpm_candidates else None
        tpm = rl.tpm if rl is not None else None

        if rpm is not None or tpm is not None:
            exceeded = self.store.admit_rate(
                principal, int(now // 60), rpm=rpm, tpm=tpm, estimated_tokens=estimated_tokens
            )
            if exceeded == "rpm":
                return QuotaRefusal(
                    "quota:rate",
                    max(1, math.ceil(60 - now % 60)),
                    f"Rate limit of {rpm} requests per minute reached",
                )
            if exceeded == "tpm":
                return QuotaRefusal(
                    "quota:rate",
                    max(1, math.ceil(60 - now % 60)),
                    f"Rate limit of {tpm} tokens per minute reached",
                )
        return None

    def _check_access_budgets(
        self, principal: str, resolved: Any, now: float
    ) -> QuotaRefusal | None:
        # Final group pools block immediately once exhausted, regardless of own budget.
        for g_name, spec in resolved.group_budgets:
            if not spec.final:
                continue
            usage = self.store.group_usage(g_name, period_key(spec.period, now))
            msg = _budget_exhausted(spec, usage)
            if msg is not None:
                return QuotaRefusal(
                    "quota:group_budget",
                    max(1, math.ceil(period_end(spec.period, now) - now)),
                    msg,
                )

        # Own budget: non-final exhausted group pools spill over to own budget.
        own = resolved.own_budget
        if own is not None:
            usage = self.store.usage(principal, period_key(own.period, now))
            msg = _budget_exhausted(own, usage)
            if msg is not None:
                return QuotaRefusal(
                    "quota:budget",
                    max(1, math.ceil(period_end(own.period, now) - now)),
                    msg,
                )
            return None

        # No own budget: block if every non-final group pool the caller belongs to is exhausted.
        non_final = [(g, spec) for g, spec in resolved.group_budgets if not spec.final]
        if not non_final:
            return None
        exhausted: list[tuple[int, str]] = []
        for g_name, spec in non_final:
            usage = self.store.group_usage(g_name, period_key(spec.period, now))
            msg = _budget_exhausted(spec, usage)
            if msg is None:
                return None
            exhausted.append((max(1, math.ceil(period_end(spec.period, now) - now)), msg))
        retry_after, msg = min(exhausted, key=lambda item: item[0])
        return QuotaRefusal("quota:group_budget", retry_after, msg)

    def charge(
        self,
        principal: Any | None,
        tokens_in: int | None,
        tokens_out: int | None,
        cost_usd: float | None,
        *,
        endpoint: str | None = None,
        provider: str | None = None,
        credential: str | None = None,
        groups: Iterable[str] | None = None,
        kind: str | None = None,
        resolved_access: Any | None = None,
        reserved_tokens: int = 0,
        admit_minute: int | None = None,
        record_spend: bool = True,
        estimator: str | None = None,
        at: float | None = None,
        correction: bool = False,
    ) -> None:
        """Record one answered request against user, group pools, spend ledger, and TPM.

        `estimator` is set when the gateway counted the tokens itself
        because the upstream reported none; the counters and the ledger
        row note it.

        `at` pins the instant that picks each budget period (a correction
        lands in the period of the entry it adjusts). `correction` adds
        the deltas only: no request, not counted estimated, no TPM
        reconcile.

        A store failure is logged, never raised: the answer has already
        been produced and is not withheld for it.
        """
        principal_name, caller_groups, caller_kind = _principal_parts(principal, groups, kind)
        if principal_name is None:
            return
        limits = self.limits.get(principal_name)
        resolved = self._resolve_access(principal, resolved_access)
        if limits is None and resolved is None and not self.track_spend:
            return

        now = self.clock() if at is None else at
        user_periods: set[str] = set()
        if limits is not None:
            user_periods.add(limits.budget_period)
        if resolved is not None and resolved.own_budget is not None:
            user_periods.add(resolved.own_budget.period)
        if self.track_spend and not user_periods:
            user_periods.add("month")

        group_periods: dict[str, set[str]] = {}
        if resolved is not None:
            for g_name, spec in resolved.group_budgets:
                group_periods.setdefault(g_name, set()).add(spec.period)
        if self.track_spend:
            for g_name in caller_groups:
                group_periods.setdefault(g_name, set()).add("month")

        try:
            for p_name in sorted(user_periods):
                self.store.charge(
                    principal_name,
                    period_key(p_name, now),
                    tokens_in,
                    tokens_out,
                    cost_usd,
                    estimated=bool(estimator) and not correction,
                    requests=0 if correction else 1,
                )
            for g_name, periods in group_periods.items():
                for p_name in sorted(periods):
                    self.store.charge_group(
                        g_name,
                        period_key(p_name, now),
                        tokens_in,
                        tokens_out,
                        cost_usd,
                        estimated=bool(estimator) and not correction,
                        requests=0 if correction else 1,
                    )
            if record_spend and (self.track_spend or resolved is not None):
                self.store.record_spend(
                    period=period_key("month", now),
                    principal=principal_name,
                    kind=caller_kind,
                    groups=caller_groups,
                    provider=provider or "",
                    credential=credential or "",
                    endpoint=endpoint or "",
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=cost_usd,
                    estimator=estimator,
                    requests=0 if correction else 1,
                    estimated=bool(estimator) and not correction,
                )
            rl = resolved.rate_limit if resolved is not None else None
            if rl is not None and rl.tpm is not None and not correction:
                actual = (tokens_in or 0) + (tokens_out or 0)
                now_minute = int(now // 60)
                if admit_minute is not None and admit_minute == now_minute:
                    delta = actual - max(0, int(reserved_tokens))
                    self.store.reconcile_tokens(principal_name, now_minute, delta, actual)
                elif actual > 0:
                    self.store.reconcile_tokens(principal_name, now_minute, actual, actual)
        except sqlite3.Error as exc:
            logger.error("quota charge for %s not recorded: %s", principal_name, exc)

    def charging(
        self,
        ledger: Any,
        *,
        principal_obj: Any = None,
        resolved_access: Any = None,
        reserved_tokens: int = 0,
        admit_minute: int | None = None,
        endpoints: Any = None,
    ) -> _Charging:
        """`ledger`, also charging this quota on every `record`."""
        return _Charging(
            ledger,
            self,
            principal_obj=principal_obj,
            resolved_access=resolved_access,
            reserved_tokens=reserved_tokens,
            admit_minute=admit_minute,
            endpoints=endpoints,
        )

    def close(self) -> None:
        self.store.close()


def compare_usage(body: Mapping[str, Any]) -> tuple[int, int, float | None]:
    """`(tokens_in, tokens_out, cost_usd)` of a `/v1/compare` answer, summed over its models."""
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
    config: QuotaConfig,
    policy: Any,
    config_path: str | None = None,
    resolve_path=None,
    *,
    access: Any = None,
    workers: int = 1,
) -> Quota | None:
    """Return the quota store asked for by policy `limits` and/or `access:`.

    Raises
    ------
    ConfigError
        If a policy principal has `limits` without `quota.path`, if `access:`
        defines budgets/rate limits under `--workers > 1` without `quota.path`,
        or if the store cannot be opened safely.
    """
    principals = getattr(policy, "principals", None) or {}
    limits = {name: spec.limits for name, spec in principals.items() if spec.limits is not None}

    if limits and not config.path:
        named = ", ".join(f"principals.{name}.limits" for name in limits)
        raise ConfigError(
            f"policy {policy.source}: {named} set but the server config has no "
            "`quota.path`; set quota.path to the file the counters are kept in"
        )

    if access is not None:
        has_access_limits = _access_has_limits(access.config)
        if config.path:
            path = path_resolver(config_path, resolve_path)("quota.path", config.path)
            return Quota(QuotaStore(path), limits, access=access, track_spend=True)
        if has_access_limits:
            if workers > 1:
                raise ConfigError(
                    "access: defines budgets or rate limits with multiple workers "
                    "(`--workers > 1`), which requires `quota.path` to share counters "
                    "across worker processes"
                )
            return Quota(QuotaStore(":memory:"), limits, access=access, track_spend=True)
        return None

    if not limits:
        return None
    path = path_resolver(config_path, resolve_path)("quota.path", config.path)
    return Quota(QuotaStore(path), limits)
