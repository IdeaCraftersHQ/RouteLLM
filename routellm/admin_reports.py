"""Spend and budget report aggregation and table/JSON formatting for `routellm.admin`."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from routellm.access import AccessResolver
from routellm.access_config import BudgetSpec
from routellm.policy import Policy
from routellm.quota_store import QuotaStore, SpendRow, Usage

__all__ = ["build_report", "format_report_table", "format_table", "parse_period"]

_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_period(raw: str | None) -> tuple[str, str]:
    """Validate `--period` (`YYYY-MM` or `YYYY-MM-DD`); defaults to current UTC month."""
    if raw is None:
        return datetime.now(UTC).strftime("%Y-%m"), "month"
    value = raw.strip()
    for pattern, fmt, gran in ((_MONTH_RE, "%Y-%m", "month"), (_DAY_RE, "%Y-%m-%d", "day")):
        if pattern.match(value):
            try:
                datetime.strptime(value, fmt)
            except ValueError as exc:
                raise ValueError(f"invalid --period {raw!r}: {exc}") from None
            return value, gran
    raise ValueError(f"invalid --period {raw!r}; expected YYYY-MM or YYYY-MM-DD")


def _split_groups(groups_csv: str) -> tuple[str, ...]:
    return tuple(g for g in groups_csv.split(",") if g) if groups_csv else ()


def _round_usd(value: float) -> float:
    return round(float(value), 6)


def _utilization_fields(
    usage: Usage,
    budget_usd: float | None,
    budget_requests: int | None,
    budget_tokens: int | None,
) -> dict[str, Any]:
    total_tokens = usage.tokens_in + usage.tokens_out
    rem_usd = _round_usd(max(0.0, budget_usd - usage.cost_usd)) if budget_usd is not None else None
    pct_usd = (
        (round((usage.cost_usd / budget_usd) * 100.0, 2) if budget_usd > 0 else 100.0)
        if budget_usd is not None
        else None
    )
    rem_req = max(0, budget_requests - usage.requests) if budget_requests is not None else None
    pct_req = (
        round((usage.requests / budget_requests) * 100.0, 2)
        if budget_requests is not None
        else None
    )
    rem_tok = max(0, budget_tokens - total_tokens) if budget_tokens is not None else None
    pct_tok = (
        round((total_tokens / budget_tokens) * 100.0, 2) if budget_tokens is not None else None
    )
    return {
        "budget_usd": _round_usd(budget_usd) if budget_usd is not None else None,
        "budget_requests": budget_requests,
        "budget_tokens": budget_tokens,
        "remaining_usd": rem_usd,
        "pct_usd": pct_usd,
        "remaining_requests": rem_req,
        "pct_requests": pct_req,
        "remaining_tokens": rem_tok,
        "pct_tokens": pct_tok,
    }


def _principal_budget(
    principal: str,
    granularity: str,
    access: AccessResolver | None,
    policy: Policy | None,
    groups: tuple[str, ...],
    kind_hint: str | None,
) -> tuple[float | None, int | None, int | None]:
    b_usd: float | None = None
    b_req: int | None = None
    b_tok: int | None = None
    if access is not None:
        if principal in access.config.services:
            kind: str | None = "service"
        elif principal in access.config.users:
            kind = "user"
        else:
            kind = kind_hint or None
        own = access.resolve(
            SimpleNamespace(principal=principal, kind=kind, groups=groups)
        ).own_budget
        if own is not None and own.period == granularity:
            b_usd, b_req, b_tok = own.usd, own.requests, own.tokens

    if policy is not None:
        limits = policy.principal_limits(principal)
        if limits is not None and limits.budget_usd is not None:
            if limits.budget_period == granularity:
                b_usd = min(b_usd, limits.budget_usd) if b_usd is not None else limits.budget_usd
    return b_usd, b_req, b_tok


def _user_rows(
    store: QuotaStore,
    period: str,
    granularity: str,
    *,
    access: AccessResolver | None,
    policy: Policy | None,
    principal: str | None,
    group: str | None,
) -> list[dict[str, Any]]:
    usage_map = {name: usage for name, _, usage in store.all_usage(period)}
    caller_groups: dict[str, set[str]] = {}
    caller_kind: dict[str, str] = {}
    for row in store.spend_rows(period=period, principal=principal):
        if row.kind and row.principal not in caller_kind:
            caller_kind[row.principal] = row.kind
        caller_groups.setdefault(row.principal, set()).update(_split_groups(row.groups_csv))

    candidates: set[str] = set(usage_map)
    if access is not None:
        for name in (*access.config.users, *access.config.services):
            grps = tuple(sorted(caller_groups.get(name, ())))
            if any(
                v is not None
                for v in _principal_budget(
                    name, granularity, access, policy, grps, caller_kind.get(name)
                )
            ):
                candidates.add(name)
    if policy is not None:
        for name, spec in policy.principals.items():
            if (
                spec.limits is not None
                and spec.limits.budget_usd is not None
                and spec.limits.budget_period == granularity
            ):
                candidates.add(name)

    if principal is not None:
        if principal in candidates:
            candidates = {principal}
        else:
            grps = tuple(sorted(caller_groups.get(principal, ())))
            has_b = any(
                v is not None
                for v in _principal_budget(
                    principal, granularity, access, policy, grps, caller_kind.get(principal)
                )
            )
            candidates = {principal} if has_b else set()
    if group is not None:
        candidates = {p for p in candidates if group in caller_groups.get(p, ())}

    out: list[dict[str, Any]] = []
    for name in candidates:
        usage = usage_map.get(name, Usage())
        grps = tuple(sorted(caller_groups.get(name, ())))
        b_usd, b_req, b_tok = _principal_budget(
            name, granularity, access, policy, grps, caller_kind.get(name)
        )
        out.append(
            {
                "principal": name,
                "period": period,
                "requests": usage.requests,
                "tokens_in": usage.tokens_in,
                "tokens_out": usage.tokens_out,
                "cost_usd": _round_usd(usage.cost_usd),
                "unpriced": usage.unpriced,
                "estimated": usage.estimated,
                **_utilization_fields(usage, b_usd, b_req, b_tok),
            }
        )
    out.sort(key=lambda r: (-r["cost_usd"], r["principal"]))
    return out


def _group_rows(
    store: QuotaStore,
    period: str,
    granularity: str,
    *,
    access: AccessResolver | None,
    group: str | None,
) -> list[dict[str, Any]]:
    usage_map = {name: usage for name, _, usage in store.all_group_usage(period)}
    budgets: dict[str, tuple[BudgetSpec, bool]] = {}
    if access is not None:
        for g_name, layer in access.config.groups.items():
            if layer.budget is not None and layer.budget.period == granularity:
                is_final = bool(layer.budget.final or "budget" in layer.final_paths)
                budgets[g_name] = (layer.budget, is_final)

    candidates = set(usage_map) | set(budgets)
    if group is not None:
        candidates = {g for g in candidates if g == group}

    out: list[dict[str, Any]] = []
    for g_name in candidates:
        usage = usage_map.get(g_name, Usage())
        spec_pair = budgets.get(g_name)
        if spec_pair is not None:
            spec, is_final = spec_pair
            b_usd, b_req, b_tok = spec.usd, spec.requests, spec.tokens
        else:
            b_usd, b_req, b_tok, is_final = None, None, None, False
        out.append(
            {
                "group": g_name,
                "period": period,
                "requests": usage.requests,
                "tokens_in": usage.tokens_in,
                "tokens_out": usage.tokens_out,
                "cost_usd": _round_usd(usage.cost_usd),
                "unpriced": usage.unpriced,
                "estimated": usage.estimated,
                **_utilization_fields(usage, b_usd, b_req, b_tok),
                "final": is_final,
            }
        )
    out.sort(key=lambda r: (-r["cost_usd"], r["group"]))
    return out


def _filtered_spend(
    store: QuotaStore, period: str, *, principal: str | None, group: str | None
) -> list[SpendRow]:
    rows = store.spend_rows(period=period, principal=principal)
    return rows if group is None else [r for r in rows if group in _split_groups(r.groups_csv)]


def _aggregate_spend(
    store: QuotaStore,
    period: str,
    *,
    by_credential: bool,
    principal: str | None,
    group: str | None,
) -> list[dict[str, Any]]:
    totals: dict[tuple[str, ...], list[Any]] = {}
    for row in _filtered_spend(store, period, principal=principal, group=group):
        key = (row.provider, row.credential) if by_credential else (row.provider,)
        bucket = totals.setdefault(key, [0, 0, 0, 0.0, 0, 0])
        bucket[0] += row.requests
        bucket[1] += row.tokens_in
        bucket[2] += row.tokens_out
        bucket[3] += row.cost_usd
        bucket[4] += row.unpriced
        bucket[5] += row.estimated

    out: list[dict[str, Any]] = []
    for key, vals in totals.items():
        entry: dict[str, Any] = {"provider": key[0]}
        if by_credential:
            entry["credential"] = key[1]
        entry.update(
            {
                "period": period,
                "requests": vals[0],
                "tokens_in": vals[1],
                "tokens_out": vals[2],
                "cost_usd": _round_usd(vals[3]),
                "unpriced": vals[4],
                "estimated": vals[5],
            }
        )
        out.append(entry)
    if by_credential:
        out.sort(key=lambda r: (-r["cost_usd"], r["provider"], r["credential"]))
    else:
        out.sort(key=lambda r: (-r["cost_usd"], r["provider"]))
    return out


def build_report(
    store: QuotaStore,
    *,
    by: str,
    period: str,
    granularity: str,
    access: AccessResolver | None = None,
    policy: Policy | None = None,
    principal: str | None = None,
    group: str | None = None,
) -> list[dict[str, Any]]:
    """Aggregate spend/budget report rows for `by` (`user|group|provider|credential`)."""
    if by == "user":
        return _user_rows(
            store,
            period,
            granularity,
            access=access,
            policy=policy,
            principal=principal,
            group=group,
        )
    if by == "group":
        return _group_rows(store, period, granularity, access=access, group=group)
    if by in ("provider", "credential"):
        return _aggregate_spend(
            store, period, by_credential=(by == "credential"), principal=principal, group=group
        )
    raise ValueError(f"unknown report dimension {by!r}")


# --- Fixed-width ASCII table rendering ---------------------------------------


def format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_align: set[int] | None = None,
    empty_message: str = "(no rows)",
) -> str:
    """Render a fixed-width ASCII table with aligned columns."""
    align_right = right_align or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt(cells: Sequence[str]) -> str:
        return "  ".join(
            c.rjust(widths[i]) if i in align_right else c.ljust(widths[i])
            for i, c in enumerate(cells)
        ).rstrip()

    lines = [_fmt(headers), "  ".join("-" * w for w in widths)]
    lines.extend([_fmt(r) for r in rows] if rows else [empty_message])
    return "\n".join(lines)


def _fmt_usd(value: float | None) -> str:
    return "-" if value is None else f"{value:.6f}"


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}%"


def _fmt_int(value: int | None) -> str:
    return "-" if value is None else str(value)


def format_report_table(by: str, period: str, rows: list[dict[str, Any]]) -> str:
    """Render report rows as a fixed-width ASCII table for `by`."""
    empty = f"(no records for {period})"
    if by in ("user", "group"):
        id_col, id_key = ("PRINCIPAL", "principal") if by == "user" else ("GROUP", "group")
        has_req = any(r["budget_requests"] is not None for r in rows)
        has_tok = any(r["budget_tokens"] is not None for r in rows)
        base_cols = (
            "PERIOD",
            "REQUESTS",
            "TOKENS_IN",
            "TOKENS_OUT",
            "COST_USD",
            "UNPRICED",
            "ESTIMATED",
        )
        usd_cols = ("BUDGET_USD", "REM_USD", "PCT_USD")
        headers = [id_col, *base_cols, *usd_cols]
        right = set(range(2, 11))
        if has_req:
            right.update(range(len(headers), len(headers) + 3))
            headers.extend(("BUDGET_REQ", "REM_REQ", "PCT_REQ"))
        if has_tok:
            right.update(range(len(headers), len(headers) + 3))
            headers.extend(("BUDGET_TOK", "REM_TOK", "PCT_TOK"))
        if by == "group":
            headers.append("FINAL")

        table_rows = []
        for r in rows:
            cells = [
                r[id_key] or "-",
                r["period"],
                str(r["requests"]),
                str(r["tokens_in"]),
                str(r["tokens_out"]),
                _fmt_usd(r["cost_usd"]),
                str(r["unpriced"]),
                str(r["estimated"]),
                _fmt_usd(r["budget_usd"]),
                _fmt_usd(r["remaining_usd"]),
                _fmt_pct(r["pct_usd"]),
            ]
            if has_req:
                cells.extend(
                    (
                        _fmt_int(r["budget_requests"]),
                        _fmt_int(r["remaining_requests"]),
                        _fmt_pct(r["pct_requests"]),
                    )
                )
            if has_tok:
                cells.extend(
                    (
                        _fmt_int(r["budget_tokens"]),
                        _fmt_int(r["remaining_tokens"]),
                        _fmt_pct(r["pct_tokens"]),
                    )
                )
            if by == "group":
                cells.append("yes" if r["final"] else "no")
            table_rows.append(cells)
        return format_table(headers, table_rows, right_align=right, empty_message=empty)

    id_cols = [("PROVIDER", "provider")]
    if by == "credential":
        id_cols.append(("CREDENTIAL", "credential"))
    tail = ("PERIOD", "REQUESTS", "TOKENS_IN", "TOKENS_OUT", "COST_USD", "UNPRICED", "ESTIMATED")
    headers = [c for c, _ in id_cols] + list(tail)
    num_start = len(id_cols) + 1
    table_rows = [
        [r[k] or "-" for _, k in id_cols]
        + [
            r["period"],
            str(r["requests"]),
            str(r["tokens_in"]),
            str(r["tokens_out"]),
            _fmt_usd(r["cost_usd"]),
            str(r["unpriced"]),
            str(r["estimated"]),
        ]
        for r in rows
    ]
    return format_table(
        headers,
        table_rows,
        right_align=set(range(num_start, len(headers))),
        empty_message=empty,
    )
