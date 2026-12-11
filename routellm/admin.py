"""Gateway admin CLI: service key lifecycle and spend/budget reports.

    python -m routellm.admin keys issue <service> [--allowed-class <cls> ...]
                                        [--profile <p>] [--expires-in <dur>]
    python -m routellm.admin keys rotate <key_id_or_service> [--grace <dur_or_seconds>]
    python -m routellm.admin keys revoke <key_id_or_service>
    python -m routellm.admin keys list [--service <s>] [--include-revoked]
    python -m routellm.admin report [--period YYYY-MM|YYYY-MM-DD]
                                    [--by user|group|provider|credential]
                                    [--principal <id>] [--group <g>]

Database paths come from the discovered config (`auth.service_keys_db` and
`quota.path`) or explicit `--keys-db` / `--quota-db` overrides. Only
`keys issue` creates a missing database (private 0600 via `ServiceKeyStore`);
all read-only and mutating-existing commands refuse a missing file.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routellm.access import build_access
from routellm.admin_reports import build_report, format_report_table, format_table, parse_period
from routellm.config import NO_USER_FLAG, ConfigError, LoadedConfig, load_config, path_resolver
from routellm.policy import PolicyError, build_policy
from routellm.quota_store import QuotaStore
from routellm.server_config import build_quota_config
from routellm.service_keys import ServiceKeyRecord, ServiceKeyStore

_UNIT_SECONDS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
_EXPIRES_RE = re.compile(r"^([1-9][0-9]*)([smhd])$")
_GRACE_UNIT_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)([smhd])$")


def _iso_utc(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_expires_in(raw: str) -> float:
    match = _EXPIRES_RE.match(raw.strip())
    if not match:
        raise ValueError(
            f"invalid --expires-in {raw!r}; expected positive integer with unit s, m, h, or d"
        )
    return int(match.group(1)) * _UNIT_SECONDS[match.group(2)]


def _parse_grace(raw: str) -> float:
    text = raw.strip()
    match = _GRACE_UNIT_RE.match(text)
    if match:
        value = float(match.group(1)) * _UNIT_SECONDS[match.group(2)]
    else:
        try:
            value = float(text)
        except ValueError:
            raise ValueError(
                f"invalid --grace {raw!r}; expected seconds or duration (e.g. 300, 5m, 1h)"
            ) from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid --grace {raw!r}; must be non-negative and finite")
    return value


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS, help="Explicit config file.")
    common.add_argument(
        NO_USER_FLAG,
        action="store_true",
        default=argparse.SUPPRESS,
        help="Skip the user (XDG) config layer.",
    )
    common.add_argument(
        "--keys-db",
        default=argparse.SUPPRESS,
        help="Service keys SQLite database path; overrides auth.service_keys_db.",
    )
    common.add_argument(
        "--quota-db",
        default=argparse.SUPPRESS,
        help="Quota SQLite database path; overrides quota.path.",
    )
    common.add_argument(
        "--format",
        choices=["table", "json"],
        default=argparse.SUPPRESS,
        help="Output format (default: table).",
    )

    parser = argparse.ArgumentParser(
        prog="python -m routellm.admin",
        description="Manage RouteLLM service keys and inspect spend/budget reports.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    keys = sub.add_parser("keys", parents=[common], help="Manage rotatable service keys.")
    keys_sub = keys.add_subparsers(dest="keys_command", required=True)

    issue = keys_sub.add_parser("issue", parents=[common], help="Issue a new service key.")
    issue.add_argument("service", help="Service principal name.")
    issue.add_argument(
        "--allowed-class",
        action="append",
        default=[],
        dest="allowed_classes",
        metavar="CLASS",
        help="Allowed data class (repeatable).",
    )
    issue.add_argument("--profile", default=None, help="Optional caller profile.")
    issue.add_argument(
        "--expires-in",
        default=None,
        metavar="DUR",
        help="Optional lifetime (e.g. 30s, 15m, 24h, 30d).",
    )

    rotate = keys_sub.add_parser(
        "rotate", parents=[common], help="Rotate an active key by key_id or service."
    )
    rotate.add_argument("target", help="Key ID or service name.")
    rotate.add_argument(
        "--grace",
        default=None,
        metavar="DUR",
        help="Optional grace period as seconds or duration (e.g. 300, 5m, 1h).",
    )

    revoke = keys_sub.add_parser(
        "revoke", parents=[common], help="Revoke an active key by key_id or service."
    )
    revoke.add_argument("target", help="Key ID or service name.")

    lst = keys_sub.add_parser("list", parents=[common], help="List stored service key metadata.")
    lst.add_argument("--service", default=None, help="Filter by service name.")
    lst.add_argument(
        "--include-revoked",
        action="store_true",
        help="Include revoked keys in output.",
    )

    report = sub.add_parser("report", parents=[common], help="Report spend and budget utilization.")
    report.add_argument(
        "--period",
        default=None,
        help="UTC period YYYY-MM or YYYY-MM-DD (default: current UTC month).",
    )
    report.add_argument(
        "--by",
        choices=["user", "group", "provider", "credential"],
        default="user",
        help="Grouping dimension (default: user).",
    )
    report.add_argument("--principal", default=None, help="Filter to one principal.")
    report.add_argument("--group", default=None, help="Filter to one group.")

    return parser


def _load_cfg(args: argparse.Namespace) -> LoadedConfig:
    return load_config(
        explicit=getattr(args, "config", None),
        skip_user=True if getattr(args, "no_user_config", False) else None,
    )


def _resolve_keys_db(args: argparse.Namespace) -> Path:
    explicit_db = getattr(args, "keys_db", None)
    explicit_cfg = getattr(args, "config", None)
    if explicit_db and explicit_cfg is None:
        return Path(explicit_db)
    loaded = _load_cfg(args)
    if explicit_db:
        return Path(explicit_db)
    raw_auth = loaded.data.get("auth")
    if raw_auth is not None and not isinstance(raw_auth, dict):
        raise ConfigError("invalid `auth:` section: must be a mapping")
    db_val = raw_auth.get("service_keys_db") if isinstance(raw_auth, dict) else None
    if not isinstance(db_val, str) or not db_val.strip():
        raise ConfigError(
            "no service keys database configured; set auth.service_keys_db or pass --keys-db"
        )
    origin = str(loaded.layers[-1].path) if loaded.layers else None
    return path_resolver(origin, loaded.resolve_path)("auth.service_keys_db", db_val)


def _resolve_report_inputs(args: argparse.Namespace) -> tuple[Path, Any, Any]:
    loaded = _load_cfg(args)
    origin = str(loaded.layers[-1].path) if loaded.layers else None
    explicit_db = getattr(args, "quota_db", None)
    if explicit_db:
        db_path = Path(explicit_db)
    else:
        quota_cfg = build_quota_config(loaded.data)
        if not quota_cfg.path:
            raise ConfigError("no quota database configured; set quota.path or pass --quota-db")
        db_path = path_resolver(origin, loaded.resolve_path)("quota.path", quota_cfg.path)
    access = build_access(loaded.data)
    policy = build_policy(dict(loaded.data), loaded.resolve_path)
    return db_path, access, policy


def _record_meta(record: ServiceKeyRecord) -> dict[str, Any]:
    return {
        "key_id": record.key_id,
        "service": record.service,
        "status": record.status,
        "profile": record.profile,
        "allowed_classes": list(record.allowed_classes),
        "created_at": _iso_utc(record.created_at),
        "expires_at": _iso_utc(record.expires_at),
        "revoked_at": _iso_utc(record.revoked_at),
        "rotated_from": record.rotated_from,
    }


def _print_minted(
    token: str,
    record: ServiceKeyRecord,
    *,
    fmt: str,
    include_rotated_from: bool,
) -> None:
    payload: dict[str, Any] = {
        "key_id": record.key_id,
        "service": record.service,
        "token": token,
        "profile": record.profile,
        "allowed_classes": list(record.allowed_classes),
        "status": record.status,
        "created_at": _iso_utc(record.created_at),
        "expires_at": _iso_utc(record.expires_at),
    }
    if include_rotated_from:
        payload["rotated_from"] = record.rotated_from
    if fmt == "json":
        print(json.dumps(payload, indent=2))
        return
    rows = [
        ("key_id", record.key_id),
        ("service", record.service),
        ("status", record.status),
        ("profile", record.profile or "-"),
        ("allowed_classes", ",".join(record.allowed_classes) or "-"),
        ("created_at", _iso_utc(record.created_at) or "-"),
        ("expires_at", _iso_utc(record.expires_at) or "-"),
    ]
    if include_rotated_from:
        rows.append(("rotated_from", record.rotated_from or "-"))
    rows.append(("token", token))
    print(format_table(["FIELD", "VALUE"], rows))
    print("Store this token now; it will not be shown again.")


def _run_keys(args: argparse.Namespace, fmt: str) -> int:
    db_path = _resolve_keys_db(args)
    action = args.keys_command

    if action == "issue":
        expires_at = time.time() + _parse_expires_in(args.expires_in) if args.expires_in else None
        classes = tuple(dict.fromkeys(args.allowed_classes))
        store = ServiceKeyStore(db_path)
        try:
            token, record = store.issue(
                args.service,
                allowed_classes=classes,
                profile=args.profile,
                expires_at=expires_at,
            )
        finally:
            store.close()
        _print_minted(token, record, fmt=fmt, include_rotated_from=False)
        return 0

    if not db_path.exists():
        print(f"no service keys database at {db_path}", file=sys.stderr)
        return 1

    store = ServiceKeyStore(db_path)
    try:
        if action == "rotate":
            grace_s = _parse_grace(args.grace) if args.grace is not None else 0.0
            token, record = store.rotate(args.target, grace_seconds=grace_s)
            _print_minted(token, record, fmt=fmt, include_rotated_from=True)
            return 0

        if action == "revoke":
            revoked = store.revoke(args.target)
            if revoked == 0:
                print(f"no active service key matching {args.target!r}", file=sys.stderr)
                return 1
            if fmt == "json":
                print(json.dumps({"target": args.target, "revoked": revoked}, indent=2))
            else:
                print(f"revoked {revoked} key(s) for {args.target}")
            return 0

        records = store.list_keys(service=args.service, include_revoked=args.include_revoked)
    finally:
        store.close()

    if fmt == "json":
        print(json.dumps([_record_meta(r) for r in records], indent=2))
        return 0

    headers = [
        "KEY_ID",
        "SERVICE",
        "STATUS",
        "PROFILE",
        "ALLOWED_CLASSES",
        "CREATED_AT",
        "EXPIRES_AT",
        "REVOKED_AT",
        "ROTATED_FROM",
    ]
    rows = [
        [
            r.key_id,
            r.service,
            r.status,
            r.profile or "-",
            ",".join(r.allowed_classes) or "-",
            _iso_utc(r.created_at) or "-",
            _iso_utc(r.expires_at) or "-",
            _iso_utc(r.revoked_at) or "-",
            r.rotated_from or "-",
        ]
        for r in records
    ]
    print(format_table(headers, rows, empty_message="(no service keys)"))
    return 0


def _run_report(args: argparse.Namespace, fmt: str) -> int:
    period, granularity = parse_period(args.period)
    db_path, access, policy = _resolve_report_inputs(args)
    if not db_path.exists():
        print(f"no quota database at {db_path}", file=sys.stderr)
        return 1
    store = QuotaStore(db_path)
    try:
        rows = build_report(
            store,
            by=args.by,
            period=period,
            granularity=granularity,
            access=access,
            policy=policy,
            principal=args.principal,
            group=args.group,
        )
    finally:
        store.close()

    if fmt == "json":
        print(json.dumps({"period": period, "by": args.by, "rows": rows}, indent=2))
    else:
        print(format_report_table(args.by, period, rows))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the gateway admin CLI; 0 on success, 1 on config, DB, or target errors."""
    parser = _parser()
    args = parser.parse_args(argv)
    fmt = getattr(args, "format", "table")
    try:
        if args.command == "keys":
            return _run_keys(args, fmt)
        return _run_report(args, fmt)
    except (
        FileNotFoundError,
        ConfigError,
        PolicyError,
        KeyError,
        ValueError,
        sqlite3.Error,
        OSError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
