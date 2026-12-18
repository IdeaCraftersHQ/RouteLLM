"""Application keys: requested, approved, claimed, renewed and revoked by their owners.

The gateway is the authority for these keys. A key has an owner (an
OIDC `oid`), a name, an expiry, the models it may address, and a state:

    pending   extra models asked for, waiting on an approver
    approved  an approver said yes; the owner has not claimed it yet
    active    claimed (or issued at once); usable until `expires_at`
    refused   an approver said no
    revoked   withdrawn by the owner or an approver

`expired` is not stored: an `active` key past `expires_at` reads as
expired and no longer resolves.

Only the SHA-256 digest and the last four characters of a secret are
kept. The secret is returned once, by the call that mints it (`request`
when no approval is needed, else `claim`). Every action writes an event
row in the same transaction (append-only, no secret, no digest) and is
handed to `on_event`, which the server wires to the audit sink.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from routellm.config import ConfigError, private_file

if TYPE_CHECKING:
    from routellm.auth import Principal

__all__ = [
    "AppKeyRecord",
    "AppKeyStore",
    "KeyAuthorityConfig",
    "KeyAuthorityError",
    "current_source",
    "parse_key_authority",
]

_DAY = 86400.0
_RENEW_GRACE_DAYS = 30
_ID_PREFIX = "ak_"
_NAME = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}\Z")
_MODEL = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}\Z")
_PREFIX = re.compile(r"\Ark-[a-z0-9][a-z0-9-]*-\Z")
_LIVE = ("pending", "approved")

#: Where the current admin request came from (an address), for events.
current_source: ContextVar[str | None] = ContextVar("app_keys_source", default=None)


class KeyAuthorityError(Exception):
    """A refused admin action: an HTTP status, a stable code, a message."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


# --- config -----------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Ttl(_Strict):
    default: int = 90
    max: int = 90

    @model_validator(mode="after")
    def _ordered(self) -> _Ttl:
        if not 1 <= self.default <= self.max:
            raise ValueError("ttl_days: need 1 <= default <= max")
        return self


class _Approvers(_Strict):
    oids: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _some(self) -> _Approvers:
        if not self.oids and not self.groups:
            raise ValueError("approvers: name at least one oid or group")
        return self


class _Limits(_Strict):
    max_active_per_owner: int = Field(default=20, ge=1)
    max_pending_per_owner: int = Field(default=5, ge=1)


class KeyAuthorityConfig(_Strict):
    """The `key_authority:` section."""

    store: Path
    eligible_groups: tuple[str, ...]
    approvers: _Approvers
    base_models: tuple[str, ...]
    approvable_models: tuple[str, ...] = ()
    base_classes: tuple[str, ...] = ()
    key_groups: tuple[str, ...] = ()
    departments: tuple[str, ...] = ()
    key_prefix: str = "rk-app-"
    ttl_days: _Ttl = _Ttl()
    limits: _Limits = _Limits()
    endpoint_hint: str | None = None

    @property
    def ttl_default_days(self) -> int:
        return self.ttl_days.default

    @property
    def ttl_max_days(self) -> int:
        return self.ttl_days.max

    @field_validator("key_prefix")
    @classmethod
    def _prefix(cls, value: str) -> str:
        if not _PREFIX.match(value):
            raise ValueError("key_prefix must look like `rk-<word>-` (never `sk-`)")
        return value

    @field_validator("base_models", "approvable_models")
    @classmethod
    def _models(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for m in value:
            if not _MODEL.match(m):
                raise ValueError(f"bad model name {m!r}")
        if len(set(value)) != len(value):
            raise ValueError("duplicate model name")
        return value

    @model_validator(mode="after")
    def _shape(self) -> KeyAuthorityConfig:
        if not self.base_models:
            raise ValueError("base_models: name at least one model every key reaches")
        if set(self.base_models) & set(self.approvable_models):
            raise ValueError("approvable_models must not repeat a base model")
        if not self.eligible_groups:
            raise ValueError("eligible_groups: name at least one group")
        from routellm.auth import validate_group_names

        validate_group_names(list(self.key_groups))
        validate_group_names([f"dept-{d}" for d in self.departments])
        return self


def parse_key_authority(
    raw: Mapping[str, Any], resolve: Callable[[str, Any], Path]
) -> KeyAuthorityConfig:
    """Validate a `key_authority:` mapping; `resolve` turns `store` into a path."""
    if "store" not in raw or not isinstance(raw["store"], str) or not raw["store"]:
        raise ConfigError("invalid `key_authority:` section: `store` must be a non-empty string")
    body = dict(raw)
    body["store"] = resolve("key_authority.store", body["store"])
    try:
        return KeyAuthorityConfig(**body)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        raise ConfigError(f"invalid `key_authority:` section: {problems}") from None


# --- records ----------------------------------------------------------------


@dataclass(frozen=True)
class AppKeyRecord:
    """One key's metadata. Never carries the secret or its digest."""

    id: str
    name: str
    purpose: str
    department: str | None
    owner_oid: str
    models: tuple[str, ...]
    requested_models: tuple[str, ...]
    request_reason: str | None
    ttl_days: int
    state: str
    last4: str | None
    created_at: float
    expires_at: float | None
    decided_by: str | None
    decided_at: float | None
    decision_note: str | None
    revoked_at: float | None

    def effective_state(self, now: float) -> str:
        if self.state == "active" and self.expires_at is not None and self.expires_at <= now:
            return "expired"
        return self.state


_COLS = (
    "id, name, purpose, department, owner_oid, models, requested_models, request_reason, "
    "ttl_days, state, last4, created_at, expires_at, decided_by, decided_at, decision_note, "
    "revoked_at"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS app_keys (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    purpose TEXT NOT NULL,
    department TEXT,
    owner_oid TEXT NOT NULL,
    models TEXT NOT NULL,
    requested_models TEXT NOT NULL,
    request_reason TEXT,
    ttl_days INTEGER NOT NULL,
    state TEXT NOT NULL,
    key_sha256 BLOB UNIQUE,
    last4 TEXT,
    created_at REAL NOT NULL,
    expires_at REAL,
    decided_by TEXT,
    decided_at REAL,
    decision_note TEXT,
    revoked_at REAL
);
CREATE INDEX IF NOT EXISTS idx_app_keys_owner ON app_keys(owner_oid);
CREATE INDEX IF NOT EXISTS idx_app_keys_state ON app_keys(state);
CREATE TABLE IF NOT EXISTS app_key_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    action TEXT NOT NULL,
    key_id TEXT,
    actor TEXT,
    detail TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS app_key_events_no_update
BEFORE UPDATE ON app_key_events BEGIN SELECT RAISE(ABORT, 'app_key_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS app_key_events_no_delete
BEFORE DELETE ON app_key_events BEGIN SELECT RAISE(ABORT, 'app_key_events is append-only'); END;
"""


def _record(row: tuple) -> AppKeyRecord:
    return AppKeyRecord(
        id=row[0],
        name=row[1],
        purpose=row[2],
        department=row[3],
        owner_oid=row[4],
        models=tuple(json.loads(row[5])),
        requested_models=tuple(json.loads(row[6])),
        request_reason=row[7],
        ttl_days=int(row[8]),
        state=row[9],
        last4=row[10],
        created_at=float(row[11]),
        expires_at=float(row[12]) if row[12] is not None else None,
        decided_by=row[13],
        decided_at=float(row[14]) if row[14] is not None else None,
        decision_note=row[15],
        revoked_at=float(row[16]) if row[16] is not None else None,
    )


def _digest(secret: str) -> bytes:
    return hashlib.sha256(secret.encode("utf-8")).digest()


def _oid(actor: Any) -> str:
    return getattr(actor, "oid", None) or actor.principal


def _fail(status: int, code: str, message: str) -> KeyAuthorityError:
    return KeyAuthorityError(status, code, message)


# --- the store --------------------------------------------------------------


class AppKeyStore:
    """Private 0600 SQLite WAL store of application keys and their events."""

    def __init__(self, path: str | os.PathLike[str], config: KeyAuthorityConfig):
        self.path = Path(path)
        self.config = config
        self.on_event: Callable[[dict[str, Any]], None] | None = None
        private_file(self.path, "key_authority.store", ConfigError)
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(
            self.path, timeout=30, isolation_level=None, check_same_thread=False
        )
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)

    # -- resolver protocol and reload helpers

    def same_keys(self, other: object) -> bool:
        return (
            isinstance(other, AppKeyStore)
            and self.path.resolve() == other.path.resolve()
            and self.config == other.config
        )

    def principals(self) -> list[Principal]:
        return []

    def group_references(self) -> list[tuple[str, str]]:
        return []

    def owns(self, bearer: str) -> bool:
        """Whether `bearer` has this store's key shape."""
        return bearer.startswith(self.config.key_prefix)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    # -- identity checks

    def is_approver(self, actor: Any) -> bool:
        cfg = self.config.approvers
        return _oid(actor) in cfg.oids or bool(set(actor.groups) & set(cfg.groups))

    def is_eligible(self, actor: Any) -> bool:
        return bool(set(actor.groups) & set(self.config.eligible_groups)) or self.is_approver(
            actor
        )

    # -- transactions and events

    @contextmanager
    def _tx(self) -> Iterator[tuple[sqlite3.Connection, list[dict[str, Any]]]]:
        pending: list[dict[str, Any]] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn, pending
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
        self._publish(pending)

    def _event(
        self,
        pending: list[dict[str, Any]],
        conn: sqlite3.Connection | None,
        action: str,
        *,
        now: float,
        key_id: str | None,
        actor: str | None,
        detail: dict[str, Any],
    ) -> None:
        source = current_source.get()
        if source is not None:
            detail = {**detail, "source": source}
        if conn is not None:
            conn.execute(
                "INSERT INTO app_key_events (ts, action, key_id, actor, detail) "
                "VALUES (?, ?, ?, ?, ?)",
                (now, action, key_id, actor, json.dumps(detail, sort_keys=True)),
            )
        pending.append(
            {
                "type": "admin",
                "ts": now,
                "action": action,
                "key_id": key_id,
                "actor": actor,
                "detail": detail,
            }
        )

    def _publish(self, events: list[dict[str, Any]]) -> None:
        if self.on_event is None:
            return
        for event in events:
            self.on_event(event)

    def events(self, key_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT ts, action, key_id, actor, detail FROM app_key_events"
        params: tuple = ()
        if key_id is not None:
            sql += " WHERE key_id = ?"
            params = (key_id,)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY seq", params).fetchall()
        return [
            {"ts": r[0], "action": r[1], "key_id": r[2], "actor": r[3], "detail": json.loads(r[4])}
            for r in rows
        ]

    def denied(
        self,
        code: str,
        *,
        actor_oid: str | None,
        persist: bool,
        key_id: str | None = None,
        now: float | None = None,
    ) -> None:
        """Record a refused admin call: stored when the caller is known, else only streamed."""
        ts = time.time() if now is None else now
        pending: list[dict[str, Any]] = []
        if persist:
            with self._tx() as (conn, pend):
                self._event(
                    pend, conn, "key.denied", now=ts, key_id=key_id, actor=actor_oid,
                    detail={"code": code},
                )
            return
        self._event(pending, None, "key.denied", now=ts, key_id=key_id, actor=actor_oid,
                    detail={"code": code})
        self._publish(pending)

    # -- reading

    def _load(self, conn: sqlite3.Connection, key_id: str) -> AppKeyRecord | None:
        row = conn.execute(f"SELECT {_COLS} FROM app_keys WHERE id = ?", (key_id,)).fetchone()
        return _record(row) if row else None

    def _visible(self, conn, key_id: str, actor: Any, *, owner_only: bool = False) -> AppKeyRecord:
        rec = self._load(conn, key_id)
        mine = rec is not None and rec.owner_oid == _oid(actor)
        if rec is None or not (mine or (not owner_only and self.is_approver(actor))):
            raise _fail(404, "not_found", "no such key")
        return rec

    def get(self, key_id: str, actor: Any, *, now: float | None = None) -> tuple[AppKeyRecord, str]:
        ts = time.time() if now is None else now
        with self._lock:
            rec = self._visible(self._conn, key_id, actor)
        return rec, rec.effective_state(ts)

    def list(
        self,
        actor: Any,
        *,
        scope: str = "mine",
        state: str | None = None,
        now: float | None = None,
    ) -> list[tuple[AppKeyRecord, str]]:
        ts = time.time() if now is None else now
        if scope not in ("mine", "all"):
            raise _fail(422, "invalid_request", "scope is `mine` or `all`")
        if scope == "all" and not self.is_approver(actor):
            raise _fail(403, "not_approver", "only approvers list every key")
        sql = f"SELECT {_COLS} FROM app_keys"
        params: tuple = ()
        if scope == "mine":
            sql += " WHERE owner_oid = ?"
            params = (_oid(actor),)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY created_at DESC, id", params).fetchall()
        out = [(r, r.effective_state(ts)) for r in map(_record, rows)]
        if state is not None:
            out = [(r, s) for r, s in out if s == state]
        return out

    # -- requesting

    def _validate_request(
        self,
        name: str,
        purpose: str,
        department: str | None,
        models: Sequence[str],
        reason: str | None,
        expires_in_days: int | None,
    ) -> tuple[tuple[str, ...], int]:
        cfg = self.config
        if not isinstance(name, str) or not _NAME.match(name):
            raise _fail(422, "invalid_request", "name: 1-64 chars of letters, digits, space . _ -")
        if not isinstance(purpose, str) or not purpose.strip() or len(purpose) > 500:
            raise _fail(422, "invalid_request", "purpose: 1-500 characters")
        if department is not None and cfg.departments and department not in cfg.departments:
            raise _fail(422, "unknown_department", "department is not in the configured list")
        if department is not None and not cfg.departments:
            raise _fail(422, "unknown_department", "no departments are configured")
        extra = tuple(dict.fromkeys(models))
        for m in extra:
            if m not in cfg.approvable_models:
                raise _fail(422, "unknown_model", f"model {m!r} cannot be requested")
        if extra and not (isinstance(reason, str) and reason.strip()):
            raise _fail(422, "reason_required", "a reason is required for extra models")
        if reason is not None and (not isinstance(reason, str) or len(reason) > 1000):
            raise _fail(422, "invalid_request", "reason: at most 1000 characters")
        days = cfg.ttl_default_days if expires_in_days is None else expires_in_days
        if isinstance(days, bool) or not isinstance(days, int) or days < 1:
            raise _fail(422, "invalid_request", "expires_in_days: a positive integer")
        if days > cfg.ttl_max_days:
            raise _fail(422, "ttl_exceeds_max", f"expires_in_days is at most {cfg.ttl_max_days}")
        return extra, days

    def _mint(self, conn, key_id: str) -> str:
        secret = self.config.key_prefix + secrets.token_urlsafe(32)
        conn.execute(
            "UPDATE app_keys SET key_sha256 = ?, last4 = ? WHERE id = ?",
            (sqlite3.Binary(_digest(secret)), secret[-4:], key_id),
        )
        return secret

    def request(
        self,
        actor: Any,
        *,
        name: str,
        purpose: str,
        department: str | None = None,
        models: Sequence[str] = (),
        reason: str | None = None,
        expires_in_days: int | None = None,
        now: float | None = None,
    ) -> tuple[AppKeyRecord, str | None]:
        """Ask for a key. No extra models: active now, secret returned. Else pending."""
        if not self.is_eligible(actor):
            raise _fail(403, "not_eligible", "this account may not request keys")
        ts = time.time() if now is None else now
        extra, days = self._validate_request(
            name, purpose, department, models, reason, expires_in_days
        )
        owner = _oid(actor)
        key_id = _ID_PREFIX + secrets.token_hex(6)
        instant = not extra
        with self._tx() as (conn, pend):
            taken = conn.execute(
                "SELECT 1 FROM app_keys WHERE owner_oid = ? AND name = ? AND "
                "(state IN ('pending','approved') OR (state = 'active' AND expires_at > ?))",
                (owner, name, ts),
            ).fetchone()
            if taken:
                raise _fail(409, "name_taken", "you already have a live key with this name")
            active = conn.execute(
                "SELECT COUNT(*) FROM app_keys WHERE owner_oid = ? AND state = 'active' "
                "AND expires_at > ?",
                (owner, ts),
            ).fetchone()[0]
            waiting = conn.execute(
                "SELECT COUNT(*) FROM app_keys WHERE owner_oid = ? "
                "AND state IN ('pending','approved')",
                (owner,),
            ).fetchone()[0]
            if instant and active + waiting >= self.config.limits.max_active_per_owner:
                raise _fail(409, "too_many_active", "too many active keys")
            if not instant and waiting >= self.config.limits.max_pending_per_owner:
                raise _fail(409, "too_many_pending", "too many requests waiting for a decision")
            conn.execute(
                "INSERT INTO app_keys (id, name, purpose, department, owner_oid, models, "
                "requested_models, request_reason, ttl_days, state, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key_id, name, purpose, department, owner,
                    json.dumps(list(self.config.base_models)), json.dumps(list(extra)),
                    reason, days, "active" if instant else "pending", ts,
                    ts + days * _DAY if instant else None,
                ),
            )
            base = {"name": name, "owner": owner, "department": department,
                    "requested_models": list(extra), "ttl_days": days}
            self._event(pend, conn, "key.requested", now=ts, key_id=key_id, actor=owner, detail=base)
            secret = None
            if instant:
                secret = self._mint(conn, key_id)
                self._event(
                    pend, conn, "key.issued", now=ts, key_id=key_id, actor=owner,
                    detail={**base, "models": list(self.config.base_models),
                            "expires_at": ts + days * _DAY},
                )
            rec = self._load(conn, key_id)
        assert rec is not None
        return rec, secret

    # -- deciding

    def _decide_guard(self, conn, key_id: str, actor: Any) -> AppKeyRecord:
        if not self.is_approver(actor):
            raise _fail(403, "not_approver", "only approvers decide requests")
        rec = self._load(conn, key_id)
        if rec is None:
            raise _fail(404, "not_found", "no such key")
        if rec.owner_oid == _oid(actor):
            raise _fail(403, "self_approval", "an approver cannot decide their own request")
        if rec.state != "pending":
            raise _fail(409, "bad_state", f"key is {rec.state}, not pending")
        return rec

    def approve(
        self,
        key_id: str,
        actor: Any,
        *,
        models: Sequence[str] | None = None,
        note: str | None = None,
        now: float | None = None,
    ) -> AppKeyRecord:
        ts = time.time() if now is None else now
        with self._tx() as (conn, pend):
            rec = self._decide_guard(conn, key_id, actor)
            granted = rec.requested_models if models is None else tuple(dict.fromkeys(models))
            if not set(granted) <= set(rec.requested_models):
                raise _fail(422, "invalid_request", "models must be a subset of those requested")
            final = (*self.config.base_models, *granted)
            who = _oid(actor)
            conn.execute(
                "UPDATE app_keys SET state='approved', models=?, decided_by=?, decided_at=?, "
                "decision_note=? WHERE id=?",
                (json.dumps(list(final)), who, ts, note, key_id),
            )
            self._event(pend, conn, "key.approved", now=ts, key_id=key_id, actor=who,
                        detail={"owner": rec.owner_oid, "models": list(final), "note": note})
            out = self._load(conn, key_id)
        assert out is not None
        return out

    def refuse(
        self, key_id: str, actor: Any, *, reason: str, now: float | None = None
    ) -> AppKeyRecord:
        ts = time.time() if now is None else now
        if not isinstance(reason, str) or not reason.strip():
            raise _fail(422, "invalid_request", "a reason is required")
        with self._tx() as (conn, pend):
            rec = self._decide_guard(conn, key_id, actor)
            who = _oid(actor)
            conn.execute(
                "UPDATE app_keys SET state='refused', decided_by=?, decided_at=?, "
                "decision_note=? WHERE id=?",
                (who, ts, reason, key_id),
            )
            self._event(pend, conn, "key.refused", now=ts, key_id=key_id, actor=who,
                        detail={"owner": rec.owner_oid, "note": reason})
            out = self._load(conn, key_id)
        assert out is not None
        return out

    # -- owner actions

    def claim(
        self, key_id: str, actor: Any, *, now: float | None = None
    ) -> tuple[AppKeyRecord, str]:
        """Turn an approved request into an active key; the secret is returned once."""
        ts = time.time() if now is None else now
        with self._tx() as (conn, pend):
            rec = self._visible(conn, key_id, actor, owner_only=True)
            if rec.state != "approved":
                raise _fail(409, "bad_state", f"key is {rec.state}, not approved")
            exp = ts + rec.ttl_days * _DAY
            conn.execute(
                "UPDATE app_keys SET state='active', expires_at=? WHERE id=?", (exp, key_id)
            )
            secret = self._mint(conn, key_id)
            self._event(pend, conn, "key.claimed", now=ts, key_id=key_id, actor=_oid(actor),
                        detail={"owner": rec.owner_oid, "models": list(rec.models),
                                "expires_at": exp})
            out = self._load(conn, key_id)
        assert out is not None
        return out, secret

    def renew(
        self,
        key_id: str,
        actor: Any,
        *,
        expires_in_days: int | None = None,
        now: float | None = None,
    ) -> AppKeyRecord:
        ts = time.time() if now is None else now
        cfg = self.config
        days = cfg.ttl_default_days if expires_in_days is None else expires_in_days
        if isinstance(days, bool) or not isinstance(days, int) or days < 1:
            raise _fail(422, "invalid_request", "expires_in_days: a positive integer")
        if days > cfg.ttl_max_days:
            raise _fail(422, "ttl_exceeds_max", f"expires_in_days is at most {cfg.ttl_max_days}")
        with self._tx() as (conn, pend):
            rec = self._visible(conn, key_id, actor, owner_only=True)
            lapsed = rec.expires_at is not None and rec.expires_at <= ts - _RENEW_GRACE_DAYS * _DAY
            if rec.state != "active" or lapsed:
                raise _fail(409, "bad_state", "only an active key, or one expired for under "
                            f"{_RENEW_GRACE_DAYS} days, can be renewed")
            exp = ts + days * _DAY
            conn.execute("UPDATE app_keys SET expires_at=? WHERE id=?", (exp, key_id))
            self._event(pend, conn, "key.renewed", now=ts, key_id=key_id, actor=_oid(actor),
                        detail={"owner": rec.owner_oid, "expires_at": exp, "ttl_days": days})
            out = self._load(conn, key_id)
        assert out is not None
        return out

    def revoke(self, key_id: str, actor: Any, *, now: float | None = None) -> AppKeyRecord:
        ts = time.time() if now is None else now
        with self._tx() as (conn, pend):
            rec = self._visible(conn, key_id, actor)
            if rec.state in ("revoked", "refused"):
                raise _fail(409, "bad_state", f"key is already {rec.state}")
            conn.execute(
                "UPDATE app_keys SET state='revoked', revoked_at=? WHERE id=?", (ts, key_id)
            )
            self._event(pend, conn, "key.revoked", now=ts, key_id=key_id, actor=_oid(actor),
                        detail={"owner": rec.owner_oid, "was": rec.state})
            out = self._load(conn, key_id)
        assert out is not None
        return out

    # -- data plane

    def resolve(
        self,
        bearer: str,
        headers: Mapping[str, str] | None = None,
        *,
        now: float | None = None,
    ) -> Principal | None:
        """The principal of a live key, else None. Checked on every call."""
        del headers
        from routellm.auth import Principal

        if not bearer or not bearer.startswith(self.config.key_prefix):
            return None
        ts = time.time() if now is None else now
        digest = _digest(bearer)
        with self._lock:
            rows = self._conn.execute(
                "SELECT key_sha256, id, owner_oid, department, models FROM app_keys "
                "WHERE state = 'active' AND key_sha256 IS NOT NULL AND expires_at > ?",
                (ts,),
            ).fetchall()
        found = None
        for stored, key_id, owner, department, models in rows:
            if hmac.compare_digest(digest, bytes(stored)):
                found = (key_id, owner, department, models)
        if found is None:
            return None
        key_id, owner, department, models = found
        groups = list(self.config.key_groups)
        if department:
            groups.append(f"dept-{department}")
        return Principal(
            principal=f"app/{owner}/{key_id}",
            allowed_classes=tuple(self.config.base_classes),
            kind="service",
            groups=tuple(dict.fromkeys(groups)),
            allowed_models=tuple(json.loads(models)),
        )
