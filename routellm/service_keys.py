"""SQLite-backed service key store with hashed credentials and rotation."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from routellm.config import ConfigError, private_file

if TYPE_CHECKING:
    from routellm.auth import Principal

_KEY_PREFIX = "rk-svc-"
_KEY_ID_PREFIX = "sk_"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS service_keys (
    key_id TEXT PRIMARY KEY,
    service TEXT NOT NULL,
    key_sha256 BLOB NOT NULL UNIQUE,
    profile TEXT,
    allowed_classes TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    rotated_from TEXT,
    revoked_at REAL,
    expires_at REAL
);
CREATE INDEX IF NOT EXISTS idx_service_keys_service ON service_keys(service);
CREATE INDEX IF NOT EXISTS idx_service_keys_status ON service_keys(status);
"""


@dataclass(frozen=True)
class ServiceKeyRecord:
    """Metadata for a stored service key (never carries the raw key or digest)."""

    key_id: str
    service: str
    profile: str | None = None
    allowed_classes: tuple[str, ...] = ()
    status: str = "active"
    created_at: float = 0.0
    rotated_from: str | None = None
    revoked_at: float | None = None
    expires_at: float | None = None


def _row_to_record(row: tuple) -> ServiceKeyRecord:
    return ServiceKeyRecord(
        key_id=row[0],
        service=row[1],
        profile=row[2],
        allowed_classes=tuple(json.loads(row[3])),
        status=row[4],
        created_at=float(row[5]),
        rotated_from=row[6],
        revoked_at=float(row[7]) if row[7] is not None else None,
        expires_at=float(row[8]) if row[8] is not None else None,
    )


def _digest(raw_key: str) -> bytes:
    return hashlib.sha256(raw_key.encode("utf-8")).digest()


class ServiceKeyStore:
    """Private 0600 SQLite WAL store for rotatable service bearer keys."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        private_file(self.path, "auth.service_keys_db", ConfigError)
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(
            self.path, timeout=30, isolation_level=None, check_same_thread=False
        )
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)

    def same_keys(self, other: object) -> bool:
        """Whether `other` points at the same service key database file."""
        return isinstance(other, ServiceKeyStore) and self.path.resolve() == other.path.resolve()

    def issue(
        self,
        service: str,
        *,
        allowed_classes: Sequence[str] = (),
        profile: str | None = None,
        expires_at: float | None = None,
    ) -> tuple[str, ServiceKeyRecord]:
        """Issue a new active service key, persisting only its SHA-256 digest."""
        if not isinstance(service, str) or not service.strip():
            raise ValueError("service must be a non-empty string")
        raw_key = _KEY_PREFIX + secrets.token_urlsafe(32)
        key_id = _KEY_ID_PREFIX + secrets.token_hex(6)
        now = time.time()
        classes = tuple(allowed_classes)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO service_keys (
                    key_id, service, key_sha256, profile, allowed_classes,
                    status, created_at, rotated_from, revoked_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, 'active', ?, NULL, NULL, ?)
                """,
                (
                    key_id,
                    service,
                    sqlite3.Binary(_digest(raw_key)),
                    profile,
                    json.dumps(list(classes)),
                    now,
                    expires_at,
                ),
            )
        record = ServiceKeyRecord(
            key_id=key_id,
            service=service,
            profile=profile,
            allowed_classes=classes,
            status="active",
            created_at=now,
            rotated_from=None,
            revoked_at=None,
            expires_at=expires_at,
        )
        return raw_key, record

    def rotate(self, target: str, *, grace_seconds: float = 0.0) -> tuple[str, ServiceKeyRecord]:
        """Rotate an active key (by key_id) or all active keys of a service."""
        if grace_seconds < 0:
            raise ValueError("grace_seconds must be non-negative")
        now = time.time()
        raw_key = _KEY_PREFIX + secrets.token_urlsafe(32)
        new_key_id = _KEY_ID_PREFIX + secrets.token_hex(6)

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    """
                    SELECT key_id, service, profile, allowed_classes, expires_at
                    FROM service_keys
                    WHERE key_id = ? AND status = 'active'
                      AND (expires_at IS NULL OR expires_at > ?)
                    """,
                    (target, now),
                ).fetchall()
                if not rows:
                    rows = self._conn.execute(
                        """
                        SELECT key_id, service, profile, allowed_classes, expires_at
                        FROM service_keys
                        WHERE service = ? AND status = 'active'
                          AND (expires_at IS NULL OR expires_at > ?)
                        ORDER BY created_at DESC, rowid DESC
                        """,
                        (target, now),
                    ).fetchall()
                if not rows:
                    self._conn.execute("ROLLBACK")
                    raise KeyError(f"no active service key matching {target!r}")

                primary_old_id, service, profile, classes_json, _ = rows[0]
                if grace_seconds > 0:
                    deadline = now + grace_seconds
                    for old_id, _, _, _, old_exp in rows:
                        capped = min(float(old_exp), deadline) if old_exp is not None else deadline
                        self._conn.execute(
                            "UPDATE service_keys SET expires_at = ? WHERE key_id = ?",
                            (capped, old_id),
                        )
                else:
                    old_ids = [r[0] for r in rows]
                    placeholders = ",".join("?" for _ in old_ids)
                    self._conn.execute(
                        f"UPDATE service_keys SET status = 'revoked', revoked_at = ? "
                        f"WHERE key_id IN ({placeholders})",
                        (now, *old_ids),
                    )

                self._conn.execute(
                    """
                    INSERT INTO service_keys (
                        key_id, service, key_sha256, profile, allowed_classes,
                        status, created_at, rotated_from, revoked_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, 'active', ?, ?, NULL, NULL)
                    """,
                    (
                        new_key_id,
                        service,
                        sqlite3.Binary(_digest(raw_key)),
                        profile,
                        classes_json,
                        now,
                        primary_old_id,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

        record = ServiceKeyRecord(
            key_id=new_key_id,
            service=service,
            profile=profile,
            allowed_classes=tuple(json.loads(classes_json)),
            status="active",
            created_at=now,
            rotated_from=primary_old_id,
            revoked_at=None,
            expires_at=None,
        )
        return raw_key, record

    def revoke(self, target: str) -> int:
        """Revoke an active key by key_id, else all active keys of a service."""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """
                    UPDATE service_keys
                    SET status = 'revoked', revoked_at = ?
                    WHERE key_id = ? AND status = 'active'
                    """,
                    (now, target),
                )
                count = cur.rowcount
                if count == 0:
                    cur = self._conn.execute(
                        """
                        UPDATE service_keys
                        SET status = 'revoked', revoked_at = ?
                        WHERE service = ? AND status = 'active'
                        """,
                        (now, target),
                    )
                    count = cur.rowcount
                self._conn.execute("COMMIT")
                return count
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def list_keys(
        self, service: str | None = None, *, include_revoked: bool = False
    ) -> list[ServiceKeyRecord]:
        """List stored service keys, optionally filtered by service and status."""
        clauses: list[str] = []
        params: list[object] = []
        if service is not None:
            clauses.append("service = ?")
            params.append(service)
        if not include_revoked:
            clauses.append("status = 'active'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT key_id, service, profile, allowed_classes, status, "
            "created_at, rotated_from, revoked_at, expires_at "
            f"FROM service_keys {where} ORDER BY created_at ASC, key_id ASC"
        )
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [_row_to_record(r) for r in rows]

    def principals(self, *, now: float | None = None) -> list[Principal]:
        """Distinct active non-expired service principals."""
        from routellm.auth import Principal

        ts = time.time() if now is None else now
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT service, profile, allowed_classes
                FROM service_keys
                WHERE status = 'active' AND (expires_at IS NULL OR expires_at > ?)
                ORDER BY created_at DESC, rowid DESC
                """,
                (ts,),
            ).fetchall()
        out: list[Principal] = []
        seen: set[str] = set()
        for service, profile, classes_json in rows:
            if service in seen:
                continue
            seen.add(service)
            out.append(
                Principal(
                    principal=service,
                    profile=profile,
                    allowed_classes=tuple(json.loads(classes_json)),
                    kind="service",
                )
            )
        return out

    def resolve(
        self,
        bearer: str,
        headers: Mapping[str, str] | None = None,
        *,
        now: float | None = None,
    ) -> Principal | None:
        """Resolve `bearer` via constant-time comparison across all active keys."""
        del headers
        from routellm.auth import Principal

        if not bearer:
            return None
        digest = _digest(bearer)
        ts = time.time() if now is None else now
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT key_sha256, service, profile, allowed_classes
                FROM service_keys
                WHERE status = 'active' AND (expires_at IS NULL OR expires_at > ?)
                """,
                (ts,),
            ).fetchall()

        matched: tuple[str, str | None, str] | None = None
        for stored_hash, service, profile, classes_json in rows:
            if hmac.compare_digest(digest, bytes(stored_hash)):
                matched = (service, profile, classes_json)
        if matched is None:
            return None
        service, profile, classes_json = matched
        return Principal(
            principal=service,
            profile=profile,
            allowed_classes=tuple(json.loads(classes_json)),
            kind="service",
        )

    def close(self) -> None:
        """Close the underlying SQLite connection (idempotent)."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True
