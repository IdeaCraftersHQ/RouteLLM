"""Service key SQLite store, static key groups/kind, and composite resolver."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
import time
from pathlib import Path

import pytest

from routellm import auth
from routellm.config import ConfigError
from routellm.service_keys import ServiceKeyRecord, ServiceKeyStore


def _sha(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _db_path(tmp_path: Path, name: str = "service_keys.db") -> Path:
    return tmp_path / "private" / name


# --- Principal & static keys.yaml groups/kind --------------------------------


def test_principal_keeps_positional_compatibility_and_defaults():
    p1 = auth.Principal("alice")
    assert p1.principal == "alice"
    assert p1.profile is None
    assert p1.allowed_classes == ()
    assert p1.kind is None
    assert p1.groups == ()
    assert p1.oid is None

    p3 = auth.Principal("team-a", "default", ("public", "internal"))
    assert p3.profile == "default"
    assert p3.allowed_classes == ("public", "internal")
    assert p3.kind is None
    assert p3.groups == ()
    assert p3.oid is None

    p_full = auth.Principal(
        "u-123",
        profile="eng",
        allowed_classes=("internal",),
        kind="user",
        groups=("engineering", "ml"),
        oid="u-123",
    )
    assert p_full.kind == "user"
    assert p_full.groups == ("engineering", "ml")
    assert p_full.oid == "u-123"


def test_static_keys_parse_kind_groups_dedup_and_client_inheritance(tmp_path):
    k_proxy = "sk-proxy-groups-1"
    k_svc = "sk-svc-groups-2"
    path = tmp_path / "keys.yaml"
    path.write_text(
        f"""
keys:
  - key_sha256: "{_sha(k_proxy)}"
    principal: proxy
    kind: user
    groups: [sales, eng, sales, team.core_1-a]
    client_header: X-Route-Client
    clients:
      inherited: {{}}
      overridden:
        groups: [hr, finance, hr]
      cleared:
        groups: []
  - key_sha256: "{_sha(k_svc)}"
    principal: billing-bot
    kind: service
    groups: [automation]
"""
    )
    resolver = auth.load_keys_file(path)

    bare = resolver.resolve(k_proxy)
    assert bare is not None
    assert bare.kind == "user"
    assert bare.groups == ("sales", "eng", "team.core_1-a")
    assert bare.oid is None

    inh = resolver.resolve(k_proxy, {"X-Route-Client": "inherited"})
    assert inh is not None
    assert inh.principal == "proxy/inherited"
    assert inh.kind == "user"
    assert inh.groups == ("sales", "eng", "team.core_1-a")

    ovr = resolver.resolve(k_proxy, {"X-Route-Client": "overridden"})
    assert ovr is not None
    assert ovr.principal == "proxy/overridden"
    assert ovr.groups == ("hr", "finance")

    clr = resolver.resolve(k_proxy, {"X-Route-Client": "cleared"})
    assert clr is not None
    assert clr.groups == ()

    svc = resolver.resolve(k_svc)
    assert svc is not None
    assert svc.kind == "service"
    assert svc.groups == ("automation",)


@pytest.mark.parametrize(
    "bad_groups",
    [
        "[ '' ]",
        "[ '-starts-with-dash' ]",
        "[ '.starts-with-dot' ]",
        "[ '_starts-with-underscore' ]",
        "[ 'has space' ]",
        "[ 'bad/slash' ]",
        f"[ '{'a' * 65}' ]",
    ],
)
def test_static_keys_reject_invalid_group_names(tmp_path, bad_groups):
    path = tmp_path / "keys.yaml"
    path.write_text(
        f"""
keys:
  - key_sha256: "{_sha("k1")}"
    principal: u1
    kind: user
    groups: {bad_groups}
"""
    )
    with pytest.raises(ConfigError):
        auth.load_keys_file(path)


def test_static_keys_reject_invalid_client_group_names_and_bad_kind(tmp_path):
    p_client = tmp_path / "client_bad.yaml"
    p_client.write_text(
        f"""
keys:
  - key_sha256: "{_sha("k1")}"
    principal: proxy
    kind: user
    client_header: X-Client
    clients:
      web:
        groups: ["bad group"]
"""
    )
    with pytest.raises(ConfigError):
        auth.load_keys_file(p_client)

    p_kind = tmp_path / "kind_bad.yaml"
    p_kind.write_text(
        f"""
keys:
  - key_sha256: "{_sha("k2")}"
    principal: u2
    kind: admin
"""
    )
    with pytest.raises(ConfigError):
        auth.load_keys_file(p_kind)


# --- ServiceKeyStore ---------------------------------------------------------


def test_service_key_store_creates_private_wal_db_and_refuses_wide_or_symlink(tmp_path):
    db = _db_path(tmp_path)
    store = ServiceKeyStore(db)
    try:
        assert stat.S_IMODE(os.stat(db.parent).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(db).st_mode) == 0o600
        conn = sqlite3.connect(db)
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(mode).lower() == "wal"
        finally:
            conn.close()
    finally:
        store.close()

    # Wider file permissions refused
    wide_file = _db_path(tmp_path, "wide.db")
    wide_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    wide_file.touch()
    os.chmod(wide_file, 0o644)
    with pytest.raises(ConfigError):
        ServiceKeyStore(wide_file)

    # Wider directory permissions refused
    wide_dir = tmp_path / "public_dir"
    wide_dir.mkdir(mode=0o755)
    os.chmod(wide_dir, 0o755)
    with pytest.raises(ConfigError):
        ServiceKeyStore(wide_dir / "svc.db")

    # Symlink refused
    link_path = _db_path(tmp_path, "link.db")
    link_path.symlink_to(db)
    with pytest.raises(ConfigError):
        ServiceKeyStore(link_path)


def test_issue_stores_only_sha256_and_resolves_multiple_active_keys(tmp_path):
    db = _db_path(tmp_path)
    store = ServiceKeyStore(db)
    try:
        k1, rec1 = store.issue(
            "svc-receipts",
            allowed_classes=("public", "internal"),
            profile="ocr",
        )
        k2, rec2 = store.issue(
            "svc-receipts",
            allowed_classes=("public", "internal"),
            profile="ocr",
        )
        assert k1.startswith("rk-svc-")
        assert k2.startswith("rk-svc-")
        assert k1 != k2
        assert isinstance(rec1, ServiceKeyRecord)
        assert rec1.key_id.startswith("sk_")
        assert rec1.key_id != rec2.key_id
        assert rec1.service == "svc-receipts"
        assert rec1.profile == "ocr"
        assert rec1.allowed_classes == ("public", "internal")
        assert rec1.status == "active"
        assert rec1.rotated_from is None
        assert rec1.revoked_at is None
        assert rec1.expires_at is None

        # Raw key is never persisted; only 32-byte sha256 blob
        conn = sqlite3.connect(db)
        try:
            rows = conn.execute("SELECT key_sha256 FROM service_keys").fetchall()
            assert len(rows) == 2
            digests = {bytes(r[0]) for r in rows}
            assert digests == {
                hashlib.sha256(k1.encode()).digest(),
                hashlib.sha256(k2.encode()).digest(),
            }
            for d in digests:
                assert len(d) == 32
        finally:
            conn.close()
        assert k1.encode() not in db.read_bytes()

        expected = auth.Principal("svc-receipts", "ocr", ("public", "internal"), kind="service")
        assert store.resolve(k1) == expected
        assert store.resolve(k2) == expected
        assert store.resolve("rk-svc-unknown") is None
        assert store.resolve("") is None

        # Distinct active principals
        assert store.principals() == [expected]
    finally:
        store.close()


def test_service_key_resolve_uses_constant_time_without_early_exit(tmp_path, monkeypatch):
    import routellm.service_keys as sk_mod

    store = ServiceKeyStore(_db_path(tmp_path))
    try:
        k1, _ = store.issue("svc-a")
        store.issue("svc-b")
        store.issue("svc-c")

        calls = []
        real = sk_mod.hmac.compare_digest

        def spy(a, b):
            calls.append((a, b))
            return real(a, b)

        monkeypatch.setattr(sk_mod.hmac, "compare_digest", spy)
        resolved = store.resolve(k1)
        assert resolved is not None
        assert resolved.principal == "svc-a"
        assert len(calls) == 3
    finally:
        store.close()


def test_service_key_expiration_respected_by_resolve_and_principals(tmp_path):
    store = ServiceKeyStore(_db_path(tmp_path))
    try:
        now = time.time()
        k_live, _ = store.issue("svc-live", expires_at=now + 60.0)
        k_dead, _ = store.issue("svc-dead", expires_at=now - 1.0)

        assert store.resolve(k_live, now=now) is not None
        assert store.resolve(k_dead, now=now) is None
        assert store.resolve(k_live, now=now + 61.0) is None
        assert [p.principal for p in store.principals()] == ["svc-live"]
    finally:
        store.close()


def test_rotate_by_key_id_immediate_and_by_service_with_grace(tmp_path):
    store = ServiceKeyStore(_db_path(tmp_path))
    try:
        k1, r1 = store.issue("svc-billing", allowed_classes=("internal",), profile="billing")
        k2, r2 = store.rotate(r1.key_id, grace_seconds=0.0)

        assert k2.startswith("rk-svc-") and k2 != k1
        assert r2.service == "svc-billing"
        assert r2.profile == "billing"
        assert r2.allowed_classes == ("internal",)
        assert r2.rotated_from == r1.key_id
        assert r2.status == "active"

        # Old key immediately revoked
        assert store.resolve(k1) is None
        assert store.resolve(k2) == auth.Principal(
            "svc-billing", "billing", ("internal",), kind="service"
        )
        all_keys = store.list_keys("svc-billing", include_revoked=True)
        old_rec = next(r for r in all_keys if r.key_id == r1.key_id)
        assert old_rec.status == "revoked"
        assert old_rec.revoked_at is not None

        # Add a second active key with a shorter expiry, then rotate by service with grace
        t0 = time.time()
        k_short, r_short = store.issue("svc-billing", expires_at=t0 + 10.0)
        k3, r3 = store.rotate("svc-billing", grace_seconds=120.0)
        assert r3.service == "svc-billing"
        assert r3.rotated_from in {r2.key_id, r_short.key_id}

        # During grace, old and new keys both resolve
        assert store.resolve(k2, now=t0 + 5.0) is not None
        assert store.resolve(k_short, now=t0 + 5.0) is not None
        assert store.resolve(k3, now=t0 + 5.0) is not None

        # Shorter expiry was capped, never extended past t0 + 10
        assert store.resolve(k_short, now=t0 + 15.0) is None
        assert store.resolve(k2, now=t0 + 15.0) is not None

        # After grace, k2 also expires while k3 remains active
        assert store.resolve(k2, now=t0 + 200.0) is None
        assert store.resolve(k3, now=t0 + 200.0) is not None

        # Rotating nonexistent target fails
        with pytest.raises((KeyError, ValueError)):
            store.rotate("no-such-service")
        with pytest.raises((KeyError, ValueError)):
            store.rotate(r1.key_id)  # already revoked
        with pytest.raises(ValueError):
            store.rotate("svc-billing", grace_seconds=-5.0)
    finally:
        store.close()


def test_revoke_and_list_keys(tmp_path):
    store = ServiceKeyStore(_db_path(tmp_path))
    try:
        k_a1, r_a1 = store.issue("svc-a")
        k_a2, _r_a2 = store.issue("svc-a")
        k_b1, _r_b1 = store.issue("svc-b")

        assert len(store.list_keys()) == 3
        assert len(store.list_keys("svc-a")) == 2

        assert store.revoke(r_a1.key_id) == 1
        assert store.revoke(r_a1.key_id) == 0
        assert store.resolve(k_a1) is None
        assert store.resolve(k_a2) is not None

        assert len(store.list_keys("svc-a")) == 1
        assert len(store.list_keys("svc-a", include_revoked=True)) == 2

        assert store.revoke("svc-a") == 1
        assert store.revoke("svc-a") == 0
        assert store.resolve(k_a2) is None
        assert store.resolve(k_b1) is not None
        assert store.revoke("missing") == 0

        # Idempotent close
        store.close()
        store.close()
    finally:
        store.close()


# --- CompositeResolver & build_auth ------------------------------------------


def test_build_auth_combines_static_and_service_keys_and_diffs_for_reload(tmp_path):
    keys_path = tmp_path / "keys.yaml"
    static_key = "sk-static-one"
    keys_path.write_text(
        f"""
keys:
  - key_sha256: "{_sha(static_key)}"
    principal: static-team
    kind: user
    groups: [ops]
"""
    )
    db = _db_path(tmp_path)
    seed = ServiceKeyStore(db)
    svc_key, _ = seed.issue("svc-worker", allowed_classes=("public",))
    seed.close()

    cfg = {
        "auth": {
            "keys_file": "keys.yaml",
            "service_keys_db": "private/service_keys.db",
        }
    }
    r1 = auth.build_auth(cfg, str(tmp_path / "config.yaml"))
    r2 = auth.build_auth(cfg, str(tmp_path / "config.yaml"))
    try:
        assert isinstance(r1, auth.CompositeResolver)
        assert r1.resolve(static_key) == auth.Principal(
            "static-team", None, (), kind="user", groups=("ops",)
        )
        assert r1.resolve(svc_key) == auth.Principal(
            "svc-worker", None, ("public",), kind="service"
        )
        assert r1.resolve("unknown") is None

        names = {p.principal for p in r1.principals()}
        assert names == {"static-team", "svc-worker"}
        assert r1.same_keys(r2)

        # Changing DB path flips same_keys
        r3 = auth.build_auth(
            {"auth": {"keys_file": "keys.yaml", "service_keys_db": "private/other.db"}},
            str(tmp_path / "config.yaml"),
        )
        try:
            assert not r1.same_keys(r3)
        finally:
            r3.close()
    finally:
        r1.close()
        r2.close()


def test_build_auth_service_keys_only_and_rejects_bad_auth_shapes(tmp_path):
    db = _db_path(tmp_path)
    seed = ServiceKeyStore(db)
    svc_key, _ = seed.issue("svc-solo")
    seed.close()

    r = auth.build_auth(
        {"auth": {"service_keys_db": "private/service_keys.db"}},
        str(tmp_path / "config.yaml"),
    )
    try:
        assert r.resolve(svc_key) == auth.Principal("svc-solo", kind="service")
        assert [p.principal for p in r.principals()] == ["svc-solo"]
    finally:
        r.close()

    with pytest.raises(ConfigError):
        auth.build_auth({"auth": {}}, None)
    with pytest.raises(ConfigError):
        auth.build_auth({"auth": {"bogus": "x"}}, None)
    with pytest.raises(ConfigError):
        auth.build_auth({"auth": {"service_keys_db": ""}}, None)
