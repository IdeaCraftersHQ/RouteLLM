"""Application key store: states, expiry, hash-only storage, show-once, events."""

from __future__ import annotations

import hashlib
import sqlite3
from types import SimpleNamespace

import pytest

from routellm.app_keys import (
    AppKeyStore,
    KeyAuthorityConfig,
    KeyAuthorityError,
    parse_key_authority,
)

DAY = 86400.0
T0 = 1_800_000_000.0


def actor(oid, *groups):
    return SimpleNamespace(principal=oid, oid=oid, groups=tuple(groups), kind="user")


ALICE, BOB, JAD = actor("alice", "staff"), actor("bob", "staff"), actor("jad")
OUTSIDER = actor("eve", "visitors")


def make_config(**over):
    raw = {
        "store": "unused",
        "eligible_groups": ["staff"],
        "approvers": {"oids": ["jad"], "groups": []},
        "base_models": ["private"],
        "approvable_models": ["external-ca", "external-any"],
        "departments": ["finance", "tax"],
    }
    raw.update(over)
    return parse_key_authority(raw, lambda _where, p: p)


@pytest.fixture
def store(tmp_path):
    s = AppKeyStore(tmp_path / "keys" / "app_keys.db", make_config())
    yield s
    s.close()


def req(store, who=ALICE, now=T0, **over):
    body = {"name": "ocr", "purpose": "receipts", "department": "finance"}
    body.update(over)
    return store.request(who, now=now, **body)


# --- config -----------------------------------------------------------------


def test_config_defaults_and_validation():
    cfg = make_config()
    assert isinstance(cfg, KeyAuthorityConfig)
    assert (cfg.ttl_default_days, cfg.ttl_max_days) == (90, 90)
    assert cfg.key_prefix == "rk-app-"
    for bad in (
        {"ttl_days": {"default": 100, "max": 90}},
        {"ttl_days": {"default": 0, "max": 90}},
        {"base_models": []},
        {"approvable_models": ["private"]},  # overlaps base
        {"unknown_field": 1},
        {"key_prefix": "sk-"},
        {"approvers": {"oids": [], "groups": []}},
    ):
        with pytest.raises(Exception):
            make_config(**bad)


# --- issue ------------------------------------------------------------------


def test_base_model_key_is_active_at_once_and_secret_shown_once(store):
    rec, secret = req(store)
    assert rec.state == "active" and secret.startswith("rk-app-")
    assert rec.last4 == secret[-4:]
    assert rec.models == ("private",)
    assert rec.expires_at == T0 + 90 * DAY
    # reading it back never returns the secret
    assert store.get(rec.id, ALICE, now=T0)[0].last4 == secret[-4:]
    assert not hasattr(store.get(rec.id, ALICE, now=T0)[0], "secret")


def test_only_hash_and_last4_are_stored(store, tmp_path):
    rec, secret = req(store)
    store.close()
    raw = (tmp_path / "keys" / "app_keys.db").read_bytes()
    wal = tmp_path / "keys" / "app_keys.db-wal"
    if wal.exists():
        raw += wal.read_bytes()
    assert secret.encode() not in raw
    digest = hashlib.sha256(secret.encode()).digest()
    conn = sqlite3.connect(tmp_path / "keys" / "app_keys.db")
    (stored,) = conn.execute("SELECT key_sha256 FROM app_keys WHERE id=?", (rec.id,)).fetchone()
    assert bytes(stored) == digest
    cols = [r[1] for r in conn.execute("PRAGMA table_info(app_keys)")]
    assert not {"secret", "key", "token"} & set(cols)


def test_store_file_is_private(store, tmp_path):
    import os
    import stat

    mode = stat.S_IMODE(os.stat(tmp_path / "keys" / "app_keys.db").st_mode)
    assert mode & 0o077 == 0


def test_expiry_above_max_is_422_and_not_clamped(store):
    with pytest.raises(KeyAuthorityError) as e:
        req(store, expires_in_days=91)
    assert (e.value.status, e.value.code) == (422, "ttl_exceeds_max")
    rec, _ = req(store, name="short", expires_in_days=30)
    assert rec.expires_at == T0 + 30 * DAY
    with pytest.raises(KeyAuthorityError) as e:
        req(store, name="zero", expires_in_days=0)
    assert e.value.code == "invalid_request"


def test_validation_errors(store):
    cases = [
        ({"models": ["nope"], "reason": "x"}, 422, "unknown_model"),
        ({"models": ["external-ca"]}, 422, "reason_required"),
        ({"department": "legal"}, 422, "unknown_department"),
        ({"name": ""}, 422, "invalid_request"),
        ({"name": "bad/name"}, 422, "invalid_request"),
        ({"models": ["private"], "reason": "x"}, 422, "unknown_model"),  # base is implied
    ]
    for over, status, code in cases:
        with pytest.raises(KeyAuthorityError) as e:
            req(store, **over)
        assert (e.value.status, e.value.code) == (status, code), over


def test_only_eligible_callers_may_request(store):
    with pytest.raises(KeyAuthorityError) as e:
        req(store, who=OUTSIDER)
    assert (e.value.status, e.value.code) == (403, "not_eligible")


def test_name_unique_per_owner_among_live_keys(store):
    rec, _ = req(store)
    with pytest.raises(KeyAuthorityError) as e:
        req(store)
    assert (e.value.status, e.value.code) == (409, "name_taken")
    req(store, who=BOB)  # another owner may reuse it
    store.revoke(rec.id, ALICE, now=T0)
    req(store)  # a revoked key frees the name


def test_per_owner_limits():
    cfg = make_config(limits={"max_active_per_owner": 2, "max_pending_per_owner": 1})
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        s = AppKeyStore(f"{d}/k.db", cfg)
        req(s, name="a")
        req(s, name="b")
        with pytest.raises(KeyAuthorityError) as e:
            req(s, name="c")
        assert (e.value.status, e.value.code) == (409, "too_many_active")
        req(s, who=BOB, name="p1", models=["external-ca"], reason="r")
        with pytest.raises(KeyAuthorityError) as e:
            req(s, who=BOB, name="p2", models=["external-ca"], reason="r")
        assert e.value.code == "too_many_pending"
        s.close()


# --- resolve (data plane) ---------------------------------------------------


def test_resolve_yields_owner_bound_principal(store):
    rec, secret = req(store)
    p = store.resolve(secret, now=T0 + 1)
    assert p.principal == f"app/alice/{rec.id}"
    assert p.kind == "service" and p.allowed_models == ("private",)
    assert "dept-finance" in p.groups
    assert store.resolve("rk-app-nope", now=T0) is None
    assert store.resolve("", now=T0) is None


def test_expired_key_is_refused_and_listed_expired(store):
    rec, secret = req(store)
    assert store.resolve(secret, now=T0 + 90 * DAY - 1) is not None
    assert store.resolve(secret, now=T0 + 90 * DAY) is None
    assert store.get(rec.id, ALICE, now=T0 + 91 * DAY)[1] == "expired"


def test_revoked_key_is_refused_at_once(store):
    rec, secret = req(store)
    assert store.resolve(secret, now=T0) is not None
    out = store.revoke(rec.id, ALICE, now=T0 + 5)
    assert out.state == "revoked"
    assert store.resolve(secret, now=T0 + 6) is None


# --- approval flow ----------------------------------------------------------


def pending(store, **over):
    rec, secret = req(store, models=["external-ca"], reason="long context", **over)
    return rec, secret


def test_extra_models_wait_for_approval_without_secret(store):
    rec, secret = pending(store)
    assert rec.state == "pending" and secret is None and rec.last4 is None
    assert rec.requested_models == ("external-ca",) and rec.models == ("private",)


def test_approve_then_claim_shows_secret_once(store):
    rec, _ = pending(store)
    appr = store.approve(rec.id, JAD, note="ok", now=T0 + 10)
    assert appr.state == "approved" and appr.decided_by == "jad"
    assert appr.models == ("private", "external-ca")
    claimed, secret = store.claim(rec.id, ALICE, now=T0 + 20)
    assert claimed.state == "active" and secret.startswith("rk-app-")
    assert claimed.expires_at == T0 + 20 + 90 * DAY
    p = store.resolve(secret, now=T0 + 21)
    assert p.allowed_models == ("private", "external-ca")
    with pytest.raises(KeyAuthorityError) as e:
        store.claim(rec.id, ALICE, now=T0 + 30)
    assert (e.value.status, e.value.code) == (409, "bad_state")


def test_approver_may_narrow_models(store):
    rec, _ = req(
        store, models=["external-ca", "external-any"], reason="r", name="two"
    )
    out = store.approve(rec.id, JAD, models=["external-ca"], now=T0)
    assert out.models == ("private", "external-ca")
    with pytest.raises(KeyAuthorityError) as e:
        rec2, _ = req(store, models=["external-ca"], reason="r", name="three")
        store.approve(rec2.id, JAD, models=["external-any"], now=T0)
    assert e.value.code == "invalid_request"


def test_unapproved_or_refused_keys_never_resolve_or_claim(store):
    rec, _ = pending(store)
    with pytest.raises(KeyAuthorityError) as e:
        store.claim(rec.id, ALICE, now=T0)
    assert e.value.code == "bad_state"
    out = store.refuse(rec.id, JAD, reason="no need", now=T0 + 1)
    assert out.state == "refused" and out.decision_note == "no need"
    with pytest.raises(KeyAuthorityError):
        store.claim(rec.id, ALICE, now=T0 + 2)
    with pytest.raises(KeyAuthorityError):
        store.approve(rec.id, JAD, now=T0 + 3)


def test_refuse_needs_a_reason(store):
    rec, _ = pending(store)
    with pytest.raises(KeyAuthorityError) as e:
        store.refuse(rec.id, JAD, reason="", now=T0)
    assert e.value.code == "invalid_request"


def test_only_approvers_decide_and_never_on_their_own_key(store):
    rec, _ = pending(store)
    for who in (ALICE, BOB):
        with pytest.raises(KeyAuthorityError) as e:
            store.approve(rec.id, who, now=T0)
        assert (e.value.status, e.value.code) == (403, "not_approver")
        with pytest.raises(KeyAuthorityError) as e:
            store.refuse(rec.id, who, reason="x", now=T0)
        assert e.value.code == "not_approver"
    own, _ = req(
        store, who=actor("jad", "staff"), name="mine", models=["external-ca"], reason="r"
    )
    with pytest.raises(KeyAuthorityError) as e:
        store.approve(own.id, JAD, now=T0)
    assert (e.value.status, e.value.code) == (403, "self_approval")
    with pytest.raises(KeyAuthorityError) as e:
        store.refuse(own.id, JAD, reason="x", now=T0)
    assert e.value.code == "self_approval"


def test_approver_by_group():
    import tempfile

    cfg = make_config(approvers={"oids": [], "groups": ["key-admins"]})
    with tempfile.TemporaryDirectory() as d:
        s = AppKeyStore(f"{d}/k.db", cfg)
        rec, _ = pending(s)
        s.approve(rec.id, actor("carol", "key-admins"), now=T0)
        s.close()


def test_only_owner_claims(store):
    rec, _ = pending(store)
    store.approve(rec.id, JAD, now=T0)
    with pytest.raises(KeyAuthorityError) as e:
        store.claim(rec.id, BOB, now=T0)
    assert (e.value.status, e.value.code) == (404, "not_found")
    with pytest.raises(KeyAuthorityError) as e:
        store.claim(rec.id, JAD, now=T0)
    assert e.value.status == 404


# --- renew ------------------------------------------------------------------


def test_renew_extends_from_now_within_max_and_keeps_secret(store):
    rec, secret = req(store, expires_in_days=10)
    out = store.renew(rec.id, ALICE, expires_in_days=90, now=T0 + 5 * DAY)
    assert out.expires_at == T0 + 5 * DAY + 90 * DAY
    assert store.resolve(secret, now=T0 + 50 * DAY) is not None
    with pytest.raises(KeyAuthorityError) as e:
        store.renew(rec.id, ALICE, expires_in_days=91, now=T0 + 5 * DAY)
    assert (e.value.status, e.value.code) == (422, "ttl_exceeds_max")


def test_renew_default_ttl_and_expired_grace(store):
    rec, secret = req(store, expires_in_days=10)
    late = T0 + 10 * DAY + 5 * DAY  # expired five days ago
    assert store.resolve(secret, now=late) is None
    out = store.renew(rec.id, ALICE, now=late)
    assert out.expires_at == late + 90 * DAY
    assert store.resolve(secret, now=late + 1) is not None
    rec2, _ = req(store, name="old", expires_in_days=1)
    with pytest.raises(KeyAuthorityError) as e:
        store.renew(rec2.id, ALICE, now=T0 + 1 * DAY + 31 * DAY)
    assert e.value.code == "bad_state"


def test_renew_only_owner_only_live_states(store):
    rec, _ = req(store)
    with pytest.raises(KeyAuthorityError) as e:
        store.renew(rec.id, BOB, now=T0)
    assert e.value.status == 404
    store.revoke(rec.id, ALICE, now=T0)
    with pytest.raises(KeyAuthorityError) as e:
        store.renew(rec.id, ALICE, now=T0)
    assert e.value.code == "bad_state"
    p, _ = pending(store, name="p")
    with pytest.raises(KeyAuthorityError) as e:
        store.renew(p.id, ALICE, now=T0)
    assert e.value.code == "bad_state"


# --- revoke / visibility ----------------------------------------------------


def test_revoke_by_owner_or_approver_not_others(store):
    a, sa = req(store)
    b, sb = req(store, name="b")
    with pytest.raises(KeyAuthorityError) as e:
        store.revoke(a.id, BOB, now=T0)
    assert e.value.status == 404
    store.revoke(a.id, ALICE, now=T0)
    store.revoke(b.id, JAD, now=T0)
    assert store.resolve(sa, now=T0) is None and store.resolve(sb, now=T0) is None
    with pytest.raises(KeyAuthorityError) as e:
        store.revoke(a.id, ALICE, now=T0)
    assert e.value.code == "bad_state"


def test_list_mine_all_and_pending(store):
    a, _ = req(store)
    b, _ = req(store, who=BOB, name="b")
    p, _ = req(store, who=BOB, name="p", models=["external-ca"], reason="r")
    assert [k.id for k, _ in store.list(ALICE, now=T0)] == [a.id]
    assert {k.id for k, _ in store.list(BOB, now=T0)} == {b.id, p.id}
    assert {k.id for k, _ in store.list(JAD, scope="all", now=T0)} == {a.id, b.id, p.id}
    assert [k.id for k, _ in store.list(JAD, scope="all", state="pending", now=T0)] == [p.id]
    with pytest.raises(KeyAuthorityError) as e:
        store.list(ALICE, scope="all", now=T0)
    assert (e.value.status, e.value.code) == (403, "not_approver")
    with pytest.raises(KeyAuthorityError) as e:
        store.get(a.id, BOB, now=T0)
    assert e.value.status == 404
    assert store.get(a.id, JAD, now=T0)[0].id == a.id


# --- events -----------------------------------------------------------------


def test_every_action_is_an_event_without_secret_or_digest(store, tmp_path):
    seen = []
    store.on_event = seen.append
    rec, secret = pending(store)
    store.approve(rec.id, JAD, now=T0 + 1)
    _, claimed_secret = store.claim(rec.id, ALICE, now=T0 + 2)
    store.renew(rec.id, ALICE, expires_in_days=30, now=T0 + 3)
    store.revoke(rec.id, JAD, now=T0 + 4)
    r2, _ = pending(store, name="two")
    store.refuse(r2.id, JAD, reason="no", now=T0 + 5)
    actions = [e["action"] for e in seen]
    assert actions == [
        "key.requested",
        "key.approved",
        "key.claimed",
        "key.renewed",
        "key.revoked",
        "key.requested",
        "key.refused",
    ]
    blob = repr(seen) + repr(store.events())
    assert claimed_secret not in blob
    assert hashlib.sha256(claimed_secret.encode()).hexdigest() not in blob
    assert hashlib.sha256(claimed_secret.encode()).digest().hex() not in blob
    assert seen[1]["actor"] == "jad" and seen[1]["key_id"] == rec.id
    assert [e["action"] for e in store.events()] == actions


def test_instant_issue_is_requested_and_issued(store):
    seen = []
    store.on_event = seen.append
    req(store)
    assert [e["action"] for e in seen] == ["key.requested", "key.issued"]


def test_events_are_append_only(store, tmp_path):
    req(store)
    store.close()
    conn = sqlite3.connect(tmp_path / "keys" / "app_keys.db")
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE app_key_events SET action='x'")
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM app_key_events")


def test_denied_is_recorded_for_known_actor_only_in_stream_for_anonymous(store):
    seen = []
    store.on_event = seen.append
    store.denied("not_eligible", actor_oid="eve", persist=True)
    store.denied("auth_invalid", actor_oid=None, persist=False)
    assert [e["action"] for e in seen] == ["key.denied", "key.denied"]
    assert [e["detail"]["code"] for e in store.events()] == ["not_eligible"]
