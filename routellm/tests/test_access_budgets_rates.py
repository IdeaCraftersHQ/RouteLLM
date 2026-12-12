"""Spend ledger, group/user pool budgets, cross-worker RPM/TPM, pricing, and access wiring."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from routellm import config as cfg
from routellm import cost, pairing
from routellm.access import AccessResolver, build_access
from routellm.auth import Principal
from routellm.config import ConfigError
from routellm.endpoints import EndpointRegistry, Price
from routellm.layer_pins import PINNED_KEYS
from routellm.quota import Quota, QuotaConfig, build_quota
from routellm.quota_store import QuotaStore
from routellm.request_class import RequestClassRefusal, declare
from routellm.server_config import SERVER_SECTIONS
from routellm.tests.access_policy_world import (
    CLOUD_TIERS,
    CRED_ENV,
    ENDPOINTS,
    LOCAL_TIERS,
    TIERS,
    classes,
    run,
)
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

REPO_ROOT = Path(__file__).resolve().parents[2]
slow = pytest.mark.slow


def _at(*parts: int) -> float:
    return datetime(*parts, tzinfo=UTC).timestamp()


class _Clock:
    def __init__(self, now: float):
        self.now = now

    def __call__(self) -> float:
        return self.now


# --- poly-aim overlay & non-token unit pricing ---------------------------------------------------


def test_fetch_catalog_uses_default_overlay(monkeypatch):
    seen: list[dict[str, object]] = []

    class FakeRegistry:
        def __init__(self, *args, **kwargs):
            seen.append(kwargs)

        async def models(self):
            return [
                SimpleNamespace(
                    provider="openai",
                    id="gpt-4o",
                    cost=SimpleNamespace(input=2.5, output=10.0),
                    tool_call=True,
                    reasoning=False,
                    limit=SimpleNamespace(context=128000, output=16384),
                    release_date="2024-05-13",
                    modalities=None,
                )
            ]

    monkeypatch.setattr(pairing, "_import_aim", lambda: SimpleNamespace(Registry=FakeRegistry))
    records = pairing._fetch_catalog()
    assert seen == [{"overlay": "default"}]
    assert len(records) == 1 and records[0].cost_input == 2.5


def test_price_unit_rates_and_price_units():
    with pytest.raises(ValueError, match="output"):
        Price(input=1.0)
    p = Price(per_image=0.04, per_second=0.006, per_1m_chars=15.0, per_page=0.002)
    assert (p.input, p.output) == (0.0, 0.0)

    reg = EndpointRegistry.from_config(
        {
            "endpoints": {
                "img": {"model": "openai/gpt-image-1", "price": {"per_image": 0.04}},
                "tts": {
                    "model": "openai/tts-1",
                    "price": {"per_second": 0.005, "per_1m_chars": 15.0, "per_page": 0.002},
                },
                "free_ep": {"model": "ollama_chat/qwen", "free": True},
                "unpriced": {"model": "ollama_chat/llama"},
            }
        }
    )
    assert cost.price_units("img", reg, images=3) == pytest.approx(0.12)
    assert cost.price_units("img", reg, seconds=5.0) is None
    assert cost.price_units("tts", reg, seconds=10.0, chars=500_000, pages=4) == pytest.approx(
        10.0 * 0.005 + 7.5 + 0.008
    )
    assert cost.price_units("free_ep", reg, images=5, pages=2) == 0.0
    assert cost.price_units("unpriced", reg, images=1) is None
    assert cost.price_units(None, reg, images=1) is None
    rates = cost.unit_price("img", reg, {})
    assert rates is not None and rates.per_image == 0.04


# --- layer pinning & server config sections ------------------------------------------------------


def test_access_and_credentials_are_server_sections_and_pinned(tmp_path, monkeypatch):
    assert {"access", "credentials"} <= set(SERVER_SECTIONS)
    assert {"access", "credentials"} <= set(PINNED_KEYS)

    work = tmp_path / "home" / "repo"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    monkeypatch.delenv("ROUTELLM_NO_USER_CONFIG", raising=False)

    system = Path(cfg.SYSTEM_PATH)
    system.parent.mkdir(parents=True, exist_ok=True)
    system.write_text(
        yaml.safe_dump({"policy": "/etc/routellm/policy.yaml", "endpoints": {}}), encoding="utf-8"
    )
    project = work / ".routellm.yaml"
    for key, payload in (
        ("access", {"default": {"deny": {"providers": ["openai"]}}}),
        ("credentials", {"openai/x": {"api_key_env": "OPENAI_API_KEY"}}),
    ):
        project.write_text(yaml.safe_dump({key: payload}), encoding="utf-8")
        with pytest.raises(ConfigError, match=f"`{key}`"):
            cfg.load_config(interpolate=False)


# --- QuotaStore v2 migration, budgets, pools, spend_ledger, and multi-worker config --------------


def test_quota_store_migrates_legacy_rate_window_and_tracks_spend_ledger(tmp_path):
    db = tmp_path / "q" / "quota.db"
    db.parent.mkdir(mode=0o700)
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE usage (
            principal TEXT NOT NULL, period TEXT NOT NULL,
            requests INTEGER NOT NULL DEFAULT 0, tokens_in INTEGER NOT NULL DEFAULT 0,
            tokens_out INTEGER NOT NULL DEFAULT 0, cost_usd REAL NOT NULL DEFAULT 0,
            unpriced INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (principal, period)
        );
        CREATE TABLE rate_window (
            principal TEXT PRIMARY KEY, minute INTEGER NOT NULL, requests INTEGER NOT NULL
        );
        INSERT INTO rate_window (principal, minute, requests) VALUES ('u1', 100, 1);
        """
    )
    conn.commit()
    conn.close()
    db.chmod(0o600)

    store = QuotaStore(db)
    assert "tokens" in {row[1] for row in store._run("PRAGMA table_info(rate_window)", ())}
    assert store.admit_rate("u1", 100, rpm=2, tpm=50, estimated_tokens=20) is None
    assert store.admit_rate("u1", 100, rpm=2, tpm=50, estimated_tokens=10) == "rpm"

    for tin, tout, usd in ((100, 50, 0.25), (200, 100, 0.50)):
        store.record_spend(
            period="2026-12",
            principal="alice",
            kind="user",
            groups=("sales", "alpha"),
            provider="openai",
            credential="openai/marketing",
            endpoint="img_mkt",
            tokens_in=tin,
            tokens_out=tout,
            cost_usd=usd,
        )
    (row,) = store.spend_rows(period="2026-12", principal="alice")
    assert (row.principal, row.kind, row.groups_csv) == ("alice", "user", "alpha,sales")
    assert (row.provider, row.credential, row.endpoint) == ("openai", "openai/marketing", "img_mkt")
    assert (row.requests, row.tokens_in, row.tokens_out, row.unpriced) == (2, 300, 150, 0)
    assert row.cost_usd == pytest.approx(0.75)
    store.close()


def test_group_pool_spillover_no_own_budget_and_final_block(tmp_path):
    access = build_access(
        {
            "access": {
                "groups": {
                    "soft_usd": {"budget": {"usd": 1.0}},
                    "soft_tok": {"budget": {"tokens": 100}},
                    "hard_req": {"budget": {"requests": 2, "final": True}},
                },
                "users": {
                    "alice": {"budget": {"usd": 2.0}},
                    "bob": {},
                    "carol": {"budget": {"requests": 10}},
                },
            }
        }
    )
    assert isinstance(access, AccessResolver)
    clock = _Clock(_at(2026, 12, 10, 12, 0, 0))
    q = Quota(QuotaStore(tmp_path / "q" / "quota.db"), {}, clock=clock, access=access)

    alice = Principal("alice", kind="user", groups=("soft_usd",))
    bob = Principal("bob", kind="user", groups=("soft_tok",))
    carol = Principal("carol", kind="user", groups=("hard_req",))

    # Non-final USD pool exhausted at 1.0 -> spills to own budget (2.0), blocked at 2.0.
    q.charge(alice, 10, 10, 1.0, endpoint="e", provider="openai", credential="openai/main")
    assert q.admit(alice) is None
    q.charge(alice, 10, 10, 1.0, endpoint="e", provider="openai", credential="openai/main")
    ref = q.admit(alice)
    assert ref is not None and ref.reason == "quota:budget" and ref.status == 429

    # Non-final token pool exhausted at 100 with NO own budget -> blocked by group pool.
    q.charge(bob, 60, 40, 0.01, endpoint="e")
    ref_bob = q.admit(bob)
    assert ref_bob is not None and ref_bob.reason == "quota:group_budget" and ref_bob.status == 429

    # Final request pool of 2 blocks immediately despite own budget of 10.
    q.charge(carol, 1, 1, 0.0)
    assert q.admit(carol) is None
    q.charge(carol, 1, 1, 0.0)
    ref_carol = q.admit(carol)
    assert ref_carol is not None and ref_carol.reason == "quota:group_budget"
    q.close()


def test_usd_only_budget_refuses_once_a_request_it_cannot_price_was_counted(tmp_path):
    access = build_access(
        {
            "access": {
                "users": {
                    "usd_only": {"budget": {"usd": 5.0}},
                    "with_requests": {"budget": {"usd": 5.0, "requests": 3}},
                },
                "groups": {"pool": {"budget": {"usd": 5.0, "final": True}}},
            }
        }
    )
    clock = _Clock(_at(2026, 12, 10, 12, 0, 0))
    q = Quota(QuotaStore(tmp_path / "q" / "quota.db"), {}, clock=clock, access=access)
    usd_only = Principal("usd_only", kind="user")
    counted = Principal("with_requests", kind="user")
    pooled = Principal("p", kind="user", groups=("pool",))

    assert q.admit(usd_only) is None
    q.charge(usd_only, 5, 5, None)  # upstream reported no usage: priced at nothing
    ref = q.admit(usd_only)
    assert ref is not None and ref.reason == "quota:budget" and ref.status == 429
    assert "unpriced" in ref.message and "requests" in ref.message

    # With `requests` alongside, the unpriced request is counted, not refused outright.
    for _ in range(3):
        assert q.admit(counted) is None
        q.charge(counted, 5, 5, None)
    ref = q.admit(counted)
    assert ref is not None and ref.reason == "quota:budget" and "3 requests" in ref.message

    # A usd-only final pool refuses its members the same way.
    q.charge(pooled, 5, 5, None)
    ref = q.admit(pooled)
    assert ref is not None and ref.reason == "quota:group_budget"

    # Priced traffic is unaffected.
    other = Principal("usd_only", kind="user")
    clock.now = _at(2027, 1, 2, 12, 0, 0)
    assert q.admit(other) is None
    q.charge(other, 5, 5, 0.5)
    assert q.admit(other) is None
    q.close()


def test_build_quota_multi_worker_refusal_and_single_process_memory(tmp_path):
    access_with_budget = build_access(
        {"access": {"default": {"budget": {"requests": 5}, "rate_limit": {"tpm": 500}}}}
    )
    with pytest.raises(ConfigError, match=r"quota\.path"):
        build_quota(QuotaConfig(), None, access=access_with_budget, workers=2)

    mem = build_quota(QuotaConfig(), None, access=access_with_budget, workers=1)
    assert mem is not None and mem.store.is_memory
    mem.close()

    access_plain = build_access({"access": {"default": {"deny": {"providers": ["xai"]}}}})
    db = tmp_path / "q" / "spend.db"
    q = build_quota(QuotaConfig(path=str(db)), None, access=access_plain, workers=2)
    assert q is not None and q.store.path == db and db.exists()
    q.close()


def test_tpm_admission_and_reconciliation(tmp_path):
    access = build_access({"access": {"default": {"rate_limit": {"rpm": 10, "tpm": 100}}}})
    clock = _Clock(_at(2026, 12, 10, 12, 0, 15))
    q = Quota(QuotaStore(tmp_path / "q" / "quota.db"), {}, clock=clock, access=access)
    u = Principal("u1", kind="user")

    too_big = q.admit(u, estimated_tokens=120)
    assert too_big is not None and too_big.reason == "quota:rate" and too_big.retry_after == 45

    assert q.admit(u, estimated_tokens=20) is None
    q.charge(u, 60, 30, 0.01, reserved_tokens=20, admit_minute=int(clock.now // 60))
    ref = q.admit(u, estimated_tokens=20)
    assert ref is not None and ref.reason == "quota:rate" and ref.retry_after == 45

    clock.now += 45
    assert q.admit(u, estimated_tokens=50) is None
    q.close()


@slow
def test_multiprocess_rpm_and_tpm_rate_limits_enforced_strictly(tmp_path):
    db = tmp_path / "q" / "shared.db"
    QuotaStore(db).close()
    worker = (
        "import json, sys\n"
        "from routellm.quota_store import QuotaStore\n"
        "db, mode, lim, est, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])\n"
        "s = QuotaStore(db)\n"
        "kw = {'rpm': lim} if mode == 'rpm' else {'tpm': lim, 'estimated_tokens': est}\n"
        "ok = sum(1 for _ in range(n) if s.admit_rate('shared-user', 500, **kw) is None)\n"
        "s.close()\n"
        "print(json.dumps({'ok': ok}))\n"
    )

    def _race(mode: str, limit: int, est: int, calls: int) -> int:
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", worker, str(db), mode, str(limit), str(est), str(calls)],
                cwd=REPO_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(4)
        ]
        total = 0
        for p in procs:
            out, err = p.communicate(timeout=SUBPROCESS_TIMEOUT)
            assert p.returncode == 0, err
            total += json.loads(out)["ok"]
        return total

    assert _race("rpm", 12, 0, 15) == 12
    assert _race("tpm", 150, 25, 10) == 6


def test_declare_honors_group_policy_grant_and_access_deny():
    from routellm.policy import parse_policy

    pol = parse_policy(
        {
            "classes": classes(a=["ocr"], c=["general", "ocr"]),
            "principals": {"sales": {"classes": ["c"]}, "eng": {"classes": ["a", "c"]}},
        },
        "p.yaml",
    )
    access = build_access(
        {
            "access": {
                "groups": {
                    "restricted": {"deny": {"classes": ["a"]}},
                    "granted": {"allow": {"classes": ["a"]}},
                }
            }
        }
    )
    oidc_user = Principal("alice@corp.test", kind="user", groups=("eng",))
    rc = declare(
        {"X-Data-Class": "a"}, None, oidc_user, pol, access_resolved=access.resolve(oidc_user)
    )
    assert rc.data_class == "a"

    blocked_user = Principal("bob@corp.test", kind="user", groups=("eng", "restricted"))
    with pytest.raises(RequestClassRefusal) as exc:
        declare(
            {"X-Data-Class": "a"},
            None,
            blocked_user,
            pol,
            access_resolved=access.resolve(blocked_user),
        )
    assert exc.value.status == 403

    svc_user = Principal("carol@corp.test", kind="user", groups=("granted",))
    rc2 = declare(
        {"X-Data-Class": "a"}, None, svc_user, pol, access_resolved=access.resolve(svc_user)
    )
    assert rc2.data_class == "a"


# --- End-to-end server wiring: spend_ledger, multi-key filtering, compare, embeddings, OIDC ------


@slow
def test_server_spend_ledger_multi_key_compare_embeddings_and_oidc(tmp_path):
    quota_db = tmp_path / "q" / "quota.db"
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = {**json.loads(RSAAlgorithm.to_jwk(priv.public_key())), "kid": "k1", "use": "sig"}
    jwks_path = tmp_path / "jwks.json"
    jwks_path.write_text(json.dumps({"keys": [jwk]}), encoding="utf-8")
    token_sales = jwt.encode(
        {
            "iss": "https://idp.example.test",
            "aud": "gw",
            "oid": "oid-alice",
            "sub": "alice",
            "upn": "alice@corp.test",
            "groups": ["grp-sales-id"],
            "exp": int(time.time()) + 300,
        },
        priv,
        algorithm="RS256",
        headers={"kid": "k1"},
    )

    body = f"""
r_mk = post("walkin", "multi_tier")
mk_auth = auth("multi_ep")
r_oidc = client.post("/v1/chat/completions", headers={{"Authorization": "Bearer {token_sales}", "X-Data-Class": "c"}}, json={{"model": "multi_tier", "messages": MESSAGES}})
r_cmp_denied = client.post("/v1/compare", headers=H(K["walkin"], **{{"X-Data-Class": "c"}}), json={{"models": ["or_evals", "or_main"], "messages": MESSAGES}})
r_cmp_ok = client.post("/v1/compare", headers=H(K["walkin"], **{{"X-Data-Class": "c"}}), json={{"models": ["gen_local", "or_main"], "messages": MESSAGES}})
r_emb_denied = client.post("/v1/embeddings", headers=H(K["interns"], **{{"X-Data-Class": "c"}}), json={{"model": "embed_ep", "input": "hi"}})
r_emb_tpm = client.post("/v1/embeddings", headers=H(K["sales"], **{{"X-Data-Class": "c"}}), json={{"model": "embed_ep", "input": "word " * 100}})
r_emb_ok = client.post("/v1/embeddings", headers=H(K["walkin"], **{{"X-Data-Class": "c"}}), json={{"model": "embed_ep", "input": "hi"}})
cols = ("principal", "kind", "groups_csv", "provider", "credential", "endpoint", "requests", "cost_usd")
rows = [{{k: getattr(r, k) for k in cols}} for r in server.app.state.quota.store.spend_rows()]
emit({{
    "mk": r_mk.status_code, "mk_auth": mk_auth, "oidc": r_oidc.status_code,
    "cmp_denied": r_cmp_denied.status_code, "cmp_ok": r_cmp_ok.status_code,
    "emb_denied": r_emb_denied.status_code,
    "emb_tpm": [r_emb_tpm.status_code, r_emb_tpm.headers.get("retry-after")],
    "emb_ok": r_emb_ok.status_code, "ledger": rows,
}})
"""
    endpoints = {
        **ENDPOINTS,
        "multi_ep": {
            "model": "openai/gpt-4o",
            "tags": ["cloud", "jur:us"],
            "credentials": ["openai/marketing", "openai/main"],
            "price": {"input": 1.0, "output": 2.0},
        },
        "embed_ep": {
            "model": "openai/text-embedding-3-small",
            "tags": ["local", "jur:ca", "provider:local", "cred:local"],
            "api_key_env": "CRED_LOCAL",
            "capabilities": {"embeddings": True},
            "price": {"input": 0.5, "output": 0.0},
        },
    }
    tiers = {
        **TIERS,
        "multi_tier": {
            "router": "random",
            "threshold": 0.0,
            "strong": "multi_ep",
            "weak": "multi_ep",
        },
    }
    out = run(
        tmp_path,
        body,
        endpoints=endpoints,
        tiers=tiers,
        policy={
            "classes": classes(a=LOCAL_TIERS, c=[*LOCAL_TIERS, *CLOUD_TIERS, "multi_tier"]),
            "principals": {
                "walkin": {"classes": ["c"]},
                "interns": {"classes": ["c"]},
                "sales": {"classes": ["c"]},
            },
        },
        config={
            "credentials": {
                "openai/marketing": {"api_key_env": "CRED_OPENAI_MARKETING"},
                "openai/main": {"api_key_env": "CRED_OPENAI_MAIN"},
            },
            "auth": {
                "keys_file": str(tmp_path / "keys.yaml"),
                "oidc": {
                    "issuer": "https://idp.example.test",
                    "audience": "gw",
                    "jwks_file": str(jwks_path),
                    "oid_claim": "upn",
                    "group_ids": {"grp-sales-id": "sales"},
                },
            },
            "quota": {"path": str(quota_db)},
            "comparison": {"enabled": True, "endpoint": True, "allow_untiered_compare": True},
            "access": {
                "default": {"deny": {"credentials": ["openai/marketing", "openrouter/evals"]}},
                "groups": {
                    "interns": {"deny": {"models": ["embed_ep"]}},
                    "sales": {
                        "allow": {"credentials": ["openai/marketing"]},
                        "rate_limit": {"tpm": 10},
                    },
                },
            },
        },
        groups={"interns": ["interns"], "sales": ["sales"]},
    )
    assert out["mk"] == 200 and out["mk_auth"][0] == f"Bearer {CRED_ENV['CRED_OPENAI_MAIN']}"
    assert (out["oidc"], out["cmp_denied"], out["cmp_ok"]) == (200, 403, 200)
    assert out["emb_denied"] == 403 and out["emb_ok"] == 200
    assert out["emb_tpm"][0] == 429 and out["emb_tpm"][1] is not None

    by_key = {(r["principal"], r["endpoint"], r["credential"]): r for r in out["ledger"]}
    assert ("walkin", "multi_ep", "openai/main") in by_key
    assert by_key[("walkin", "multi_ep", "openai/main")]["provider"] == "openai"
    assert by_key[("walkin", "multi_ep", "openai/main")]["cost_usd"] > 0
    alice_row = next(r for r in out["ledger"] if r["principal"] == "alice@corp.test")
    assert alice_row["kind"] == "user" and alice_row["groups_csv"] == "sales"
    assert alice_row["endpoint"] == "multi_ep"
    assert ("walkin", "embed_ep", "local/local") in by_key
