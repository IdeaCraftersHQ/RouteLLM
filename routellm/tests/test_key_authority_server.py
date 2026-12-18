"""Application keys through the real app: the `/v1` data plane and the `/admin/v1` API.

Each case boots the server in a child interpreter (cold imports are slow)
with an OIDC verifier over a local JWKS, a `key_authority:` section and
fake upstreams, then drives it with `TestClient`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from routellm.tests.audit_fixture import HMAC_KEY
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

REPO_ROOT = Path(__file__).resolve().parents[2]

_PREAMBLE = """
import json, os, sqlite3, sys, time
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from routellm.tests.fake_upstream import FakeUpstream

TMP = {tmp!r}
ISS, AUD = "https://idp.example.test/v2.0", "routellm-gateway"
priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
jwk = json.loads(RSAAlgorithm.to_jwk(priv.public_key())); jwk.update(kid="k1", use="sig")
open(TMP + "/jwks.json", "w").write(json.dumps({{"keys": [jwk]}}))
def tok(oid, *groups, aud=AUD, iss=ISS, exp=300):
    claims = dict(iss=iss, aud=aud, oid=oid, sub=oid, exp=int(time.time()) + exp)
    if groups:
        claims["groups"] = list(groups)
    return jwt.encode(claims, priv, algorithm="RS256", headers={{"kid": "k1"}})
ALICE, BOB, JAD, EVE = (tok("alice", "g-staff"), tok("bob", "g-staff"), tok("jad"),
                        tok("eve", "g-other"))

A, B = FakeUpstream("A"), FakeUpstream("B")
def ep(up):
    return {{"model": "openai/m", "api_base": up.base, "api_key_env": "FAKE_KEY",
            "tags": ["local", "jur:ca"], "extra": {{"max_retries": 0}}}}
def tier(side):
    return {{"router": "random", "threshold": 0.0, "strong": side, "weak": side}}
KA = {{
    "store": TMP + "/app/app_keys.db",
    "eligible_groups": ["staff"],
    "approvers": {{"oids": ["jad"]}},
    "base_models": ["private"],
    "approvable_models": ["external_ca"],
    "departments": ["finance"],
    "key_groups": ["app-keys"],
    "base_classes": [],
}}
KA.update({ka_extra!r})
cfg = {{
    "endpoints": {{"a": ep(A), "b": ep(B)}},
    "tiers": {{"default": tier("a"), "private": tier("a"), "external_ca": tier("b")}},
    "auth": {{"oidc": {{"issuer": ISS, "audience": AUD, "jwks_file": TMP + "/jwks.json",
                        "group_ids": {{"g-staff": "staff", "g-other": "other"}}}}}},
    "audit": {{"sink": "file", "path": TMP + "/audit/audit.jsonl",
               "hmac_key_file": TMP + "/audit.key"}},
}}
if {with_ka!r}:
    cfg["key_authority"] = KA
open(TMP + "/config.json", "w").write(json.dumps(cfg))
sys.argv = ["x", "--config", TMP + "/config.json", "--routers", "random"]
import routellm.openai_server as server
from fastapi.testclient import TestClient
app = server.create_app(server.ServerSettings.from_args(server.parse_args()))

def adm(client, method, path, token=None, body=None, raw=None):
    h = {{"Authorization": "Bearer " + token}} if token else {{}}
    kw = {{"content": raw, "headers": {{**h, "content-type": "application/json"}}}} \\
        if raw is not None else {{"json": body, "headers": h}}
    return client.request(method, "/admin/v1" + path, **kw)
CHAT = lambda model: {{"model": model, "messages": [{{"role": "user", "content": "hi"}}]}}
def chat(client, secret, model):
    return client.post("/v1/chat/completions", json=CHAT(model),
                       headers={{"Authorization": "Bearer " + secret}}).status_code
def events():
    try:
        return [json.loads(x) for x in open(TMP + "/audit/audit.jsonl").read().splitlines()]
    except FileNotFoundError:
        return []
def emit(obj):
    print("@@RESULT@@" + json.dumps(obj))

with TestClient(app, raise_server_exceptions=False) as client:
    server.CONTROLLER.resilience.config.max_retries = 0
    server.CONTROLLER.resilience.config.timeout_ms = 600_000
"""


def run(tmp_path, body, *, ka_extra=None, with_ka=True):
    (tmp_path / "audit.key").write_text(HMAC_KEY)
    (tmp_path / "audit.key").chmod(0o600)
    script = _PREAMBLE.format(tmp=str(tmp_path), ka_extra=ka_extra or {}, with_ka=with_ka)
    script += "\n".join("    " + ln for ln in body.strip("\n").splitlines()) + "\n"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": ".",
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "FAKE_KEY": "sk-fake",
        },
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(ln for ln in reversed(result.stdout.splitlines()) if "@@RESULT@@" in ln)
    return json.loads(line.split("@@RESULT@@", 1)[1])


@pytest.mark.slow
def test_admin_api_needs_a_verified_oidc_token_from_an_eligible_caller(tmp_path):
    out = run(
        tmp_path,
        """
r = lambda tk, **kw: adm(client, "GET", "/keys", tk, **kw)
secret = adm(client, "POST", "/keys", ALICE, {"name": "n", "purpose": "p"}).json()["secret"]
emit({
  "none": [r(None).status_code, r(None).json()["error"]["code"]],
  "rk_key": [r(secret).status_code, r(secret).json()["error"]["code"]],
  "garbage": [r("eyJhbGciOiJSUzI1NiJ9.e30.xx").status_code,
              r("eyJhbGciOiJSUzI1NiJ9.e30.xx").json()["error"]["code"]],
  "bad_aud": [r(tok("alice", "g-staff", aud="other")).status_code],
  "bad_iss": [r(tok("alice", "g-staff", iss="https://evil.test")).status_code],
  "expired": [r(tok("alice", "g-staff", exp=-10)).status_code],
  "not_eligible": [r(EVE).status_code, r(EVE).json()["error"]["code"]],
  "ok": r(ALICE).status_code,
  "approver_ok_without_group": r(JAD).status_code,
})
""",
    )
    assert out["none"] == [401, "auth_required"]
    assert out["rk_key"] == [401, "auth_oidc_required"]
    assert out["garbage"] == [401, "auth_invalid"]
    assert out["bad_aud"] == [401] and out["bad_iss"] == [401] and out["expired"] == [401]
    assert out["not_eligible"] == [403, "not_eligible"]
    assert out["ok"] == 200 and out["approver_ok_without_group"] == 200


@pytest.mark.slow
def test_admin_routes_do_not_exist_without_the_section(tmp_path):
    out = run(
        tmp_path,
        """
emit({"s": adm(client, "GET", "/keys", ALICE).status_code,
      "models": client.get("/v1/models", headers={"Authorization": "Bearer " + ALICE}).status_code})
""",
        with_ka=False,
    )
    assert out == {"s": 404, "models": 200}


@pytest.mark.slow
def test_base_key_issued_at_once_and_enforced_on_the_data_plane(tmp_path):
    out = run(
        tmp_path,
        """
r = adm(client, "POST", "/keys", ALICE,
        {"name": "ocr", "purpose": "receipts", "department": "finance"})
j = r.json(); secret = j["secret"]
emit({
  "status": r.status_code, "state": j["key"]["state"], "once": j["shown_once"],
  "prefix": secret[:7], "last4": j["key"]["last4"] == secret[-4:],
  "models": j["key"]["models"],
  "listing": [k["id"] for k in adm(client, "GET", "/keys", ALICE).json()["keys"]] == [j["key"]["id"]],
  "again_has_secret": "secret" in adm(client, "GET", "/keys/" + j["key"]["id"], ALICE).json(),
  "models_route": client.get("/v1/models", headers={"Authorization": "Bearer " + secret}).status_code,
  "private": chat(client, secret, "private"),
  "external": chat(client, secret, "external_ca"),
  "default": chat(client, secret, "default"),
  "hits": [len(A.hits), len(B.hits)],
  "ev": [(e.get("principal"), e.get("status")) for e in events() if e.get("route") == "chat"],
  "id": j["key"]["id"],
})
""",
    )
    assert out["status"] == 201 and out["state"] == "active" and out["once"] is True
    assert out["prefix"] == "rk-app-" and out["last4"] and out["models"] == ["private"]
    assert out["listing"] and not out["again_has_secret"]
    assert out["models_route"] == 200
    assert out["private"] == 200
    assert out["external"] == 403  # a refusal is final: nothing is tried elsewhere
    assert out["default"] == 403
    assert out["hits"] == [1, 0]
    assert [f"app/alice/{out['id']}", 200] in [list(e) for e in out["ev"]]


@pytest.mark.slow
def test_extra_models_need_approval_then_claim(tmp_path):
    out = run(
        tmp_path,
        """
body = {"name": "big", "purpose": "long docs", "models": ["external_ca"],
        "reason": "needs a long context"}
r = adm(client, "POST", "/keys", ALICE, body); kid = r.json()["key"]["id"]
res = {"status": r.status_code, "state": r.json()["key"]["state"], "secret": "secret" in r.json()}
res["claim_early"] = adm(client, "POST", f"/keys/{kid}/claim", ALICE).status_code
res["pending_for_approver"] = [k["id"] for k in
    adm(client, "GET", "/keys?scope=all&state=pending", JAD).json()["keys"]] == [kid]
res["pending_for_other"] = adm(client, "GET", "/keys?scope=all", BOB).status_code
res["owner_approves"] = adm(client, "POST", f"/keys/{kid}/approve", ALICE, {}).status_code
res["bob_sees"] = adm(client, "GET", f"/keys/{kid}", BOB).status_code
res["approve"] = adm(client, "POST", f"/keys/{kid}/approve", JAD, {"note": "ok"}).json()["key"]["state"]
res["claim_by_bob"] = adm(client, "POST", f"/keys/{kid}/claim", BOB).status_code
c = adm(client, "POST", f"/keys/{kid}/claim", ALICE); secret = c.json()["secret"]
res["claim"] = [c.status_code, c.json()["key"]["state"], c.json()["key"]["models"]]
res["claim_twice"] = adm(client, "POST", f"/keys/{kid}/claim", ALICE).status_code
res["external"] = chat(client, secret, "external_ca")
res["private"] = chat(client, secret, "private")
r2 = adm(client, "POST", "/keys", BOB, {**body, "name": "nope"}); k2 = r2.json()["key"]["id"]
res["refuse_no_reason"] = adm(client, "POST", f"/keys/{k2}/refuse", JAD, {}).status_code
res["refuse"] = adm(client, "POST", f"/keys/{k2}/refuse", JAD, {"reason": "not needed"}).json()["key"]["state"]
res["claim_refused"] = adm(client, "POST", f"/keys/{k2}/claim", BOB).status_code
emit(res)
""",
    )
    assert (out["status"], out["state"], out["secret"]) == (202, "pending", False)
    assert out["claim_early"] == 409 and out["pending_for_approver"] is True
    assert out["pending_for_other"] == 403 and out["owner_approves"] == 403
    assert out["bob_sees"] == 404 and out["claim_by_bob"] == 404
    assert out["approve"] == "approved"
    assert out["claim"] == [200, "active", ["private", "external_ca"]]
    assert out["claim_twice"] == 409
    assert (out["external"], out["private"]) == (200, 200)
    assert out["refuse_no_reason"] == 422 and out["refuse"] == "refused"
    assert out["claim_refused"] == 409


@pytest.mark.slow
def test_expiry_and_revocation_end_access_at_once_and_renew_restores_it(tmp_path):
    out = run(
        tmp_path,
        """
r = adm(client, "POST", "/keys", ALICE, {"name": "k", "purpose": "p"})
kid, secret = r.json()["key"]["id"], r.json()["secret"]
res = {"before": chat(client, secret, "private")}
db = sqlite3.connect(TMP + "/app/app_keys.db")
db.execute("UPDATE app_keys SET expires_at = ? WHERE id = ?", (time.time() - 60, kid)); db.commit()
res["expired"] = chat(client, secret, "private")
res["state"] = adm(client, "GET", f"/keys/{kid}", ALICE).json()["key"]["state"]
rn = adm(client, "POST", f"/keys/{kid}/renew", ALICE, {"expires_in_days": 30})
res["renew"] = rn.status_code
res["renewed"] = chat(client, secret, "private")
res["renew_over"] = [adm(client, "POST", f"/keys/{kid}/renew", ALICE, {"expires_in_days": 91}).status_code,
    adm(client, "POST", f"/keys/{kid}/renew", ALICE, {"expires_in_days": 91}).json()["error"]["code"]]
res["revoke_other"] = adm(client, "POST", f"/keys/{kid}/revoke", BOB).status_code
res["revoke"] = adm(client, "POST", f"/keys/{kid}/revoke", ALICE).json()["key"]["state"]
res["revoked"] = chat(client, secret, "private")
res["renew_revoked"] = adm(client, "POST", f"/keys/{kid}/renew", ALICE, {}).status_code
emit(res)
""",
    )
    assert out["before"] == 200 and out["expired"] == 401 and out["state"] == "expired"
    assert out["renew"] == 200 and out["renewed"] == 200
    assert out["renew_over"] == [422, "ttl_exceeds_max"]
    assert out["revoke_other"] == 404 and out["revoke"] == "revoked"
    assert out["revoked"] == 401 and out["renew_revoked"] == 409


@pytest.mark.slow
def test_request_validation_and_body_cap(tmp_path):
    out = run(
        tmp_path,
        """
post = lambda b, **kw: adm(client, "POST", "/keys", ALICE, b, **kw)
res = {
  "ttl": [post({"name": "a", "purpose": "p", "expires_in_days": 91}).status_code,
          post({"name": "a", "purpose": "p", "expires_in_days": 91}).json()["error"]["code"]],
  "model": post({"name": "a", "purpose": "p", "models": ["zzz"], "reason": "r"}).json()["error"]["code"],
  "reason": post({"name": "a", "purpose": "p", "models": ["external_ca"]}).json()["error"]["code"],
  "dept": post({"name": "a", "purpose": "p", "department": "legal"}).json()["error"]["code"],
  "extra_field": post({"name": "a", "purpose": "p", "owner": "bob"}).status_code,
  "not_json": post(None, raw="{nope").status_code,
  "big": post(None, raw=json.dumps({"name": "a", "purpose": "x" * 20000})).status_code,
}
post({"name": "dup", "purpose": "p"})
res["dup"] = post({"name": "dup", "purpose": "p"}).status_code
res["options"] = adm(client, "GET", "/options", ALICE).json()
emit(res)
""",
    )
    assert out["ttl"] == [422, "ttl_exceeds_max"]
    assert (out["model"], out["reason"], out["dept"]) == (
        "unknown_model",
        "reason_required",
        "unknown_department",
    )
    assert out["extra_field"] == 422 and out["not_json"] == 422 and out["big"] == 413
    assert out["dup"] == 409
    opts = out["options"]
    assert opts["base_models"] == ["private"] and opts["approvable_models"] == ["external_ca"]
    assert opts["ttl_days"] == {"default": 90, "max": 90} and opts["departments"] == ["finance"]


@pytest.mark.slow
def test_admin_audit_records_every_action_without_secret_digest_or_token(tmp_path):
    out = run(
        tmp_path,
        """
r = adm(client, "POST", "/keys", ALICE, {"name": "a", "purpose": "p"})
secret, kid = r.json()["secret"], r.json()["key"]["id"]
p = adm(client, "POST", "/keys", ALICE, {"name": "b", "purpose": "p", "models": ["external_ca"],
        "reason": "r"}).json()["key"]["id"]
adm(client, "POST", f"/keys/{p}/approve", JAD, {})
s2 = adm(client, "POST", f"/keys/{p}/claim", ALICE).json()["secret"]
adm(client, "POST", f"/keys/{kid}/renew", ALICE, {"expires_in_days": 10})
adm(client, "POST", f"/keys/{kid}/revoke", ALICE)
adm(client, "GET", "/keys", EVE)
adm(client, "GET", "/keys", None)
raw = open(TMP + "/audit/audit.jsonl").read()
import hashlib
secrets = [secret, s2]
leak = [s in raw or hashlib.sha256(s.encode()).hexdigest() in raw for s in secrets]
tokens = [t in raw for t in (ALICE, JAD, EVE)]
adminev = [e for e in events() if e.get("type") == "admin"]
emit({"actions": [e["action"] for e in adminev], "leak": leak, "tokens": tokens,
      "actors": sorted({e["actor"] for e in adminev if e["actor"]}),
      "denied": [e["detail"]["code"] for e in adminev if e["action"] == "key.denied"]})
""",
    )
    assert out["actions"] == [
        "key.requested", "key.issued",
        "key.requested",
        "key.approved", "key.claimed",
        "key.renewed", "key.revoked",
        "key.denied", "key.denied",
    ]  # fmt: skip
    assert out["leak"] == [False, False] and out["tokens"] == [False, False, False]
    assert out["actors"] == ["alice", "eve", "jad"]
    assert out["denied"] == ["not_eligible", "auth_required"]


@pytest.mark.slow
def test_key_authority_needs_oidc_and_refuses_clear_misconfiguration(tmp_path):
    from routellm.auth import build_auth
    from routellm.config import ConfigError

    ka = {
        "store": str(tmp_path / "k.db"),
        "eligible_groups": ["staff"],
        "approvers": {"oids": ["jad"]},
        "base_models": ["private"],
    }
    with pytest.raises(ConfigError, match="oidc"):
        build_auth({"auth": {"keys_file": str(tmp_path / "x")}, "key_authority": ka}, None)
    with pytest.raises(ConfigError, match="auth"):
        build_auth({"key_authority": ka}, None)
