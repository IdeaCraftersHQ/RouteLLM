"""Local OIDC ID-token verification, JWKS caching, group overflow, and composite routing."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from jwt.algorithms import ECAlgorithm, RSAAlgorithm
from pydantic import ValidationError

from routellm import auth
from routellm.auth_oidc import GroupsOverflowError, OIDCConfig, OIDCResolver
from routellm.config import ConfigError
from routellm.tests.http_server import FakeHTTPServer
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

REPO_ROOT = Path(__file__).resolve().parents[2]
ISSUER = "https://idp.example.test/v2.0"
AUDIENCE = "routellm-gateway"


def _make_rsa(kid: str = "rsa-1"):
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(RSAAlgorithm.to_jwk(priv.public_key()))
    jwk["kid"] = kid
    jwk["use"] = "sig"
    return priv, jwk


def _make_ec(kid: str = "ec-1", curve=None):
    priv = ec.generate_private_key(curve or ec.SECP256R1())
    jwk = json.loads(ECAlgorithm.to_jwk(priv.public_key()))
    jwk["kid"] = kid
    jwk["use"] = "sig"
    return priv, jwk


def _write_jwks(path: Path, keys: list[dict]) -> Path:
    path.write_text(json.dumps({"keys": keys}), encoding="utf-8")
    return path


def _sign(priv, claims: dict, *, alg: str = "RS256", kid: str | None = "rsa-1") -> str:
    headers = {"kid": kid} if kid is not None else {}
    return jwt.encode(claims, priv, algorithm=alg, headers=headers)


def _base_claims(**overrides) -> dict:
    claims = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "oid": "user-oid-1",
        "sub": "sub-user-1",
        "exp": int(time.time()) + 300,
    }
    claims.update(overrides)
    return claims


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


# --- OIDCConfig validation ---------------------------------------------------


def test_oidc_config_rejects_unknown_fields_and_missing_jwks():
    with pytest.raises(ValidationError):
        OIDCConfig(issuer=ISSUER, audience=AUDIENCE)
    with pytest.raises(ValidationError):
        OIDCConfig(issuer=ISSUER, audience=AUDIENCE, jwks_file="k.json", extra_key=1)
    with pytest.raises(ConfigError):
        auth.build_auth({"auth": {"oidc": {"issuer": ISSUER, "audience": AUDIENCE}}}, None)


@pytest.mark.parametrize("bad_alg", ["none", "NONE", "HS256", "HS384", "HS512", "EdDSA", ""])
def test_oidc_config_forbids_none_hs_and_unknown_algorithms(bad_alg):
    with pytest.raises(ValidationError):
        OIDCConfig(
            issuer=ISSUER,
            audience=AUDIENCE,
            jwks_file="k.json",
            algorithms=[bad_alg],
        )


def test_oidc_config_accepts_all_asymmetric_algorithms():
    cfg = OIDCConfig(
        issuer=ISSUER,
        audience=AUDIENCE,
        jwks_file="k.json",
        algorithms=["RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "PS256"],
    )
    assert len(cfg.algorithms) == 7


@pytest.mark.parametrize(
    "url,ok",
    [
        ("https://login.example.com/keys", True),
        ("http://127.0.0.1:9999/jwks.json", True),
        ("http://localhost:8080/jwks", True),
        ("http://[::1]:8080/jwks", True),
        ("http://example.com/jwks.json", False),
        ("http://8.8.8.8/jwks.json", False),
        ("ftp://127.0.0.1/jwks.json", False),
        ("file:///etc/passwd", False),
    ],
)
def test_oidc_config_enforces_jwks_url_scheme_and_loopback(url, ok):
    if ok:
        cfg = OIDCConfig(issuer=ISSUER, audience=AUDIENCE, jwks_url=url)
        assert cfg.jwks_url == url
    else:
        with pytest.raises(ValidationError):
            OIDCConfig(issuer=ISSUER, audience=AUDIENCE, jwks_url=url)


# --- OIDCResolver verification -----------------------------------------------


def test_oidc_verifies_rsa_ps256_and_ec_tokens(tmp_path):
    rsa_priv, rsa_jwk = _make_rsa("rsa-1")
    ec_priv, ec_jwk = _make_ec("ec-1")
    jwks = _write_jwks(tmp_path / "jwks.json", [rsa_jwk, ec_jwk])

    cfg = OIDCConfig(
        issuer=ISSUER,
        audience=[AUDIENCE, "alt-aud"],
        jwks_file=str(jwks),
        algorithms=["RS256", "PS256", "ES256"],
        allowed_classes=["public", "internal"],
    )
    resolver = OIDCResolver(cfg)

    t_rs = _sign(rsa_priv, _base_claims(groups=["eng", "ml"]), alg="RS256", kid="rsa-1")
    p_rs = resolver.resolve(t_rs)
    assert p_rs == auth.Principal(
        principal="user-oid-1",
        profile=None,
        allowed_classes=("public", "internal"),
        kind="user",
        groups=("eng", "ml"),
        oid="user-oid-1",
    )

    t_ps = _sign(rsa_priv, _base_claims(aud="alt-aud", oid="user-ps"), alg="PS256", kid="rsa-1")
    p_ps = resolver.resolve(t_ps)
    assert p_ps is not None and p_ps.principal == "user-ps" and p_ps.oid == "user-ps"

    t_ec = _sign(ec_priv, _base_claims(oid="user-ec"), alg="ES256", kid="ec-1")
    p_ec = resolver.resolve(t_ec)
    assert p_ec is not None and p_ec.principal == "user-ec" and p_ec.kind == "user"


def test_oidc_rejects_bad_sig_iss_aud_exp_missing_oid_none_and_hs256(tmp_path):
    rsa_priv, rsa_jwk = _make_rsa("rsa-1")
    other_priv, _ = _make_rsa("rsa-1")
    jwks = _write_jwks(tmp_path / "jwks.json", [rsa_jwk])
    resolver = OIDCResolver(OIDCConfig(issuer=ISSUER, audience=AUDIENCE, jwks_file=str(jwks)))

    # Wrong signing key
    assert resolver.resolve(_sign(other_priv, _base_claims(), kid="rsa-1")) is None
    # Wrong issuer
    assert resolver.resolve(_sign(rsa_priv, _base_claims(iss="https://evil.test"))) is None
    # Wrong audience
    assert resolver.resolve(_sign(rsa_priv, _base_claims(aud="wrong-aud"))) is None
    # Expired
    assert resolver.resolve(_sign(rsa_priv, _base_claims(exp=int(time.time()) - 10))) is None
    # Missing exp
    no_exp = _base_claims()
    del no_exp["exp"]
    assert resolver.resolve(_sign(rsa_priv, no_exp)) is None
    # Missing oid with fallback_sub=False
    no_oid = _base_claims()
    del no_oid["oid"]
    assert resolver.resolve(_sign(rsa_priv, no_oid)) is None
    # Unknown kid
    assert resolver.resolve(_sign(rsa_priv, _base_claims(), kid="unknown-kid")) is None
    # Malformed token
    assert resolver.resolve("not-a-jwt") is None

    # alg=none unsigned token
    none_hdr = _b64url(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    none_pay = _b64url(json.dumps(_base_claims()).encode())
    assert resolver.resolve(f"{none_hdr}.{none_pay}.") is None

    # HS256 token signed with a shared secret
    hs_tok = jwt.encode(
        _base_claims(),
        "test-hmac-secret-at-least-32-bytes",
        algorithm="HS256",
        headers={"kid": "rsa-1"},
    )
    assert resolver.resolve(hs_tok) is None


def test_oidc_fallback_sub_when_oid_absent(tmp_path):
    rsa_priv, rsa_jwk = _make_rsa("rsa-1")
    jwks = _write_jwks(tmp_path / "jwks.json", [rsa_jwk])
    resolver = OIDCResolver(
        OIDCConfig(issuer=ISSUER, audience=AUDIENCE, jwks_file=str(jwks), fallback_sub=True)
    )

    no_oid = _base_claims()
    del no_oid["oid"]
    p = resolver.resolve(_sign(rsa_priv, no_oid))
    assert p is not None
    assert p.principal == "sub-user-1"
    assert p.oid == "sub-user-1"


def test_oidc_group_mapping_unmapped_policy_and_user_groups_merge(tmp_path):
    rsa_priv, rsa_jwk = _make_rsa("rsa-1")
    jwks = _write_jwks(tmp_path / "jwks.json", [rsa_jwk])

    # group_ids non-empty -> unmapped defaults to "drop"
    r_drop = OIDCResolver(
        OIDCConfig(
            issuer=ISSUER,
            audience=AUDIENCE,
            jwks_file=str(jwks),
            group_ids={"gid-1": "engineering", "gid-2": "sales"},
            user_groups={"user-oid-1": ["sales", "vip"]},
        )
    )
    tok = _sign(rsa_priv, _base_claims(groups=["gid-1", "gid-unknown", "gid-2"]))
    p = r_drop.resolve(tok)
    assert p is not None
    assert p.groups == ("engineering", "sales", "vip")

    # explicit unmapped_groups="keep"
    r_keep = OIDCResolver(
        OIDCConfig(
            issuer=ISSUER,
            audience=AUDIENCE,
            jwks_file=str(jwks),
            group_ids={"gid-1": "engineering"},
            unmapped_groups="keep",
        )
    )
    p2 = r_keep.resolve(tok)
    assert p2 is not None
    assert p2.groups == ("engineering", "gid-unknown", "gid-2")

    # group_ids empty + explicit unmapped_groups="drop"
    r_drop_all = OIDCResolver(
        OIDCConfig(
            issuer=ISSUER,
            audience=AUDIENCE,
            jwks_file=str(jwks),
            unmapped_groups="drop",
        )
    )
    p3 = r_drop_all.resolve(tok)
    assert p3 is not None
    assert p3.groups == ()


@pytest.mark.parametrize(
    "overflow_claims",
    [
        {"hasgroups": True},
        {"_claim_names": {"groups": "src1"}},
    ],
)
def test_oidc_groups_overflow_deny_fallback_and_user_groups_override(tmp_path, overflow_claims):
    rsa_priv, rsa_jwk = _make_rsa("rsa-1")
    jwks = _write_jwks(tmp_path / "jwks.json", [rsa_jwk])
    tok_unmapped = _sign(rsa_priv, _base_claims(oid="u-unmapped", **overflow_claims))
    tok_mapped = _sign(rsa_priv, _base_claims(oid="u-mapped", **overflow_claims))

    # Default on_groups_overflow="deny"
    r_deny = OIDCResolver(
        OIDCConfig(
            issuer=ISSUER,
            audience=AUDIENCE,
            jwks_file=str(jwks),
            user_groups={"u-mapped": ["finance", "leads"]},
        )
    )
    with pytest.raises(GroupsOverflowError):
        r_deny.resolve(tok_unmapped)

    p_mapped = r_deny.resolve(tok_mapped)
    assert p_mapped is not None
    assert p_mapped.groups == ("finance", "leads")

    # on_groups_overflow="fallback" -> empty groups for unmapped user
    r_fb = OIDCResolver(
        OIDCConfig(
            issuer=ISSUER,
            audience=AUDIENCE,
            jwks_file=str(jwks),
            on_groups_overflow="fallback",
            user_groups={"u-mapped": ["finance"]},
        )
    )
    p_fb = r_fb.resolve(tok_unmapped)
    assert p_fb is not None
    assert p_fb.groups == ()
    assert r_fb.resolve(tok_mapped).groups == ("finance",)


# --- JWKS URL caching & key rotation (loopback only) -------------------------


def test_oidc_jwks_url_caches_within_ttl_and_refreshes_on_expiry_and_rotation():
    priv1, jwk1 = _make_rsa("k1")
    priv2, jwk2 = _make_rsa("k2")
    state = {"keys": [jwk1], "hits": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state["hits"] += 1
            body = json.dumps({"keys": state["keys"]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = FakeHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(
        target=srv.serve_forever,
        kwargs={"poll_interval": 0.005},
        daemon=True,
    )
    thread.start()
    try:
        now = [1000.0]
        resolver = OIDCResolver(
            OIDCConfig(
                issuer=ISSUER,
                audience=AUDIENCE,
                jwks_url=f"http://127.0.0.1:{port}/jwks.json",
                jwks_ttl_s=60,
            ),
            clock=lambda: now[0],
        )
        t1 = _sign(priv1, _base_claims(), kid="k1")
        assert resolver.resolve(t1).principal == "user-oid-1"
        assert state["hits"] == 1

        # Cached within TTL
        now[0] = 1030.0
        assert resolver.resolve(t1).principal == "user-oid-1"
        assert state["hits"] == 1

        # Expired TTL triggers refresh
        now[0] = 1061.0
        assert resolver.resolve(t1).principal == "user-oid-1"
        assert state["hits"] == 2

        # Key rotation: unknown kid triggers refresh
        state["keys"] = [jwk1, jwk2]
        t2 = _sign(priv2, _base_claims(oid="rotated-user"), kid="k2")
        assert resolver.resolve(t2).principal == "rotated-user"
        assert state["hits"] == 3
    finally:
        srv.shutdown()
        srv.server_close()


# --- CompositeResolver JWT routing & build_auth ------------------------------


def test_composite_routes_jwt_only_to_oidc_without_fallthrough(tmp_path):
    rsa_priv, rsa_jwk = _make_rsa("rsa-1")
    other_priv, _ = _make_rsa("rsa-1")
    jwks = _write_jwks(tmp_path / "jwks.json", [rsa_jwk])

    bad_jwt = _sign(other_priv, _base_claims(), kid="rsa-1")
    assert bad_jwt.startswith("eyJ") and bad_jwt.count(".") == 2

    # Put the invalid JWT's hash in static keys — composite must STILL refuse it
    static_key = "sk-static-ok"
    keys_yaml = tmp_path / "keys.yaml"
    keys_yaml.write_text(
        f"""
keys:
  - key_sha256: "{hashlib.sha256(bad_jwt.encode()).hexdigest()}"
    principal: should-never-match
    kind: user
  - key_sha256: "{hashlib.sha256(static_key.encode()).hexdigest()}"
    principal: static-user
    kind: user
"""
    )

    cfg = {
        "auth": {
            "keys_file": "keys.yaml",
            "oidc": {"issuer": ISSUER, "audience": AUDIENCE, "jwks_file": "jwks.json"},
        }
    }
    cfg_path = str(tmp_path / "config.yaml")
    resolver = auth.build_auth(cfg, cfg_path)
    assert isinstance(resolver, auth.CompositeResolver)
    assert resolver.principals() is None

    # Valid JWT resolves via OIDC; invalid JWT returns None (no fallthrough); static key works
    assert resolver.resolve(_sign(rsa_priv, _base_claims(), kid="rsa-1")).principal == "user-oid-1"
    assert resolver.resolve(bad_jwt) is None
    assert resolver.resolve(static_key).principal == "static-user"

    # same_keys reflects jwks_file content changes
    assert resolver.same_keys(auth.build_auth(cfg, cfg_path))
    _, rsa_jwk2 = _make_rsa("rsa-2")
    _write_jwks(jwks, [rsa_jwk2])
    assert not resolver.same_keys(auth.build_auth(cfg, cfg_path))


def test_importing_auth_and_auth_oidc_stays_lazy():
    code = (
        "import sys, routellm.auth, routellm.auth_oidc\n"
        "assert 'jwt' not in sys.modules, 'jwt imported eagerly'\n"
        "assert 'cryptography' not in sys.modules, 'cryptography imported eagerly'\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert res.returncode == 0, res.stderr


# --- Server 403 GroupsOverflowError integration ------------------------------


@pytest.mark.slow
def test_server_returns_403_and_audits_groups_overflow(tmp_path):
    rsa_priv, rsa_jwk = _make_rsa("rsa-1")
    jwks = _write_jwks(tmp_path / "jwks.json", [rsa_jwk])
    ok_token = _sign(rsa_priv, _base_claims(oid="alice", groups=["eng"]), kid="rsa-1")
    overflow_token = _sign(rsa_priv, _base_claims(oid="bob", hasgroups=True), kid="rsa-1")
    audit_path = tmp_path / "audit" / "events.jsonl"
    hmac_path = tmp_path / "audit" / "hmac.key"
    hmac_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    hmac_path.write_bytes(b"0" * 32)
    hmac_path.chmod(0o600)

    script = f"""
import json, sys
from routellm.tests.fake_upstream import FakeUpstream
A, B = FakeUpstream("A"), FakeUpstream("B")
cfg = {{
    "endpoints": {{
        "a": {{"model": "openai/model-a", "api_base": A.base, "api_key_env": "FAKE_KEY"}},
        "b": {{"model": "openai/model-b", "api_base": B.base, "api_key_env": "FAKE_KEY"}},
    }},
    "tiers": {{"default": {{"router": "random", "threshold": 0.0, "strong": "a", "weak": "b"}}}},
    "auth": {{"oidc": {{"issuer": {ISSUER!r}, "audience": {AUDIENCE!r}, "jwks_file": {str(jwks)!r}}}}},
    "audit": {{"path": {str(audit_path)!r}, "hmac_key_file": {str(hmac_path)!r}}},
}}
cfg_path = {str(tmp_path / "config.json")!r}
open(cfg_path, "w").write(json.dumps(cfg))
sys.argv = ["x", "--config", cfg_path, "--routers", "random"]
import routellm.openai_server as server
from fastapi.testclient import TestClient
app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
BODY = {{"model": "default", "messages": [{{"role": "user", "content": "hi"}}]}}
with TestClient(app, raise_server_exceptions=False) as client:
    r_over = client.post("/v1/chat/completions", json=BODY, headers={{"Authorization": "Bearer " + {overflow_token!r}}})
    r_ok = client.post("/v1/chat/completions", json=BODY, headers={{"Authorization": "Bearer " + {ok_token!r}}})
    events = [json.loads(ln) for ln in open({str(audit_path)!r}).read().splitlines() if ln]
    print("@@RESULT@@" + json.dumps({{"over_status": r_over.status_code, "over_body": r_over.json(),
        "ok_status": r_ok.status_code, "hits": len(A.hits + B.hits),
        "events": [(e["status"], e["reason"], e.get("principal")) for e in events]}}))
"""
    env = {
        "PYTHONPATH": ".",
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "FAKE_KEY": "sk-fake",
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(ln for ln in reversed(result.stdout.splitlines()) if "@@RESULT@@" in ln)
    out = json.loads(line.split("@@RESULT@@", 1)[1])
    assert out["over_status"] == 403 and out["over_body"]["object"] == "error"
    assert out["over_body"]["code"] == "auth_groups_overflow"
    assert out["ok_status"] == 200 and out["hits"] == 1
    assert (403, "auth:groups_overflow", None) in [tuple(e) for e in out["events"]]
