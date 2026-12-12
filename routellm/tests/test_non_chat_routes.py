"""Standalone non-chat routes through the unified gateway gate chain.

Covers `POST /v1/images/generations`, `POST /v1/images/edits`,
`POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, `POST /v1/ocr`,
plus regression verification for `/v1/embeddings` and `/v1/compare`.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from fastapi.testclient import TestClient

from routellm import config as cfg
from routellm import openai_server as server
from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.redact_report import write_report

KEY_ALICE = "token-alice-nonchat-test"
KEY_BOB = "token-bob-nonchat-test"
KEY_INTERN = "token-intern-nonchat-test"
KEY_MARKETING = "token-mkt-nonchat-test"

ALL_ROUTES = [
    ("/v1/images/generations", "img_cloud", "img_local"),
    ("/v1/images/edits", "img_cloud", "img_local"),
    ("/v1/audio/transcriptions", "stt_cloud", "stt_local"),
    ("/v1/audio/speech", "tts_cloud", "tts_local"),
    ("/v1/ocr", "ocr_cloud", "ocr_local"),
]


def _sha(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _hdr(token: str | None = KEY_ALICE, cls: str | None = "c", **extra: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if token is not None:
        out["Authorization"] = f"Bearer {token}"
    if cls is not None:
        out["X-Data-Class"] = cls
    out.update(extra)
    return out


def _post(client: TestClient, path: str, body: dict[str, Any], token=KEY_ALICE, cls="c"):
    return client.post(path, json=body, headers=_hdr(token, cls))


class _MediaRecorder:
    """Captures calls to monkeypatched litellm media coroutines."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.calls: list[tuple[str, dict[str, Any]]] = []

        async def _img_gen(**kw: Any):
            self.calls.append(("aimage_generation", kw))
            n = int(kw.get("n") or 1)
            data = [{"url": f"https://img.local/{i}.png"} for i in range(n)]
            payload = {"created": 1_790_000_000, "data": data}
            usage = SimpleNamespace(prompt_tokens=200, completion_tokens=100)
            return SimpleNamespace(
                **payload, usage=usage, model_dump=lambda **_: payload, _hidden_params={}
            )

        async def _img_edit(**kw: Any):
            self.calls.append(("aimage_edit", kw))
            n = int(kw.get("n") or 1)
            payload = {"created": 1_790_000_001, "data": [{"b64_json": "AAAA"} for _ in range(n)]}
            return SimpleNamespace(**payload, model_dump=lambda **_: payload, _hidden_params={})

        async def _transcribe(**kw: Any):
            self.calls.append(("atranscription", kw))
            payload = {"text": "hello world", "duration": 12.5}
            return SimpleNamespace(**payload, model_dump=lambda **_: payload, _hidden_params={})

        async def _speech(**kw: Any):
            self.calls.append(("aspeech", kw))
            return SimpleNamespace(content=b"ID3-AUDIO-BYTES")

        async def _ocr(**kw: Any):
            self.calls.append(("aocr", kw))
            pages = [{"index": 0, "markdown": "p1"}, {"index": 1, "markdown": "p2"}]
            model = kw.get("model", "ocr-1")
            payload = {"model": model, "pages": pages, "usage_info": {"pages_processed": 2}}
            return SimpleNamespace(
                model=model,
                pages=pages,
                usage_info=SimpleNamespace(pages_processed=2),
                model_dump=lambda **_: payload,
                _hidden_params={},
            )

        for name, fn in (
            ("aimage_generation", _img_gen),
            ("aimage_edit", _img_edit),
            ("atranscription", _transcribe),
            ("aspeech", _speech),
            ("aocr", _ocr),
        ):
            monkeypatch.setattr(litellm, name, fn)


def _local_ep(model: str, base: str, cap: str | None, price: dict, reach: str = "local") -> dict:
    out: dict[str, Any] = {
        "model": model,
        "api_base": base,
        "api_key_env": "CRED_LOCAL_KEY",
        "tags": [reach, "jur:ca"],
        "price": price,
    }
    if cap:
        out["capabilities"] = {cap: True}
    return out


def _cloud_ep(model: str, cred: str | list[str], cap: str | None, price: dict, **extra) -> dict:
    jur = extra.pop("jur", "us")
    cred_kw = {"credentials": cred} if isinstance(cred, list) else {"credential": cred}
    out: dict[str, Any] = {"model": model, "tags": ["cloud", f"jur:{jur}"], "price": price}
    out.update(cred_kw)
    out.update(extra)
    if cap:
        out["capabilities"] = {cap: True}
    return out


def _endpoints(local_base: str, cloud_base: str) -> dict[str, Any]:
    oai, mis, mk = "openai/main", "mistral/main", ["openai/marketing", "openai/main"]
    lb = "http://127.0.0.1"
    loc = _local_ep
    cld = _cloud_ep
    return {
        "local_chat": loc("openai/local-chat", local_base, None, {"input": 1.0, "output": 2.0}),
        "cloud_chat": cld(
            "openai/cloud-chat", oai, None, {"input": 5.0, "output": 10.0}, api_base=cloud_base
        ),
        "img_cloud": cld("openai/gpt-image-1", oai, "image_generation", {"per_image": 0.08}),
        "img_token": cld(
            "openai/gpt-image-tok", oai, "image_generation", {"input": 10.0, "output": 20.0}
        ),
        "img_local": loc(
            "openai/flux-local", f"{lb}:19100/v1", "image_generation", {"per_image": 0.01}
        ),
        "img_multi": cld("openai/gpt-image-1", mk, "image_generation", {"per_image": 0.04}),
        "stt_cloud": cld("openai/whisper-1", oai, "audio_transcription", {"per_second": 0.006}),
        "stt_vpn": loc(
            "openai/whisper-vpn",
            "http://10.0.0.10:8000/v1",
            "audio_transcription",
            {"per_second": 0.002},
            reach="vpn",
        ),
        "stt_local": loc(
            "openai/whisper-local", f"{lb}:19200/v1", "audio_transcription", {"per_second": 0.001}
        ),
        "tts_cloud": cld("openai/tts-1", oai, "audio_speech", {"per_1m_chars": 15.0}),
        "tts_local": loc(
            "openai/kokoro-local", f"{lb}:19300/v1", "audio_speech", {"per_1m_chars": 1.0}
        ),
        "ocr_cloud": cld("mistral/mistral-ocr-latest", mis, "ocr", {"per_page": 0.005}, jur="eu"),
        "ocr_local": loc("openai/local-ocr", f"{lb}:19400/v1", "ocr", {"per_page": 0.001}),
        "emb_local": loc(
            "openai/text-embedding-3-small", local_base, "embeddings", {"input": 0.5, "output": 0.0}
        ),
    }


@contextmanager
def _boot_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    access: dict[str, Any] | None = None,
    comparison: dict[str, Any] | None = None,
    fake_upstreams: dict[str, FakeUpstream] | None = None,
):
    for k, v in (
        ("AUDIT_HMAC_SECRET", "test-audit-hmac-secret-value"),
        ("CRED_LOCAL_KEY", "test-local-cred"),
        ("CRED_OPENAI_MAIN", "test-openai-main-cred"),
        ("CRED_OPENAI_MKT", "test-openai-mkt-cred"),
        ("CRED_MISTRAL_MAIN", "test-mistral-cred"),
        ("LITELLM_LOCAL_MODEL_COST_MAP", "True"),
    ):
        monkeypatch.setenv(k, v)

    keys_doc = {
        "keys": [
            {
                "key_sha256": _sha(tok),
                "principal": p,
                "kind": "user",
                "groups": [g] if g in ((access or {}).get("groups") or {}) else [],
            }
            for p, tok, g in (
                ("alice", KEY_ALICE, "eng"),
                ("bob", KEY_BOB, "sales"),
                ("intern", KEY_INTERN, "interns"),
                ("mkt", KEY_MARKETING, "marketing"),
            )
        ]
    }
    keys_path = tmp_path / "keys.yaml"
    keys_path.write_text(json.dumps(keys_doc), encoding="utf-8")

    r_all = ["local", "vpn", "cloud"]
    cls_map = {
        "a": {"reach": ["local"], "treatment": "raw", "tiers": ["default"]},
        "b": {"reach": ["local", "cloud"], "treatment": "redact", "tiers": ["default", "cloud"]},
        "b_block": {"reach": ["local", "vpn"], "treatment": "block", "tiers": ["default"]},
        "c": {"reach": r_all, "treatment": "raw", "tiers": ["default", "cloud"]},
    }
    principals = {
        "alice": {"classes": ["a", "b", "b_block", "c"]},
        "bob": {"classes": ["a", "b", "c"]},
        "intern": {"classes": ["a", "c"]},
        "mkt": {"classes": ["a", "c"]},
    }
    policy_doc = json.dumps({"classes": cls_map, "principals": principals})
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(policy_doc, encoding="utf-8")

    audit_path = tmp_path / "audit" / "events.jsonl"
    quota_path = tmp_path / "quota" / "quota.db"
    up_l = (fake_upstreams or {}).get("local")
    up_c = (fake_upstreams or {}).get("cloud")
    local_base = up_l.base if up_l else "http://127.0.0.1:19001/v1"
    cloud_base = up_c.base if up_c else "http://127.0.0.1:19002/v1"
    redact = {"engine": "patterns", "store": {"path": str(tmp_path / "redact" / "tokens.db")}}
    redact["harness_report"] = write_report(redact, tmp_path / "harness-report.json")

    tier_base = {"router": "random", "threshold": 0.0, "weak": "local_chat"}
    config_data: dict[str, Any] = {
        "policy": str(policy_path),
        "redact": redact,
        "audit": {"path": str(audit_path), "hmac_key_env": "AUDIT_HMAC_SECRET"},
        "auth": {"keys_file": str(keys_path)},
        "quota": {"path": str(quota_path)},
        "credentials": {
            "openai/main": {"api_key_env": "CRED_OPENAI_MAIN"},
            "openai/marketing": {"api_key_env": "CRED_OPENAI_MKT"},
            "mistral/main": {"api_key_env": "CRED_MISTRAL_MAIN"},
        },
        "endpoints": _endpoints(local_base, cloud_base),
        "tiers": {
            "default": {**tier_base, "strong": "local_chat"},
            "cloud": {**tier_base, "strong": "cloud_chat"},
        },
    }
    if access is not None:
        config_data["access"] = access
    if comparison is not None:
        config_data["comparison"] = comparison

    Path(cfg.SYSTEM_PATH).write_text(json.dumps(config_data), encoding="utf-8")
    app = server.create_app(server.ServerSettings(no_user_config=True, routers=["random"]))

    def _audit_events() -> list[dict[str, Any]]:
        if not audit_path.exists():
            return []
        return [json.loads(line) for line in audit_path.read_text().splitlines() if line.strip()]

    with TestClient(app, raise_server_exceptions=False) as client:
        server.CONTROLLER.resilience.config.max_retries = 0
        server.CONTROLLER.pick_random = lambda: 0.0
        if app.state.quota is not None:
            app.state.quota.clock = lambda: 1_790_000_015.0
        yield client, app, _audit_events


def _invoke(client: TestClient, route: str, model: str, headers: dict[str, str]):
    if route == "/v1/images/generations":
        return client.post(route, json={"model": model, "prompt": "a cat"}, headers=headers)
    if route == "/v1/images/edits":
        return client.post(
            route,
            data={"model": model, "prompt": "add hat"},
            files={"image": ("in.png", b"\x89PNG\r\n", "image/png")},
            headers=headers,
        )
    if route == "/v1/audio/transcriptions":
        return client.post(
            route,
            data={"model": model, "response_format": "verbose_json"},
            files={"file": ("clip.wav", b"RIFFDATA", "audio/wav")},
            headers=headers,
        )
    if route == "/v1/audio/speech":
        body = {"model": model, "input": "hello speech world", "voice": "alloy"}
        return client.post(route, json=body, headers=headers)
    if route == "/v1/ocr":
        doc = {"type": "document_url", "document_url": "file:///a"}
        return client.post(route, json={"model": model, "document": doc}, headers=headers)
    raise AssertionError(f"unknown route {route}")


def test_every_route_enforces_auth_loop_and_class_ceiling(tmp_path, monkeypatch):
    rec = _MediaRecorder(monkeypatch)
    with _boot_app(tmp_path, monkeypatch) as (client, _app, events):
        for route, cloud_ep, _local_ep in ALL_ROUTES:
            assert _invoke(client, route, cloud_ep, _hdr(token=None)).status_code == 401
            hop_hdr = _hdr(KEY_ALICE, "c", **{"X-RouteLLM-Hop": "1"})
            assert _invoke(client, route, cloud_ep, hop_hdr).status_code == 508
            assert _invoke(client, route, cloud_ep, _hdr(KEY_ALICE, "a")).status_code == 403

        assert rec.calls == []
        ev = events()
        assert len([e for e in ev if e["status"] == 401]) == len(ALL_ROUTES)
        assert len([e for e in ev if e["status"] == 508]) == len(ALL_ROUTES)
        denied = [e for e in ev if e["status"] == 403 and e["reason"] == "policy_denied"]
        assert len(denied) == len(ALL_ROUTES)


def test_redact_and_block_enforce_local_only_on_binary_routes(tmp_path, monkeypatch):
    rec = _MediaRecorder(monkeypatch)
    with _boot_app(tmp_path, monkeypatch) as (client, _app, events):
        for route, cloud_ep, local_ep in (
            ("/v1/audio/transcriptions", "stt_cloud", "stt_local"),
            ("/v1/ocr", "ocr_cloud", "ocr_local"),
            ("/v1/images/edits", "img_cloud", "img_local"),
        ):
            r_cloud = _invoke(client, route, cloud_ep, _hdr(KEY_ALICE, "b"))
            assert r_cloud.status_code == 403 and "aux_not_local" in r_cloud.json()["message"]
            assert _invoke(client, route, local_ep, _hdr(KEY_ALICE, "b")).status_code == 200

        # Class b_block (treatment=block, reach=[local, vpn]) stays local-only on raw audio.
        r_vpn = _invoke(client, "/v1/audio/transcriptions", "stt_vpn", _hdr(KEY_ALICE, "b_block"))
        assert r_vpn.status_code == 403 and "aux_not_local" in r_vpn.json()["message"]
        assert len(rec.calls) == 3
        assert any(e["outcome"] == "served" and e["route"] == "ocr" for e in events())


def test_access_filtering_params_layering_and_multikey_credentials(tmp_path, monkeypatch):
    rec = _MediaRecorder(monkeypatch)
    access = {
        "default": {"deny": {"credentials": ["openai/marketing"]}, "params": {"quality": "medium"}},
        "groups": {
            "interns": {
                "deny": {
                    "providers": ["mistral"],
                    "models": ["tts_cloud"],
                    "price_over": {"per_image": 0.05},
                },
                "params": {"quality": "low"},
                "final": ["params.quality"],
            },
            "marketing": {"allow": {"credentials": ["openai/marketing"]}},
        },
    }
    with _boot_app(tmp_path, monkeypatch, access=access) as (client, _app, _events):
        assert _invoke(client, "/v1/ocr", "ocr_cloud", _hdr(KEY_INTERN, "c")).status_code == 403
        assert (
            _invoke(client, "/v1/audio/speech", "tts_cloud", _hdr(KEY_INTERN, "c")).status_code
            == 403
        )
        assert (
            _invoke(
                client, "/v1/images/generations", "img_cloud", _hdr(KEY_INTERN, "c")
            ).status_code
            == 403
        )

        # Non-final params.quality fills unset, preserves client-supplied quality.
        r1 = _post(client, "/v1/images/generations", {"model": "img_cloud", "prompt": "s"})
        assert r1.status_code == 200 and rec.calls[-1][1]["quality"] == "medium"
        r2 = _post(
            client, "/v1/images/generations", {"model": "img_cloud", "prompt": "s", "quality": "hi"}
        )
        assert r2.status_code == 200 and rec.calls[-1][1]["quality"] == "hi"

        # Final params.quality overwrites client quality on generations & edits (JSON).
        r3 = _post(
            client,
            "/v1/images/generations",
            {"model": "img_local", "prompt": "s", "quality": "high"},
            token=KEY_INTERN,
        )
        assert r3.status_code == 200 and rec.calls[-1][1]["quality"] == "low"
        edit_body = {
            "model": "img_local",
            "prompt": "e",
            "image": "data:image/png;base64,AA==",
            "quality": "high",
        }
        r4 = _post(client, "/v1/images/edits", edit_body, token=KEY_INTERN)
        assert r4.status_code == 200 and rec.calls[-1][1]["quality"] == "low"

        # Multi-key credential filtering: alice skips openai/marketing -> uses openai/main.
        r_mk = _post(client, "/v1/images/generations", {"model": "img_multi", "prompt": "logo"})
        assert r_mk.status_code == 200 and rec.calls[-1][1]["api_key"] == "test-openai-main-cred"


def test_pricing_spend_ledger_speech_content_type_and_quota_429(tmp_path, monkeypatch):
    _MediaRecorder(monkeypatch)
    access = {
        "groups": {
            "eng": {"budget": {"usd": 0.30, "period": "month"}},
            "sales": {"rate_limit": {"rpm": 1}},
        }
    }
    with _boot_app(tmp_path, monkeypatch, access=access) as (client, app, events):
        r_img = _post(
            client, "/v1/images/generations", {"model": "img_cloud", "prompt": "dogs", "n": 2}
        )
        assert r_img.status_code == 200 and r_img.json()["routellm"]["cost_usd"] == pytest.approx(
            0.16
        )
        r_tok = _post(client, "/v1/images/generations", {"model": "img_token", "prompt": "tok"})
        assert r_tok.status_code == 200 and r_tok.json()["routellm"]["cost_usd"] == pytest.approx(
            0.004
        )
        r_stt = _invoke(client, "/v1/audio/transcriptions", "stt_cloud", _hdr(KEY_ALICE, "c"))
        assert r_stt.status_code == 200 and r_stt.json()["routellm"]["cost_usd"] == pytest.approx(
            0.075
        )
        tts_base = {"model": "tts_cloud", "input": "a" * 1000, "voice": "alloy"}
        r_mp3 = _post(client, "/v1/audio/speech", tts_base)
        assert r_mp3.status_code == 200 and r_mp3.headers["content-type"].startswith("audio/mpeg")
        r_wav = _post(client, "/v1/audio/speech", {**tts_base, "response_format": "wav"})
        assert r_wav.status_code == 200 and r_wav.headers["content-type"].startswith("audio/wav")
        assert r_wav.content == b"ID3-AUDIO-BYTES"
        r_ocr = _invoke(client, "/v1/ocr", "ocr_cloud", _hdr(KEY_ALICE, "c"))
        assert r_ocr.status_code == 200 and r_ocr.json()["routellm"]["cost_usd"] == pytest.approx(
            0.01
        )
        r_edit = _invoke(client, "/v1/images/edits", "img_cloud", _hdr(KEY_ALICE, "c"))
        assert r_edit.status_code == 200
        r_budget = _invoke(client, "/v1/ocr", "ocr_cloud", _hdr(KEY_ALICE, "c"))
        assert r_budget.status_code == 429 and r_budget.headers.get("retry-after") is not None

        assert _invoke(client, "/v1/ocr", "ocr_local", _hdr(KEY_BOB, "c")).status_code == 200
        r_rpm = _invoke(client, "/v1/ocr", "ocr_local", _hdr(KEY_BOB, "c"))
        assert r_rpm.status_code == 429 and r_rpm.headers.get("retry-after") is not None

        by_ep = {(r.principal, r.endpoint): r for r in app.state.quota.store.spend_rows()}
        img_row = by_ep[("alice", "img_cloud")]
        assert (img_row.provider, img_row.credential) == ("openai", "openai/main")
        assert img_row.cost_usd == pytest.approx(0.24)
        assert by_ep[("alice", "img_token")].cost_usd == pytest.approx(0.004)
        assert by_ep[("alice", "stt_cloud")].cost_usd == pytest.approx(0.075)
        assert by_ep[("alice", "tts_cloud")].cost_usd == pytest.approx(0.03)
        ocr_row = by_ep[("alice", "ocr_cloud")]
        assert (ocr_row.provider, ocr_row.credential) == ("mistral", "mistral/main")
        assert app.state.ledger.snapshot()[("alice", "ocr_cloud")].cost_usd == pytest.approx(0.01)

        ev = events()
        assert {e["route"] for e in ev if e["outcome"] == "served"} == {
            "images_generations",
            "images_edits",
            "audio_transcriptions",
            "audio_speech",
            "ocr",
        }
        assert len([e for e in ev if e["status"] == 429]) == 2


def test_embeddings_and_compare_gate_regression(tmp_path, monkeypatch):
    up_local, up_cloud = FakeUpstream("L"), FakeUpstream("C")
    access = {
        "groups": {
            "interns": {"deny": {"models": ["emb_local", "cloud_chat"]}},
            "sales": {"rate_limit": {"tpm": 10}},
            "eng": {"budget": {"requests": 1, "period": "month"}},
        }
    }
    cmp_cfg = {"enabled": True, "endpoint": True, "allow_untiered_compare": True}
    with _boot_app(
        tmp_path,
        monkeypatch,
        access=access,
        comparison=cmp_cfg,
        fake_upstreams={"local": up_local, "cloud": up_cloud},
    ) as (client, _app, _events):
        msgs = [{"role": "user", "content": "hi"}]
        r_ed = _post(client, "/v1/embeddings", {"model": "emb_local", "input": "hi"}, KEY_INTERN)
        assert r_ed.status_code == 403
        cmp_body = {"models": ["local_chat", "cloud_chat"], "messages": msgs}
        assert _post(client, "/v1/compare", cmp_body, KEY_INTERN).status_code == 403
        r_et = _post(
            client, "/v1/embeddings", {"model": "emb_local", "input": "tok " * 80}, KEY_BOB
        )
        assert r_et.status_code == 429 and r_et.headers.get("retry-after") is not None
        r_ct = _post(
            client,
            "/v1/compare",
            {"models": ["local_chat"], "messages": [{"role": "user", "content": "x " * 80}]},
            KEY_BOB,
        )
        assert r_ct.status_code == 429 and r_ct.headers.get("retry-after") is not None
        r_ok = _post(client, "/v1/embeddings", {"model": "emb_local", "input": "ok"})
        assert r_ok.status_code == 200
        r_cb = _post(client, "/v1/compare", {"models": ["local_chat"], "messages": msgs})
        assert r_cb.status_code == 429
