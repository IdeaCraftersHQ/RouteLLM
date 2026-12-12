"""Response `x-routellm-path` header parity across all routed HTTP endpoints.

Verifies `/v1/chat/completions` (non-stream and SSE stream), `/v1/embeddings`,
`/v1/images/generations`, `/v1/images/edits`, `/v1/audio/transcriptions`
(JSON and plain text), `/v1/audio/speech` (binary audio), and `/v1/ocr` all
return `x-routellm-path` as compact JSON matching the decision path, while
refused requests omit it.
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
from routellm.tests.audit_fixture import audit_section
from routellm.tests.fake_upstream import FakeUpstream

KEY_CALLER = "token-path-header-caller"


def _sha(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _hdr(token: str | None = KEY_CALLER, cls: str = "c") -> dict[str, str]:
    out = {"X-Data-Class": cls}
    if token is not None:
        out["Authorization"] = f"Bearer {token}"
    return out


def _patch_media(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _img_gen(**kw: Any):
        payload = {"created": 1_790_000_000, "data": [{"url": "https://img.local/0.png"}]}
        return SimpleNamespace(**payload, model_dump=lambda **_: payload, _hidden_params={})

    async def _img_edit(**kw: Any):
        payload = {"created": 1_790_000_001, "data": [{"b64_json": "AAAA"}]}
        return SimpleNamespace(**payload, model_dump=lambda **_: payload, _hidden_params={})

    async def _transcribe(**kw: Any):
        payload = {"text": "hello world", "duration": 5.0}
        return SimpleNamespace(**payload, model_dump=lambda **_: payload, _hidden_params={})

    async def _speech(**kw: Any):
        return SimpleNamespace(content=b"ID3-AUDIO")

    async def _ocr(**kw: Any):
        payload = {"model": kw.get("model", "ocr-1"), "pages": [{"index": 0, "markdown": "p1"}]}
        return SimpleNamespace(**payload, model_dump=lambda **_: payload, _hidden_params={})

    for name, fn in (
        ("aimage_generation", _img_gen),
        ("aimage_edit", _img_edit),
        ("atranscription", _transcribe),
        ("aspeech", _speech),
        ("aocr", _ocr),
    ):
        monkeypatch.setattr(litellm, name, fn)


@contextmanager
def _app_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_media(monkeypatch)
    monkeypatch.setenv("CRED_LOCAL", "dummy-local-value")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    fake = FakeUpstream("local")
    keys_file = tmp_path / "keys.yaml"
    keys_file.write_text(
        f'keys:\n  - key_sha256: "{_sha(KEY_CALLER)}"\n    principal: caller\n    kind: user\n'
    )
    policy_file = tmp_path / "policy.json"
    all_tiers = ["default", "chat_t", "embed_t", "img_t", "stt_t", "tts_t", "ocr_t"]
    policy_file.write_text(
        json.dumps(
            {
                "classes": {
                    "c": {
                        "treatment": "raw",
                        "reach": ["local"],
                        "cache": "none",
                        "tiers": all_tiers,
                    }
                },
                "principals": {"caller": {"classes": ["c"]}},
            }
        )
    )

    def _ep(model: str, cap: dict[str, Any] | None = None) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "model": model,
            "api_base": fake.base,
            "api_key_env": "CRED_LOCAL",
            "tags": ["local", "jur:ca"],
            "extra": {"max_retries": 0},
        }
        if cap:
            spec["capabilities"] = cap
        return spec

    def _tier(ep: str) -> dict[str, Any]:
        return {"router": "random", "threshold": 0.0, "strong": ep, "weak": ep}

    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "endpoints": {
                    "chat_ep": _ep("openai/chat-local"),
                    "embed_ep": _ep("openai/embed-local", {"embeddings": True}),
                    "img_ep": _ep("openai/img-local", {"image_generation": True}),
                    "stt_ep": _ep("openai/stt-local", {"audio_transcription": True}),
                    "tts_ep": _ep("openai/tts-local", {"audio_speech": True}),
                    "ocr_ep": _ep("openai/ocr-local", {"ocr": True}),
                },
                "tiers": {
                    "default": _tier("chat_ep"),
                    "chat_t": _tier("chat_ep"),
                    "embed_t": _tier("embed_ep"),
                    "img_t": _tier("img_ep"),
                    "stt_t": _tier("stt_ep"),
                    "tts_t": _tier("tts_ep"),
                    "ocr_t": _tier("ocr_ep"),
                },
                "auth": {"keys_file": str(keys_file)},
                "policy": str(policy_file),
                "audit": audit_section(tmp_path),
            }
        )
    )
    monkeypatch.setenv(cfg.SYSTEM_ENV_VAR, str(config_file))
    app = server.create_app(server.ServerSettings(routers=["random"]))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_chat_non_stream_and_stream_emit_path_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    with _app_world(tmp_path, monkeypatch) as client:
        msg = [{"role": "user", "content": "hello"}]

        r_json = client.post(
            "/v1/chat/completions",
            headers=_hdr(),
            json={"model": "chat_t", "messages": msg},
        )
        assert r_json.status_code == 200
        assert "x-routellm-path" in r_json.headers
        assert json.loads(r_json.headers["x-routellm-path"]) == r_json.json()["routellm"]["path"]
        assert json.loads(r_json.headers["x-routellm-path"])[-1]["picked"] == "chat_ep"

        r_stream = client.post(
            "/v1/chat/completions",
            headers=_hdr(),
            json={"model": "chat_t", "messages": msg, "stream": True},
        )
        assert r_stream.status_code == 200
        assert "x-routellm-path" in r_stream.headers
        stream_path = json.loads(r_stream.headers["x-routellm-path"])
        assert isinstance(stream_path, list) and stream_path[-1]["picked"] == "chat_ep"


def test_embeddings_and_non_chat_routes_emit_path_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    with _app_world(tmp_path, monkeypatch) as client:
        r_embed = client.post(
            "/v1/embeddings",
            headers=_hdr(),
            json={"model": "embed_t", "input": "embed this"},
        )
        assert r_embed.status_code == 200
        assert json.loads(r_embed.headers["x-routellm-path"]) == r_embed.json()["routellm"]["path"]

        r_img = client.post(
            "/v1/images/generations",
            headers=_hdr(),
            json={"model": "img_t", "prompt": "a cat"},
        )
        assert r_img.status_code == 200
        assert json.loads(r_img.headers["x-routellm-path"]) == r_img.json()["routellm"]["path"]

        r_edit = client.post(
            "/v1/images/edits",
            headers=_hdr(),
            data={"model": "img_t", "prompt": "recolor"},
            files={"image": ("in.png", b"\x89PNG\r\n\x1a\n", "image/png")},
        )
        assert r_edit.status_code == 200
        assert json.loads(r_edit.headers["x-routellm-path"]) == r_edit.json()["routellm"]["path"]

        r_ocr = client.post(
            "/v1/ocr",
            headers=_hdr(),
            json={
                "model": "ocr_t",
                "document": {"type": "document_url", "url": "data:text/plain;base64,aGk="},
            },
        )
        assert r_ocr.status_code == 200
        assert json.loads(r_ocr.headers["x-routellm-path"]) == r_ocr.json()["routellm"]["path"]

        r_stt_json = client.post(
            "/v1/audio/transcriptions",
            headers=_hdr(),
            data={"model": "stt_t", "response_format": "json"},
            files={"file": ("clip.wav", b"RIFF0000WAVE", "audio/wav")},
        )
        assert r_stt_json.status_code == 200
        assert (
            json.loads(r_stt_json.headers["x-routellm-path"])
            == r_stt_json.json()["routellm"]["path"]
        )

        r_stt_text = client.post(
            "/v1/audio/transcriptions",
            headers=_hdr(),
            data={"model": "stt_t", "response_format": "text"},
            files={"file": ("clip.wav", b"RIFF0000WAVE", "audio/wav")},
        )
        assert r_stt_text.status_code == 200
        assert "x-routellm-path" in r_stt_text.headers
        assert (
            json.loads(r_stt_text.headers["x-routellm-path"])
            == r_stt_json.json()["routellm"]["path"]
        )
        assert json.loads(r_stt_text.headers["x-routellm-path"])[0]["tier"] == "stt_t"

        r_tts = client.post(
            "/v1/audio/speech",
            headers=_hdr(),
            json={"model": "tts_t", "input": "say hello", "voice": "alloy"},
        )
        assert r_tts.status_code == 200
        assert r_tts.content == b"ID3-AUDIO"
        assert "x-routellm-path" in r_tts.headers
        assert json.loads(r_tts.headers["x-routellm-path"])[0]["tier"] == "tts_t"


def test_refused_requests_omit_path_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with _app_world(tmp_path, monkeypatch) as client:
        r_unauth = client.post(
            "/v1/chat/completions",
            headers=_hdr(token=None),
            json={"model": "chat_t", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_unauth.status_code == 401
        assert "x-routellm-path" not in r_unauth.headers

        r_denied = client.post(
            "/v1/chat/completions",
            headers=_hdr(cls="unknown"),
            json={"model": "chat_t", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_denied.status_code in (400, 403)
        assert "x-routellm-path" not in r_denied.headers
