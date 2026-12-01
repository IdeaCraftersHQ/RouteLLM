"""Embedding answers a real model server sent, replayed by xrr.

The fake upstream writes its own tiny vectors and usage. These replay a
local Ollama server's real answers (see xrr_upstream.py) through both
embedding paths: `POST /v1/embeddings` to an `openai/` endpoint (Ollama's
OpenAI-compatible route), and the Ollama dialect's `POST /api/embed` to
an `ollama/` endpoint (Ollama's native route). Assertions are structure:
one vector per input, every vector the length the upstream sent, usage
carried through; never a vector's values.
"""

import json
import subprocess
import sys

import pytest

from routellm.tests.subproc import SUBPROCESS_TIMEOUT
from routellm.tests.test_audit_server import REPO_ROOT

pytestmark = pytest.mark.slow

#: The embedding model the cassettes were recorded from.
EMBED_MODEL = "nomic-embed-text"
INPUTS = ["The sky is blue.", "Embeddings map text to vectors."]

_SCRIPT = """
import json, os, sys
cfg = {{
    "endpoints": {{
        "compat": {{"model": "openai/{model}", "api_base": {base!r} + "/v1",
                    "api_key_env": "EMBED_KEY", "capabilities": {{"embeddings": True}}}},
        "native": {{"model": "ollama/{model}", "api_base": {base!r},
                    "capabilities": {{"embeddings": True}}}},
    }},
    "tiers": {{"default": {{"router": "random", "threshold": 0.0,
                           "strong": "compat", "weak": "compat"}}}},
    "resilience": {{"max_retries": 0}},
}}
open("config.json", "w").write(json.dumps(cfg))
os.environ["ROUTELLM_SYSTEM_CONFIG"] = os.path.abspath("config.json")
sys.argv = ["x", "--routers", "random"]
import routellm.openai_server as server
server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
from fastapi.testclient import TestClient
with TestClient(server.app) as client:
    r = client.post({path!r}, json={request!r})
    print("@@RESULT@@" + json.dumps({{"status": r.status_code, "body": r.json()}}))
"""


def _serve(tmp_path, url, path, request):
    script = _SCRIPT.format(model=EMBED_MODEL, base=url, path=path, request=request)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": str(REPO_ROOT),
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "EMBED_KEY": "no_api_key",  # Ollama takes none; the OpenAI SDK wants one
        },
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(ln for ln in reversed(result.stdout.splitlines()) if "@@RESULT@@" in ln)
    return json.loads(line.split("@@RESULT@@", 1)[1])


def _same_length_floats(vectors, length):
    return length > 0 and all(
        len(v) == length and all(isinstance(x, float) for x in v) for v in vectors
    )


def test_openai_compatible_answer_is_carried(tmp_path, xrr_upstream):
    out = _serve(tmp_path, xrr_upstream.url, "/v1/embeddings", {"model": "compat", "input": INPUTS})
    xrr_upstream.check()
    (answer,) = xrr_upstream.served()
    assert answer.status == 200 and answer.path.endswith("/v1/embeddings")
    upstream = answer.json()
    # The OpenAI SDK under litellm asks for base64 unless told otherwise;
    # Ollama answers float lists all the same, and the SDK keeps them.
    sent = [item["embedding"] for item in upstream["data"]]
    assert all(isinstance(v, list) for v in sent)
    length = len(sent[0])

    assert out["status"] == 200
    body = out["body"]
    assert [d["index"] for d in body["data"]] == [0, 1]
    assert _same_length_floats([d["embedding"] for d in body["data"]], length)
    assert body["usage"]["prompt_tokens"] == upstream["usage"]["prompt_tokens"] > 0
    assert body["usage"]["total_tokens"] == upstream["usage"]["total_tokens"]
    assert body["routellm"]["path"] == [{"tier": None}]


def test_native_answer_through_the_ollama_dialect_is_carried(tmp_path, xrr_upstream):
    out = _serve(tmp_path, xrr_upstream.url, "/api/embed", {"model": "native", "input": INPUTS})
    xrr_upstream.check()
    answers = [a for a in xrr_upstream.served() if a.path.endswith("/api/embed")]
    (answer,) = answers
    assert answer.status == 200
    upstream = answer.json()
    length = len(upstream["embeddings"][0])

    assert out["status"] == 200
    body = out["body"]
    assert body["model"] == "native"
    assert len(body["embeddings"]) == len(INPUTS)
    assert _same_length_floats(body["embeddings"], length)
    assert body["prompt_eval_count"] == upstream["prompt_eval_count"] > 0
