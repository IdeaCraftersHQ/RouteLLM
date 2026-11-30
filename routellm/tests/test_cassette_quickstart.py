"""The README quickstart request, answered by a real recorded completion.

The server is started the way "Server & Demo" and the local-models guide
(examples/routing_to_local_models.md) start it: model flags, an
OpenAI-compatible `--base-url`, `--api-key`, no config file. The request
is the documented one, `router-<router>-0.11593` with "Hello!". The
`random` router stands in for `mf`, which needs an embedding endpoint;
both sides name the same model, so whichever it picks sends the same
upstream request. The base URL is the xrr proxy (see xrr_upstream.py).
"""

import json
import subprocess
import sys

import pytest

from routellm.tests.cassette_world import MODEL
from routellm.tests.subproc import SUBPROCESS_TIMEOUT
from routellm.tests.test_audit_server import REPO_ROOT

pytestmark = pytest.mark.slow

REQUEST = {"model": "router-random-0.11593", "messages": [{"role": "user", "content": "Hello!"}]}

_SCRIPT = """
import json, sys
sys.argv = ["x", "--routers", "random", "--strong-model", {model!r}, "--weak-model", {model!r},
            "--base-url", {base!r}, "--api-key", "no_api_key"]
import routellm.openai_server as server
server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
from fastapi.testclient import TestClient
with TestClient(server.app) as client:
    server.CONTROLLER.cache.config.enabled = False
    r = client.post("/v1/chat/completions", json={request!r})
    print("@@RESULT@@" + json.dumps({{"status": r.status_code, "body": r.json()}}))
"""


def test_documented_quickstart_request_is_answered(tmp_path, xrr_upstream):
    script = _SCRIPT.format(model=f"openai/{MODEL}", base=xrr_upstream.url + "/v1", request=REQUEST)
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
        },
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    xrr_upstream.check()
    line = next(ln for ln in reversed(result.stdout.splitlines()) if "@@RESULT@@" in ln)
    out = json.loads(line.split("@@RESULT@@", 1)[1])

    (answer,) = xrr_upstream.served()
    upstream = answer.json()
    assert answer.status == 200

    assert out["status"] == 200
    (choice,) = out["body"]["choices"]
    (sent,) = upstream["choices"]
    assert choice["message"]["role"] == "assistant"
    assert isinstance(choice["message"]["content"], str) and choice["message"]["content"]
    assert choice["message"]["content"] == sent["message"]["content"]
    assert choice["finish_reason"] == sent["finish_reason"]
    for key in ("prompt_tokens", "completion_tokens"):
        assert out["body"]["usage"][key] == upstream["usage"][key]
