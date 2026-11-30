"""A router score of a numpy type reaches the decision path as a builtin float.

Trained routers compute their score with numpy, so it can arrive as
`numpy.float32`, which `json` refuses. The path carrying it goes into the
non-stream response body, the trace record and the metrics, so one such
score used to turn every non-stream answer into a 500. The router here is
a stub registered through the public `register_router` API, so no ML
stack is needed; the server runs in a subprocess (it holds module-level
state) against a local fake upstream.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from routellm.tests.audit_fixture import audit_section
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

REPO_ROOT = Path(__file__).resolve().parents[2]
SCORE = 0.75  # exact in float32, so the coerced value compares equal
# The win-rate histogram is checked only where the metrics extra is installed.
HAVE_METRICS = importlib.util.find_spec("prometheus_client") is not None

_SCRIPT = """
import json, os, sys
import numpy as np
from routellm.routers.base import Router
from routellm.routers.registry import register_router
from routellm.tests.fake_upstream import FakeUpstream


class Float32Router(Router):
    def calculate_strong_win_rate(self, prompt):
        return np.float32({score!r})


register_router("float32_stub", Float32Router)
up = FakeUpstream("up")
ep = lambda name: {{"model": "openai/model-" + name, "api_base": up.base,
                   "api_key_env": "FAKE_KEY", "extra": {{"max_retries": 0}}}}
cfg = {{
    "endpoints": {{"a": ep("a"), "b": ep("b")}},
    "tiers": {{"default": {{"router": "float32_stub", "threshold": 0.5,
                            "strong": "a", "weak": "b"}}}},
    "metrics": {{"enabled": {metrics!r}}},
    "traces": {{"enabled": True, "trace_dir": {traces!r}}},
    "audit": {audit!r},
}}
open({config!r}, "w").write(json.dumps(cfg))
os.environ["ROUTELLM_SYSTEM_CONFIG"] = {config!r}

import routellm.openai_server as server
from fastapi.testclient import TestClient

app = server.create_app(routers=["float32_stub"], no_user_config=True)
with TestClient(app, raise_server_exceptions=False) as client:
    r = client.post("/v1/chat/completions", json={{
        "model": "default", "messages": [{{"role": "user", "content": "hi"}}]}})
    metrics = client.get("/metrics").text
print("@@RESULT@@" + json.dumps({{
    "status": r.status_code,
    "body": r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text,
    "metrics": metrics,
}}))
"""


@pytest.mark.slow
def test_numpy_score_is_served_as_a_builtin_float(tmp_path):
    traces = tmp_path / "traces"
    audit = audit_section(tmp_path)
    script = _SCRIPT.format(
        score=SCORE,
        traces=str(traces),
        audit=audit,
        config=str(tmp_path / "config.json"),
        metrics=HAVE_METRICS,
    )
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
    out = json.loads(line.split("@@RESULT@@", 1)[1])

    assert out["status"] == 200, (out["body"], result.stderr[-1500:])
    (level,) = out["body"]["routellm"]["path"]
    assert level["router"] == "float32_stub"
    assert type(level["win_rate"]) is float
    assert level["win_rate"] == SCORE
    assert level["picked"] == "a"

    (trace_file,) = traces.glob("*.json")
    trace = json.loads(trace_file.read_text())["routellm"]
    assert trace["win_rate"] == SCORE
    assert trace["path"][0]["win_rate"] == SCORE

    events = [json.loads(x) for x in Path(audit["path"]).read_text().splitlines()]
    assert events
    assert all((e["status"], e["outcome"]) == (200, "served") for e in events), events

    if HAVE_METRICS:
        from routellm.tests.test_metrics import value

        rates = {"tier": "default", "router": "float32_stub"}
        assert value(out["metrics"], "routellm_router_win_rate_count", **rates) == 1
        assert value(out["metrics"], "routellm_router_win_rate_sum", **rates) == SCORE
