"""Keys and groups through the real app: names recorded, values nowhere.

One process serves one app, so each case runs in a subprocess
that loads a config naming fake upstreams this process serves on
127.0.0.1, sends requests through the app and prints one JSON line:
responses, the audit file, the `/metrics` text and the finished spans.
Its whole stdout and stderr (the logs, at INFO) come back too, so the
key VALUES can be searched for everywhere they must not be.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from routellm.tests import optional
from routellm.tests.audit_fixture import audit_section
from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[2]
SECRET_A = "-".join(["val", "alpha", "c0ffee", "4410"])
SECRET_B = "-".join(["val", "bravo", "f00d", "8821"])

_SCRIPT = """
import io, json, logging, os, sys
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
sys.argv = ["x", "--routers", "random"]
os.environ["ROUTELLM_SYSTEM_CONFIG"] = {config!r}
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import routellm.openai_server as server
import routellm.telemetry as telemetry
from routellm.routers.routers import ROUTER_CLS
class _Weak:
    def route(self, prompt, threshold, pair):
        return pair.weak
ROUTER_CLS["pin_weak"] = lambda **_: _Weak()
MEM = InMemorySpanExporter()
telemetry._exporter = lambda config: MEM
server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
from fastapi.testclient import TestClient

BODY = {{"model": "default", "messages": [{{"role": "user", "content": "hi"}}]}}
out = {{}}
with TestClient(server.app, raise_server_exceptions=False) as client:
    server.CONTROLLER.resilience.config.max_retries = 0
    server.CONTROLLER.resilience.config.timeout_ms = 600_000
    server.CONTROLLER.pick_random = lambda: 0.0
    out["responses"] = []
    for stream in (False, True, False):
        r = client.post("/v1/chat/completions", json={{**BODY, "stream": stream}})
        out["responses"].append({{"status": r.status_code, "headers": dict(r.headers), "text": r.text}})
    out["metrics"] = client.get("/metrics").text
    telemetry._provider.force_flush()
    out["spans"] = [{{"name": s.name, "attrs": dict(s.attributes)}} for s in MEM.get_finished_spans()]
out["audit"] = open({audit!r}).read()
print("@@RESULT@@" + json.dumps(out))
"""


def _serve(tmp_path, config):
    optional.importorskip("opentelemetry.sdk", "telemetry")
    optional.importorskip("prometheus_client", "metrics")
    audit = audit_section(tmp_path)
    config = {
        **config,
        "audit": audit,
        "metrics": {"enabled": True},
        "telemetry": {"enabled": True},
        "resilience": {"rate_limit_cooldown": True},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    script = _SCRIPT.format(config=str(path), audit=audit["path"])
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": ".",
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_path),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "KEY_A": SECRET_A,
            "KEY_B": SECRET_B,
            "SPARE_KEY": "spare",
        },
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(ln for ln in reversed(result.stdout.splitlines()) if "@@RESULT@@" in ln)
    return json.loads(line.split("@@RESULT@@", 1)[1]), result.stdout + result.stderr


def _auth(fake):
    return [
        {k.lower(): v for k, v in headers.items()}.get("authorization", "")
        for _p, headers, _b in fake.hits
    ]


def test_a_429_on_one_key_is_served_by_the_next_names_recorded_values_nowhere(tmp_path):
    a, b, spare = FakeUpstream("A", "429"), FakeUpstream("B"), FakeUpstream("S")
    a.retry_after = "300"
    config = {
        "endpoints": {
            "cloud": {
                "model": "openai/m",
                "keys": [
                    {"name": "ka", "api_key_env": "KEY_A", "api_base": a.base},
                    {"name": "kb", "api_key_env": "KEY_B", "api_base": b.base},
                ],
            },
            "spare": {"model": "openai/m", "api_base": spare.base, "api_key_env": "SPARE_KEY"},
        },
        "tiers": {"default": {"router": "pin_weak", "strong": "spare", "weak": "cloud"}},
    }
    out, logs = _serve(tmp_path, config)

    assert [r["status"] for r in out["responses"]] == [200, 200, 200]
    assert len(a.hits) == 1 and len(b.hits) == 3 and len(spare.hits) == 0
    # The values did reach the upstreams, so their absence below means something.
    assert _auth(a) == [f"Bearer {SECRET_A}"]
    assert set(_auth(b)) == {f"Bearer {SECRET_B}"}

    events = [json.loads(line) for line in out["audit"].splitlines()]
    first = events[0]
    assert first["endpoint"] == "cloud"
    assert first["routing"]["key"] == "kb"
    walk = [(w["endpoint"], w.get("key"), w["outcome"]) for w in first["routing"]["walk"]]
    assert walk == [("cloud", "ka", "failed"), ("cloud", "kb", "served")]
    assert first["routing"]["walk"][0]["failure_class"] == "rate_limit"
    assert {e["routing"].get("key") for e in events} == {"kb"}  # a stream writes two

    attempts = [s["attrs"] for s in out["spans"] if "routellm.attempt.outcome" in s["attrs"]]
    assert [(s.get("routellm.key"), s["routellm.attempt.outcome"]) for s in attempts][:2] == [
        ("ka", "failed"),
        ("kb", "served"),
    ]
    assert any(
        s["attrs"].get("routellm.key") == "kb" and "routellm.attempt.outcome" not in s["attrs"]
        for s in out["spans"]
    )

    assert 'routellm_endpoint_cooling{endpoint="cloud"} 0.0' in out["metrics"]
    assert '"ka"' not in out["metrics"] and "cloud#" not in out["metrics"]
    # The next key is a step of the walk (a fallback), never a retry in place.
    assert "routellm_upstream_retries_total{" not in out["metrics"]
    assert 'routellm_fallbacks_total{endpoint="cloud",tier="default"} 1.0' in out["metrics"]

    everything = json.dumps(out) + logs
    for secret in (SECRET_A, SECRET_B):
        assert secret not in everything


def test_every_key_cooling_is_a_503_with_the_soonest_key(tmp_path):
    a, b, spare = FakeUpstream("A", "429"), FakeUpstream("B", "429"), FakeUpstream("S", "429")
    a.retry_after, b.retry_after, spare.retry_after = "40", "25", "90"
    config = {
        "endpoints": {
            "cloud": {
                "model": "openai/m",
                "keys": [
                    {"name": "ka", "api_key_env": "KEY_A", "api_base": a.base},
                    {"name": "kb", "api_key_env": "KEY_B", "api_base": b.base},
                ],
            },
            "spare": {"model": "openai/m", "api_base": spare.base, "api_key_env": "SPARE_KEY"},
        },
        "tiers": {"default": {"router": "pin_weak", "strong": "spare", "weak": "cloud"}},
    }
    out, logs = _serve(tmp_path, config)
    statuses = [r["status"] for r in out["responses"]]
    assert statuses == [503, 503, 503]
    retry = int(out["responses"][1]["headers"]["retry-after"])
    assert 20 <= retry <= 25  # the soonest key, not the endpoint's other key or the sibling
    assert (len(a.hits), len(b.hits), len(spare.hits)) == (1, 1, 1)
    assert 'routellm_endpoint_cooling{endpoint="cloud"} 1.0' in out["metrics"]
    assert SECRET_A not in json.dumps(out) + logs and SECRET_B not in json.dumps(out) + logs


def test_a_group_records_the_group_and_each_member_keeps_its_identity(tmp_path):
    g1, g2, spare = FakeUpstream("G1", "500"), FakeUpstream("G2"), FakeUpstream("S")
    eps = {
        n: {"model": "openai/m", "api_base": f.base, "api_key_env": "SPARE_KEY"}
        for n, f in (("g1", g1), ("g2", g2), ("spare", spare))
    }
    config = {
        "endpoints": eps,
        "groups": {"pool": {"members": {"g1": 1, "g2": 1}}},
        "tiers": {"default": {"router": "pin_weak", "strong": "spare", "weak": "pool"}},
    }
    out, _logs = _serve(tmp_path, config)
    assert [r["status"] for r in out["responses"]] == [200, 200, 200]
    first = json.loads(out["audit"].splitlines()[0])
    assert first["endpoint"] == "g2" and first["routing"]["group"] == "pool"
    assert [(w["endpoint"], w.get("group"), w["outcome"]) for w in first["routing"]["walk"]] == [
        ("g1", "pool", "failed"),
        ("g2", "pool", "served"),
    ]
    assert 'endpoint="g2"' in out["metrics"] and 'endpoint="pool"' not in out["metrics"]
    attempts = [s["attrs"] for s in out["spans"] if "routellm.attempt.outcome" in s["attrs"]]
    assert {s.get("routellm.group") for s in attempts} == {"pool"}
