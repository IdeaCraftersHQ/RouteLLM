"""Traffic rules and the canary from the config file, through the real app.

Each case runs the app in a subprocess (it parses `sys.argv` at import)
against fake upstreams it serves on 127.0.0.1, and prints one JSON
line: the response statuses, the hits per upstream, the audit events and
the recorded traces. Startup refusals under a policy reuse the
request-class harness.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from routellm.tests.audit_fixture import audit_section
from routellm.tests.subproc import SUBPROCESS_TIMEOUT
from routellm.tests.test_request_class import _run as run_with_policy

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[2]

_SCRIPT = """
import glob, json, os, sys
sys.argv = ["x", "--routers", "random"]
os.environ["ROUTELLM_SYSTEM_CONFIG"] = {config!r}
from routellm.tests.fake_upstream import FakeUpstream
from routellm.routers.routers import ROUTER_CLS
class _Weak:
    def route(self, prompt, threshold, pair):
        return pair.weak
ROUTER_CLS["pin_weak"] = lambda **_: _Weak()

FAKES = {{n: FakeUpstream(n) for n in ("a", "b", "c", "d")}}
cfg = json.loads({body!r})
cfg["endpoints"] = {{
    n: {{"model": "openai/model-" + n, "api_base": f.base, "api_key_env": "FAKE_KEY"}}
    for n, f in FAKES.items()
}}
cfg["tiers"] = {{"default": {{"router": "pin_weak", "threshold": 0.5, "strong": "a", "weak": "b"}}}}
open({config!r}, "w").write(json.dumps(cfg))

import routellm.openai_server as server
server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
from fastapi.testclient import TestClient

def hits():
    return {{n: len(f.hits) for n, f in FAKES.items()}}

out = {{"steps": []}}
with TestClient(server.app, raise_server_exceptions=False) as client:
    server.CONTROLLER.resilience.config.max_retries = 0
    server.CONTROLLER.resilience.config.timeout_ms = 600_000
    def post(content, headers=None, **extra):
        body = {{"model": "default", "messages": [{{"role": "user", "content": content}}], **extra}}
        r = client.post("/v1/chat/completions", json=body, headers=headers or {{}})
        out["steps"].append({{"status": r.status_code, "hits": hits()}})
{steps}
out["audit"] = [json.loads(line) for line in open({audit!r})]
out["traces"] = [json.load(open(p)) for p in sorted(glob.glob({traces!r} + "/*.json"))]
print("@@RESULT@@" + json.dumps(out))
"""


def _serve(tmp_path, sections, steps):
    audit = audit_section(tmp_path)
    traces = tmp_path / "traces"
    config = {
        **sections,
        "audit": audit,
        "traces": {"enabled": True, "trace_dir": str(traces)},
    }
    indented = "\n".join("    " + line for line in steps.strip("\n").splitlines())
    script = _SCRIPT.format(
        config=str(tmp_path / "config.json"),
        body=json.dumps(config),
        steps=indented,
        audit=audit["path"],
        traces=str(traces),
    )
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
            "FAKE_KEY": "sk-fake",
        },
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(ln for ln in reversed(result.stdout.splitlines()) if "@@RESULT@@" in ln)
    return json.loads(line.split("@@RESULT@@", 1)[1])


def _delta(steps):
    """The upstream each step reached: the one whose hit count went up."""
    before = {n: 0 for n in steps[0]["hits"]}
    served = []
    for step in steps:
        grew = [n for n, count in step["hits"].items() if count > before[n]]
        served.append(grew)
        before = step["hits"]
    return served


def _trace_of(traces, endpoint):
    return [t for t in traces if t["routellm"]["endpoint"] == endpoint]


def test_a_traffic_rule_from_the_config_file_routes_and_is_recorded(tmp_path):
    sections = {
        "traffic": {
            "rules": [
                {"name": "special", "pattern": "special", "strong": "c", "weak": "d"},
                {"min_output_cap": 1000, "strong": "d", "weak": "c"},
            ]
        }
    }
    out = _serve(
        tmp_path,
        sections,
        """
post("hello")
post("a SPECIAL one")
post("hello", max_tokens=2000)
post("hello", max_completion_tokens=2000)
post("hello", max_completion_tokens=10, max_tokens=2000)
""",
    )

    assert [s["status"] for s in out["steps"]] == [200] * 5
    # No rule: the tier tree (pin_weak -> b). The named rule: its weak
    # side. The unnamed rule (output cap >= 1000, `max_completion_tokens`
    # before `max_tokens`): its weak side.
    assert _delta(out["steps"]) == [["b"], ["d"], ["c"], ["c"], ["b"]]

    tree, named, unnamed, unnamed_completion, small_cap = out["audit"]
    assert unnamed_completion["routing"]["traffic_rule"] == 1
    assert "traffic_rule" not in small_cap["routing"]
    assert "pair_from" not in tree["routing"] and "traffic_rule" not in tree["routing"]
    assert named["endpoint"] == "d"
    assert named["routing"]["pair_from"] == "traffic_rule"
    assert named["routing"]["traffic_rule"] == "special"
    assert unnamed["routing"]["traffic_rule"] == 1

    (trace,) = _trace_of(out["traces"], "d")
    entry = trace["routellm"]["path"][0]
    assert entry["pair_from"] == "traffic_rule" and entry["traffic_rule"] == "special"
    assert entry["tier"] is None and entry["picked"] == "d"


def test_a_canary_from_the_config_file_takes_its_share_and_is_recorded(tmp_path):
    sections = {"canary": {"enabled": True, "endpoint": "c", "weight": 1.0}}
    out = _serve(
        tmp_path,
        sections,
        """
post("hello")
server.CONTROLLER.quality_manager.canary_config.weight = 0.0
post("hello")
""",
    )

    assert [s["status"] for s in out["steps"]] == [200, 200]
    assert _delta(out["steps"]) == [["c"], ["b"]]

    canaried, routed = out["audit"]
    assert canaried["endpoint"] == "c" and canaried["routing"]["canary"] == "c"
    assert "fallback_from" not in canaried["routing"]
    assert routed["endpoint"] == "b" and "canary" not in routed["routing"]

    (trace,) = _trace_of(out["traces"], "c")
    assert trace["routellm"]["is_canary"] is True
    assert trace["routellm"]["path"][-1]["canary"] == "c"
    assert trace["routellm"]["path"][-1]["picked"] == "b"
    (plain,) = _trace_of(out["traces"], "b")
    assert plain["routellm"]["is_canary"] is False


def test_a_canary_fires_over_a_session_binding_and_never_moves_it(tmp_path):
    sections = {
        "canary": {"enabled": True, "endpoint": "c", "weight": 1.0},
        "session_affinity": {"enabled": True, "mode": "endpoint"},
    }
    out = _serve(
        tmp_path,
        sections,
        """
S = {"X-RouteLLM-Session": "conv-1"}
canary = server.CONTROLLER.quality_manager.canary_config
post("one", S)
canary.weight = 0.0
post("two", S)
canary.weight = 1.0
post("three", S)
canary.weight = 0.0
post("four", S)
""",
    )

    assert [s["status"] for s in out["steps"]] == [200, 200, 200, 200]
    assert _delta(out["steps"]) == [["c"], ["b"], ["c"], ["b"]]
    sticky = [e["routing"].get("sticky") for e in out["audit"]]
    # The canary's answer binds nothing ("two" finds no binding); a bound
    # session still gets the canary ("three"), and stays bound to b ("four").
    assert sticky == ["miss", "miss", "hit", "hit"]


# --- startup under a policy -----------------------------------------------------


def _local(name):
    return {
        "model": "openai/model-" + name,
        "api_base": "http://127.0.0.1:1/v1",
        "api_key_env": "FAKE_KEY",
        "tags": ["local", "jur:ca"],
    }


ENDPOINTS = {
    "a": _local("a"),
    "b": _local("b"),
    "cloud": {**_local("cloud"), "tags": ["cloud", "jur:us"]},
}
LOCAL_ONLY = {
    "classes": {"open": {"treatment": "block", "reach": ["local"], "tiers": ["default"]}},
    "principals": {"team-b": {"classes": ["open"]}},
}


def test_a_traffic_rule_reaching_a_forbidden_endpoint_stops_startup(tmp_path):
    rule = {"name": "to_cloud", "pattern": "x", "strong": "cloud", "weak": "a"}
    result = run_with_policy(
        tmp_path,
        "emit({})",
        policy_extra=LOCAL_ONLY,
        config_extra={"endpoints": ENDPOINTS, "traffic": {"rules": [rule]}},
        expect_ok=False,
    )
    assert result.returncode != 0
    err = result.stderr
    assert "class 'open'" in err and "traffic rule 0 ('to_cloud')" in err
    assert "leaf 'cloud'" in err and "'cloud'" in err


def test_a_canary_reaching_a_forbidden_endpoint_stops_startup(tmp_path):
    result = run_with_policy(
        tmp_path,
        "emit({})",
        policy_extra=LOCAL_ONLY,
        config_extra={
            "endpoints": ENDPOINTS,
            "canary": {"enabled": True, "endpoint": "cloud", "weight": 0.1},
        },
        expect_ok=False,
    )
    assert result.returncode != 0
    err = result.stderr
    assert "class 'open'" in err and "canary_model" in err and "leaf 'cloud'" in err


def test_an_unknown_traffic_key_stops_startup_naming_rule_and_key(tmp_path):
    rule = {"name": "typo", "patern": "x", "strong": "a", "weak": "b"}
    result = run_with_policy(
        tmp_path,
        "emit({})",
        policy=False,
        auth=False,
        config_extra={"traffic": {"rules": [rule]}},
        expect_ok=False,
    )
    assert result.returncode != 0
    assert "`traffic.rules[0]` ('typo')" in result.stderr and "patern" in result.stderr
