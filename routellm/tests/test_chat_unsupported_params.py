"""A chat parameter litellm will not send to a candidate's model.

litellm's own parameter mapping refuses a parameter it does not know the
provider to take (`UnsupportedParamsError`), before any request is sent.
That candidate cannot take the request as sent, which says nothing
about the endpoint's health: the walk moves on to the next candidate,
which may be another provider that takes it, and records the step as
`unsupported`. Only when no candidate could take the request does the
client get a 400 naming the endpoint, its model and the parameter. The
endpoint is never cooled, its breaker never hears of it, no retry is
spent and no candidate failure is counted.

`mistral/` stands in for a provider whose mapping refuses `logit_bias`
and `presence_penalty` (it speaks the OpenAI shape, so a fake can answer
it when it does take the request); `openai/` takes both. One process
serves one app, so the case runs in a subprocess against `FakeUpstream`s
on 127.0.0.1 and prints one JSON line.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from routellm.tests.audit_fixture import audit_section
from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[2]
HAVE_METRICS = importlib.util.find_spec("prometheus_client") is not None
REFUSING = "mistral/mistral-small"
REFUSING_ENDPOINTS = ("mis", "mis2", "mis_keys")

_SCRIPT = """
import json, os, sys
sys.argv = ["x", "--routers", "random"]
os.environ["ROUTELLM_SYSTEM_CONFIG"] = {config!r}
import routellm.openai_server as server
from routellm.routers.routers import ROUTER_CLS
class _Strong:
    def route(self, prompt, threshold, pair):
        return pair.strong
ROUTER_CLS["pin_strong"] = lambda **_: _Strong()
server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
from fastapi.testclient import TestClient

MESSAGES = [{{"role": "user", "content": "hi"}}]
SENDS = {sends!r}
out = {{"sent": {{}}}}
with TestClient(server.app, raise_server_exceptions=False) as client:
    c = server.CONTROLLER
    c.resilience.config.max_retries = 2  # a retry spent on a refusal would show
    c.resilience.config.timeout_ms = 600_000
    c.pick_random = lambda: 0.0  # a group draws its first member first
    for name, (path, body) in SENDS.items():
        r = client.post(path, json=body)
        try:
            payload = r.json()
        except ValueError:
            payload = r.text
        out["sent"][name] = [r.status_code, payload]
    out["breakers"] = {{
        k: {{"failures": cb.failures, "state": cb.state.value}} for k, cb in c.resilience.cb_map.items()
    }}
    out["cooling"] = sorted(c.resilience.cooldowns)
    out["metrics"] = client.get("/metrics").text if {metrics!r} else ""
out["audit"] = open({audit!r}).read()
print("@@RESULT@@" + json.dumps(out))
"""


def _chat(model, stream=False, **params):
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}], **params}
    return ["/v1/chat/completions", {**body, "stream": stream}]


#: What the client sends, by case name: (path, body).
SENDS = {
    "single": _chat("single", logit_bias={"1": 1}),
    "single_stream": _chat("single", stream=True, logit_bias={"1": 1}),
    "sibling": _chat("sibling", logit_bias={"1": 1}),
    "sibling_stream": _chat("sibling", stream=True, logit_bias={"1": 1}),
    "both": _chat("both", logit_bias={"1": 1}),
    "keys": _chat("keyed", logit_bias={"1": 1}),
    "group": _chat("grouped", logit_bias={"1": 1}),
    "group_none": _chat("grouped_none", logit_bias={"1": 1}),
    "drop_all": _chat("dropping", logit_bias={"1": 1}),
    "drop_named": _chat("dropping_named", logit_bias={"1": 1}),
    "allowed": _chat("allowing", logit_bias={"1": 1}),
    "cohere": [
        "/v2/chat",
        {
            "model": "single",
            "messages": [{"role": "user", "content": "hi"}],
            "presence_penalty": 0.5,
        },
    ],
    "completions": ["/v1/completions", {"model": "single", "prompt": "hi", "logit_bias": {"1": 1}}],
}


def _serve(tmp_path):
    fakes = {n: FakeUpstream(n) for n in ("M", "M2", "K1", "K2", "O", "D", "DN", "A")}

    def ep(model, fake, **more):
        return {"model": model, "api_base": fakes[fake].base, "api_key_env": "FAKE_KEY", **more}

    def tier(strong, weak):
        return {"router": "pin_strong", "threshold": 0.0, "strong": strong, "weak": weak}

    audit = audit_section(tmp_path)
    config = {
        "endpoints": {
            "mis": ep(REFUSING, "M"),
            "mis2": ep(REFUSING, "M2"),
            "mis_keys": {
                "model": REFUSING,
                "keys": [
                    {"name": "ka", "api_key_env": "FAKE_KEY", "api_base": fakes["K1"].base},
                    {"name": "kb", "api_key_env": "FAKE_KEY", "api_base": fakes["K2"].base},
                ],
            },
            "oai": ep("openai/m", "O"),
            "mis_drop": ep(REFUSING, "D", drop_params=True),
            "mis_drop_named": ep(REFUSING, "DN", drop_params=["logit_bias"]),
            "mis_allowed": ep(REFUSING, "A", extra={"allowed_openai_params": ["logit_bias"]}),
        },
        "groups": {
            "pool": {"members": {"mis": 1, "oai": 1}},
            "pool_none": {"members": {"mis": 1, "mis2": 1}},
        },
        "tiers": {
            "default": tier("oai", "oai"),
            "single": tier("mis", "mis"),
            "sibling": tier("mis", "oai"),
            "both": tier("mis", "mis2"),
            "keyed": tier("mis_keys", "mis_keys"),
            "grouped": tier("pool", "pool"),
            "grouped_none": tier("pool_none", "pool_none"),
            "dropping": tier("mis_drop", "mis_drop"),
            "dropping_named": tier("mis_drop_named", "mis_drop_named"),
            "allowing": tier("mis_allowed", "mis_allowed"),
        },
        "audit": audit,
        "metrics": {"enabled": HAVE_METRICS},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    script = _SCRIPT.format(
        config=str(path), audit=audit["path"], sends=SENDS, metrics=HAVE_METRICS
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
    out = json.loads(line.split("@@RESULT@@", 1)[1])
    out["hits"] = {n: [b for _p, _h, b in f.hits] for n, f in fakes.items()}
    out["events"] = [json.loads(x) for x in out.pop("audit").splitlines()]
    return out


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    return _serve(tmp_path_factory.mktemp("unsupported"))


def _walk(event):
    return [(w["endpoint"], w.get("key"), w["outcome"]) for w in event["routing"]["walk"]]


def _event(served, name):
    """The audit event of case `name`; a stream writes one at its start and one at its end."""
    index = list(SENDS).index(name)
    by_request = {}
    for event in served["events"]:
        by_request.setdefault(event["request_id"], event)
    return list(by_request.values())[index]


def test_statuses(served):
    assert {k: v[0] for k, v in served["sent"].items()} == {
        "single": 400,
        "single_stream": 400,
        "sibling": 200,
        "sibling_stream": 200,
        "both": 400,
        "keys": 400,
        "group": 200,
        "group_none": 400,
        "drop_all": 200,
        "drop_named": 200,
        "allowed": 200,
        "cohere": 400,
        "completions": 400,
    }


def test_the_400_names_the_endpoint_model_and_parameter(served):
    sent = served["sent"]
    message = sent["single"][1]["message"]
    assert message.startswith("logit_bias is not supported for endpoint 'mis'")
    assert f"(model {REFUSING!r})" in message
    assert "extra.allowed_openai_params" in message
    assert sent["single_stream"][1]["message"] == message
    # Every candidate refused: the routed pick is named, and the others.
    assert sent["both"][1]["message"].startswith("logit_bias is not supported for endpoint 'mis'")
    assert "'mis2'" in sent["both"][1]["message"]
    assert "endpoint 'mis_keys'" in sent["keys"][1]["message"]


def test_adapter_routes_answer_in_their_own_error_shape(served):
    cohere = served["sent"]["cohere"][1]
    assert cohere["message"].startswith("presence_penalty is not supported for endpoint 'mis'")
    completions = served["sent"]["completions"][1]["error"]
    assert completions["message"].startswith("logit_bias is not supported for endpoint 'mis'")


def test_no_refusing_upstream_is_called(served):
    hits = {n: len(h) for n, h in served["hits"].items()}
    assert (hits["M"], hits["M2"], hits["K1"], hits["K2"]) == (0, 0, 0, 0)
    # The candidates that could take the request did, once each.
    assert hits["O"] == 3  # sibling, sibling_stream, group


def test_the_walk_moves_past_an_unsupported_candidate(served):
    assert _walk(_event(served, "sibling")) == [
        ("mis", None, "unsupported"),
        ("oai", None, "served"),
    ]
    assert _walk(_event(served, "sibling_stream"))[0] == ("mis", None, "unsupported")
    group = _walk(_event(served, "group"))
    assert group == [("mis", None, "unsupported"), ("oai", None, "served")]
    step = _event(served, "sibling")["routing"]["walk"][0]
    assert step["reason"] == "params:logit_bias"
    assert "failure_class" not in step


def test_the_refusal_is_audited_as_refused(served):
    for name in ("single", "single_stream", "both", "keys", "group_none", "cohere", "completions"):
        event = _event(served, name)
        assert (event["outcome"], event["reason"], event["status"]) == (
            "refused",
            "routing_error",
            400,
        ), name
    # The endpoint's next key would be refused alike: the walk leaves it.
    assert _walk(_event(served, "keys")) == [("mis_keys", "ka", "unsupported")]
    assert {w[2] for w in _walk(_event(served, "both"))} == {"unsupported"}


def test_the_endpoint_state_is_untouched(served):
    for slot, state in served["breakers"].items():
        assert state == {"failures": 0, "state": "closed"}, slot
    assert served["cooling"] == []
    if not HAVE_METRICS:
        return
    lines = [ln for ln in served["metrics"].splitlines() if not ln.startswith("#")]
    for endpoint in REFUSING_ENDPOINTS:
        tagged = f'endpoint="{endpoint}"'
        failed = [
            ln for ln in lines if ln.startswith("routellm_candidate_failures") and tagged in ln
        ]
        retried = [
            ln for ln in lines if ln.startswith("routellm_upstream_retries") and tagged in ln
        ]
        assert failed == [] and retried == [], endpoint


def test_drop_params_and_allowed_params_are_respected(served):
    hits = served["hits"]
    assert [("logit_bias" in b) for b in hits["D"]] == [False]
    assert [("logit_bias" in b) for b in hits["DN"]] == [False]
    assert [b.get("logit_bias") for b in hits["A"]] == [{"1": 1.0}]
