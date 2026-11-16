"""The server against what heo's assist client really sends.

`cassettes/heo/chat` and `cassettes/heo/cooldown` hold one round trip each,
recorded with xrr from heo's own client code (its OpenAI-compatible
provider with a bearer key) against this server on a stub upstream.
`cassettes/heo/harness.go.txt` is the harness that recorded them: build it
beside a copy of heo's `internal/assist`, point `BASE`, `KEY`, `MODEL` and
`CASSETTE_DIR` at a running server, and run it to re-record. The key is
redacted in the cassette, so the tests below send their own.

Replay is the default: each test sends the recorded request, byte for
byte, to the real app and checks what heo's client needs back. Nothing
leaves the loopback interface and no upstream is paid.
"""

import json
from pathlib import Path

import pytest
import yaml

from routellm.tests.test_audit_server import KEY_A, KEY_B, _run

CASSETTES = Path(__file__).parent / "cassettes" / "heo"

# Top-level response fields the OpenAI SDK heo uses reads or decodes.
SDK_FIELDS = {"id", "object", "created", "model", "choices", "usage"}


def _load(name):
    """The recorded `(request, response)` payloads of one heo round trip."""
    (req_file,) = (CASSETTES / name).glob("*.req.yaml")
    resp_file = req_file.with_name(req_file.name.replace(".req.", ".resp."))
    return (
        yaml.safe_load(req_file.read_text())["payload"],
        yaml.safe_load(resp_file.read_text())["payload"],
    )


def _send(req, key=KEY_A, headers=None, body=None):
    """Python source posting heo's recorded request to the app under test."""
    sent = {
        "Content-Type": req["headers"]["Content-Type"],
        "Accept": req["headers"]["Accept"],
        "Authorization": f"Bearer {key}" if key else None,
        **(headers or {}),
    }
    sent = {k: v for k, v in sent.items() if v}
    raw = req["body"] if body is None else body
    path = "/" + req["url"].split("/", 3)[3]
    return f"client.post({path!r}, content={raw.encode()!r}, headers={sent!r})"


def test_recorded_request_is_what_heo_documents():
    """Pins the fixture itself: a non-streaming, bearer-keyed chat call."""
    req, resp = _load("chat")
    body = json.loads(req["body"])
    assert req["method"] == "POST" and req["url"].endswith("/v1/chat/completions")
    assert "stream" not in body and "stream_options" not in body
    assert body["model"] == "default"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["temperature"] == 0.2
    assert "Authorization" in req["headers"]
    assert resp["status"] == 200


@pytest.mark.slow
def test_chat_completion_accepts_heos_request_and_answers_what_it_reads(tmp_path):
    req, recorded = _load("chat")
    sent = json.loads(req["body"])
    out = _run(
        tmp_path,
        f"""
r = {_send(req)}
emit({{"status": r.status_code, "ctype": r.headers["content-type"], "body": r.json(),
       "hits": [(h[0], h[1], h[2]) for h in A.hits + B.hits], "events": events()}})
""",
        policy=False,
    )
    assert out["status"] == 200
    assert out["ctype"].startswith("application/json")  # no stream was asked, none sent

    body = out["body"]
    assert SDK_FIELDS <= set(body)
    assert SDK_FIELDS <= set(json.loads(recorded["body"]))
    assert body["object"] == "chat.completion"
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"].startswith("hello from ")  # what heo reads
    assert choice["finish_reason"] == "stop"
    assert set(body["usage"]) >= {"prompt_tokens", "completion_tokens", "total_tokens"}

    # What the routed upstream received: heo's messages and temperature,
    # no stream, and the server's own upstream key rather than heo's.
    ((path, headers, upstream),) = out["hits"]
    assert path == "/v1/chat/completions"
    assert upstream["messages"] == sent["messages"]
    assert upstream["temperature"] == sent["temperature"]
    assert "stream" not in upstream
    assert {k.lower(): v for k, v in headers.items()}["authorization"] == "Bearer sk-fake"
    assert KEY_A not in json.dumps(headers)

    # The model name heo sent reached the router as the entry tier.
    (event,) = out["events"]
    assert event["entry_tier"] == sent["model"] and event["status"] == 200


@pytest.mark.slow
@pytest.mark.parametrize("model", ["default", "router-random-0.5", "default:router-random-0.5"])
def test_every_documented_model_form_is_accepted_unchanged(tmp_path, model):
    req, _ = _load("chat")
    body = json.dumps({**json.loads(req["body"]), "model": model})
    out = _run(
        tmp_path,
        f"""
r = {_send(req, body=body)}
emit({{"status": r.status_code, "events": events()}})
""",
        policy=False,
    )
    assert out["status"] == 200
    assert out["events"][0]["entry_tier"] == "default"


@pytest.mark.slow
def test_per_caller_bearer_key_resolves_to_its_principal(tmp_path):
    req, _ = _load("chat")
    out = _run(
        tmp_path,
        f"""
sent = {{
  "a": {_send(req, KEY_A)}.status_code,
  "b": {_send(req, KEY_B)}.status_code,
  "wrong": {_send(req, "sk-wrong")}.status_code,
  "none": {_send(req, None)}.status_code,
}}
emit({{"sent": sent, "events": events()}})
""",
        policy=False,
    )
    assert out["sent"] == {"a": 200, "b": 200, "wrong": 401, "none": 401}
    assert [(e["principal"], e["outcome"]) for e in out["events"]] == [
        ("team-a", "served"),
        ("team-b", "served"),
        (None, "refused"),
        (None, "refused"),
    ]


@pytest.mark.slow
def test_heo_sends_no_data_class_so_a_policy_needs_a_default_class(tmp_path):
    """heo's client cannot add headers: with a policy, the class must default."""
    req, _ = _load("chat")

    def run(name, extra):
        (tmp_path / name).mkdir()
        return _run(
            tmp_path / name,
            f"""
r = {_send(req)}
emit({{"status": r.status_code, "events": events()}})
""",
            policy_extra=extra,
        )

    refused = run("without", None)
    assert refused["status"] == 400
    assert refused["events"][0]["reason"] == "class_refused"

    served = run("with", {"default_class": "open"})
    assert served["status"] == 200
    assert served["events"][0]["data_class"] == "open"
    assert served["events"][0]["principal"] == "team-a"


@pytest.mark.slow
def test_cooldown_is_a_503_with_retry_after_for_heos_request(tmp_path):
    req, recorded = _load("cooldown")
    out = _run(
        tmp_path,
        f"""
A.mode = B.mode = "429"
A.retry_after, B.retry_after = 45, 60
r = {_send(req)}
emit({{"status": r.status_code, "headers": dict(r.headers), "body": r.json(),
       "events": events()}})
""",
        policy=False,
        config_extra={"resilience": {"rate_limit_cooldown": True, "max_retries": 0}},
    )
    assert out["status"] == 503  # not a 502, not a 429
    # The soonest cooldown end, whole seconds rounded up: 45s minus the
    # moments spent getting here.
    assert 40 <= int(out["headers"]["retry-after"]) <= 45
    body = out["body"]
    assert body["type"] == "server_error" and body["request_id"] in body["message"]
    assert "rate-limited" in body["message"]

    # Same shape as what heo's client recorded.
    assert recorded["status"] == 503
    assert recorded["headers"]["Retry-After"].isdigit()
    assert set(json.loads(recorded["body"])) == set(body)
    assert out["events"][0]["outcome"] == "failed" and out["events"][0]["status"] == 503
