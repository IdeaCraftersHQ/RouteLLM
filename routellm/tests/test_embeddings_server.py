"""`POST /v1/embeddings` through the real app, against counting fake upstreams.

Each case builds the real app in process via `create_app` and `TestClient`
with a policy, auth keys and an audit trail, sends requests and returns
the emitted result alongside captured logs. Every upstream is a
`FakeUpstream` on 127.0.0.1; a refused request is checked to have reached
none of them.
"""

import base64
import contextlib
import importlib.util
import io
import json
import logging
import os
import random
import struct
import sys
import textwrap

import pytest
from fastapi.testclient import TestClient

import routellm.config as config_mod
import routellm.openai_server as server
from routellm import controller, telemetry
from routellm.routers.base import Router
from routellm.routers.routers import ROUTER_CLS
from routellm.tests.audit_fixture import audit_section
from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.redact_report import write_report
from routellm.tests.test_audit_server import KEY_A, KEY_B, prompt_hmac, sha

pytestmark = pytest.mark.slow

HAVE_METRICS = importlib.util.find_spec("prometheus_client") is not None
CANARY = "EMBED-CANARY-51c9"
MODEL = "text-embedding-3-small"  # litellm passes `dimensions` only for models it knows take it
_MISSING = object()


class _InProcRandomRouter(Router):
    NO_PARALLEL = True

    def calculate_strong_win_rate(self, prompt):
        return random.random()


class _LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _run(tmp_path, body, *, limits=None, config_extra=None, setup=""):
    keys = tmp_path / "keys.yaml"
    keys.write_text(
        f"""
keys:
  - key_sha256: "{sha(KEY_A)}"
    principal: team-a
    kind: user
  - key_sha256: "{sha(KEY_B)}"
    principal: team-b
    kind: user
"""
    )
    policy = {
        "classes": {
            "open": {
                "treatment": "raw",
                "reach": ["local", "vpn", "cloud"],
                "tiers": ["default", "both", "cloudy"],
            },
            "internal": {"treatment": "raw", "reach": ["local"], "tiers": ["default"]},
            "secret": {"treatment": "redact", "reach": ["local", "vpn"], "tiers": ["default"]},
        },
        "principals": {
            "team-a": {"classes": ["open", "internal", "secret"]},
            "team-b": {"classes": ["open"], **({"limits": limits} if limits else {})},
        },
    }
    pfile = tmp_path / "policy.json"
    pfile.write_text(json.dumps(policy))
    audit = audit_section(tmp_path)
    # A redact class that may leave the host needs the redact transform;
    # the pattern engine needs no model.
    redact = {"engine": "patterns", "store": {"path": str(tmp_path / "redact" / "tokens.db")}}
    redact["harness_report"] = write_report(redact, tmp_path / "harness-report.json")
    extra = {
        "redact": redact,
        "auth": {"keys_file": str(keys)},
        "policy": str(pfile),
        "audit": audit,
        "quota": {"path": str(tmp_path / "q" / "quota.db")},
        **(config_extra or {}),
    }

    orig_environ = os.environ.copy()
    orig_argv = sys.argv[:]
    orig_cwd = os.getcwd()
    orig_random = ROUTER_CLS["random"]
    orig_ctrl_acompletion = controller.acompletion
    orig_app = getattr(server, "app", _MISSING)
    orig_server_acompletion = getattr(server, "acompletion", _MISSING)
    orig_args = server.args
    orig_telemetry_exporter = telemetry._exporter
    orig_system_path = config_mod.SYSTEM_PATH
    logger = logging.getLogger("routellm")
    orig_level = logger.level

    up: dict[str, FakeUpstream] = {}
    log_capture = None
    try:
        config_path = tmp_path / "config.json"
        os.environ["HOME"] = str(tmp_path)
        os.environ["XDG_CONFIG_HOME"] = str(tmp_path / "xdg")
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        os.environ["FAKE_KEY"] = "sk-fake"
        os.environ["ROUTELLM_SYSTEM_CONFIG"] = str(config_path)
        for var in ("ROUTELLM_CONFIG", "ROUTELLM_NO_USER_CONFIG"):
            os.environ.pop(var, None)

        sys.argv = ["x", "--routers", "random"]
        ROUTER_CLS["random"] = _InProcRandomRouter

        for name in ("L", "C", "V", "G", "H", "K1", "K2", "F"):
            up[name] = FakeUpstream(name)

        def ep(model, up_name, tags, embeds=True, **more):
            out = {
                "model": "openai/" + model,
                "api_base": up[up_name].base,
                "api_key_env": "FAKE_KEY",
                "tags": tags,
                "extra": {"max_retries": 0},
                **more,
            }
            if embeds:
                out["capabilities"] = {"embeddings": True}
            return out

        cfg = {
            "endpoints": {
                "emb_local": ep(
                    "text-embedding-3-small",
                    "L",
                    ["local", "jur:ca"],
                    price={"input": 2.0, "output": 0.0},
                ),
                "emb_cloud": ep("emb-cloud", "C", ["cloud", "jur:ca"]),
                "emb_vpn": ep("emb-vpn", "V", ["vpn", "jur:ca"]),
                "emb_gated": ep("emb-gated", "G", ["cloud", "gated", "jur:ca"]),
                "emb_flaky": ep("emb-flaky", "F", ["local", "jur:ca"]),
                "chat": ep("chat", "H", ["local", "jur:ca"], embeds=False),
                "emb_keys": {
                    "model": "openai/emb-keys",
                    "tags": ["local", "jur:ca"],
                    "capabilities": {"embeddings": True},
                    "extra": {"max_retries": 0},
                    "keys": [
                        {"name": "ka", "api_key_env": "FAKE_KEY", "api_base": up["K1"].base},
                        {"name": "kb", "api_key_env": "FAKE_KEY", "api_base": up["K2"].base},
                    ],
                },
            },
            "tiers": {
                "default": {
                    "router": "random",
                    "threshold": 0.0,
                    "strong": "chat",
                    "weak": "emb_local",
                },
                "both": {
                    "router": "random",
                    "threshold": 0.0,
                    "strong": "emb_local",
                    "weak": "emb_cloud",
                },
                "cloudy": {
                    "router": "random",
                    "threshold": 0.0,
                    "strong": "chat",
                    "weak": "emb_cloud",
                },
            },
            "egress_gates": [{"name": "gated", "select": "tag:gated", "deny_classes": ["open"]}],
            "resilience": {"rate_limit_cooldown": True},
        }
        cfg.update(extra)
        config_path.write_text(json.dumps(cfg))

        log_capture = _LogCapture()
        logger.addHandler(log_capture)
        logger.setLevel(logging.DEBUG)

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        emitted: list = []

        ns: dict = {
            "json": json,
            "os": os,
            "sys": sys,
            "UP": up,
            "ep": ep,
            "cfg": cfg,
            "server": server,
            "TestClient": TestClient,
            "AUDIT": audit["path"],
        }

        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            if setup:
                exec(compile(textwrap.dedent(setup), "<test_embeddings_setup>", "exec"), ns)

            server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))

            def H(key, cls="open", **h):
                out = {"Authorization": "Bearer " + key, **h}
                if cls:
                    out["X-Data-Class"] = cls
                return out

            def events():
                try:
                    with open(audit["path"], encoding="utf-8") as fh:
                        return [json.loads(x) for x in fh.read().splitlines()]
                except FileNotFoundError:
                    return []

            def hits(name):
                return [
                    {
                        "path": p,
                        "hop": {k.lower(): v for k, v in h.items()}.get("x-routellm-hop"),
                        "body": b,
                    }
                    for p, h, b in up[name].hits
                ]

            def emit(obj):
                emitted.append(json.loads(json.dumps(obj)))

            with TestClient(server.app, raise_server_exceptions=False) as client:
                server.CONTROLLER.resilience.config.max_retries = 0
                server.CONTROLLER.pick_random = lambda: 0.0  # a weighted draw picks the first key
                server.CONTROLLER.resilience.config.timeout_ms = 600_000
                if server.app.state.quota is not None:
                    server.app.state.quota.clock = lambda: 1_790_000_015.0

                def embed(model, input, key=KEY_A, cls="open", **more):
                    r = client.post(
                        "/v1/embeddings",
                        json={"model": model, "input": input, **more},
                        headers=H(key, cls),
                    )
                    return [r.status_code, r.json()]

                ns.update(
                    {
                        "client": client,
                        "H": H,
                        "events": events,
                        "hits": hits,
                        "embed": embed,
                        "emit": emit,
                    }
                )
                exec(compile(textwrap.dedent(body), "<test_embeddings_body>", "exec"), ns)

        assert emitted, "test body did not call emit()"
        logs = "\n".join(log_capture.lines) + "\n" + stdout_buf.getvalue() + stderr_buf.getvalue()
        return emitted[-1], logs
    finally:
        if log_capture is not None:
            logger.removeHandler(log_capture)
        logger.setLevel(orig_level)
        for fake in list(up.values()):
            fake.server.shutdown()
            fake.server.server_close()
        telemetry.shutdown()
        telemetry._exporter = orig_telemetry_exporter
        ROUTER_CLS["random"] = orig_random
        controller.acompletion = orig_ctrl_acompletion
        if orig_app is _MISSING:
            if hasattr(server, "app"):
                delattr(server, "app")
        else:
            server.app = orig_app
        if orig_server_acompletion is _MISSING:
            if hasattr(server, "acompletion"):
                delattr(server, "acompletion")
        else:
            server.acompletion = orig_server_acompletion
        server.args = orig_args
        config_mod.SYSTEM_PATH = orig_system_path
        sys.argv[:] = orig_argv
        os.chdir(orig_cwd)
        os.environ.clear()
        os.environ.update(orig_environ)


def test_every_input_shape_is_embedded_and_answered_in_openai_shape(tmp_path):
    extra = {}
    if HAVE_METRICS:
        extra["metrics"] = {"enabled": True}
    out, logs = _run(
        tmp_path,
        f"""
sent = {{
    "text": embed("emb_local", "hello {CANARY}"),
    "texts": embed("emb_local", ["a", "bb"]),
    "tokens": embed("emb_local", [1, 2, 3]),
    "token_lists": embed("emb_local", [[1, 2], [3]]),
    "tier": embed("default", "via tier"),
    "b64": embed("emb_local", "x", encoding_format="base64", dimensions=3, user="u-1"),
}}
snap = server.app.state.ledger.snapshot()
scrape = client.get("/metrics", headers=H("{KEY_A}")).text if {HAVE_METRICS!r} else ""
emit({{"sent": sent, "L": hits("L"), "H": hits("H"), "events": events(),
       "raw_audit": open(AUDIT).read(), "scrape": scrape,
       "ledger": {{f"{{k[0]}}|{{k[1]}}": v.requests for k, v in snap.items()}}}})
""",
        config_extra=extra,
    )
    sent = out["sent"]
    assert {k: v[0] for k, v in sent.items()} == dict.fromkeys(sent, 200)
    text = sent["text"][1]
    assert text["object"] == "list" and text["model"] == MODEL
    length = float(len(f"hello {CANARY}"))
    assert text["data"] == [{"object": "embedding", "index": 0, "embedding": [0.0, length, 0.5]}]
    assert text["usage"] == {"prompt_tokens": 1, "total_tokens": 1}
    assert [d["embedding"] for d in sent["texts"][1]["data"]] == [[0.0, 1.0, 0.5], [1.0, 2.0, 0.5]]
    assert [d["embedding"] for d in sent["tokens"][1]["data"]] == [[0.0, 3.0, 0.5]]
    assert [d["index"] for d in sent["token_lists"][1]["data"]] == [0, 1]
    assert sent["tier"][1]["routellm"]["path"] == [{"tier": "default"}]
    assert text["routellm"]["path"] == [{"tier": None}]
    assert text["routellm"]["cost_usd"] == pytest.approx(2.0 / 1e6)

    (vector,) = sent["b64"][1]["data"]
    raw = base64.b64decode(vector["embedding"])
    assert list(struct.unpack("<3f", raw)) == [0.0, 1.0, 0.5]

    # The upstream got each input exactly as sent, and never `encoding_format`.
    bodies = [h["body"] for h in out["L"]]
    assert [b["input"] for b in bodies] == [
        f"hello {CANARY}",
        ["a", "bb"],
        [1, 2, 3],
        [[1, 2], [3]],
        "via tier",
        "x",
    ]
    assert {b["model"] for b in bodies} == {MODEL}
    assert all(h["path"].endswith("/embeddings") and h["hop"] == "1" for h in out["L"])
    assert "encoding_format" not in bodies[-1]
    assert (bodies[-1]["dimensions"], bodies[-1]["user"]) == (3, "u-1")
    assert out["H"] == []  # the tier's chat side is never called

    first = out["events"][0]
    assert first["route"] == "embeddings" and first["outcome"] == "served"
    assert (first["endpoint"], first["reach"], first["jur"]) == ("emb_local", ["local"], "ca")
    assert first["principal"] == "team-a" and first["effective_class"] == "open"
    assert first["prompt_hmac"] == prompt_hmac(f"hello {CANARY}")
    assert (first["tokens_in"], first["cache"]) == (1, "bypass")
    assert first["cost_usd"] == pytest.approx(2.0 / 1e6)
    assert out["events"][4]["entry_tier"] == "default"
    assert CANARY not in out["raw_audit"], [
        ln for ln in out["raw_audit"].splitlines() if CANARY in ln
    ]
    assert CANARY not in logs.split("@@RESULT@@")[0]
    assert out["ledger"] == {"team-a|emb_local": 6}
    if HAVE_METRICS:
        assert 'endpoint="emb_local"' in out["scrape"] and 'tier="default"' in out["scrape"]


def test_a_class_denied_cloud_reach_cannot_embed_on_a_cloud_endpoint(tmp_path):
    out, _ = _run(
        tmp_path,
        """
chat = client.post("/v1/chat/completions", headers=H(KEY, "internal"),
                   json={"model": "cloudy", "messages": [{"role": "user", "content": "x"}]})
sent = {
    "endpoint": embed("emb_cloud", "x", cls="internal"),
    "tier": embed("cloudy", "x", cls="internal"),
    "chat": [chat.status_code, chat.json()],
    "open": embed("emb_cloud", "x"),
}
emit({"sent": sent, "C": len(UP["C"].hits), "H": len(UP["H"].hits), "events": events()})
""".replace("KEY", repr(KEY_A)),
    )
    sent = out["sent"]
    status, body = sent["endpoint"]
    assert status == 403
    assert body["message"].startswith("policy:internal:reach: 'emb_cloud'")
    # Through a tier the class may not enter: the very refusal chat gives.
    assert sent["tier"][0] == sent["chat"][0] == 403
    assert sent["tier"][1]["message"] == sent["chat"][1]["message"]
    # The same endpoint serves a class allowed the cloud; the refusals
    # above reached no upstream at all.
    assert sent["open"][0] == 200
    assert out["C"] == 1 and out["H"] == 0
    refused = [e for e in out["events"] if e["outcome"] == "refused"]
    assert [(e["route"], e["reason"]) for e in refused] == [
        ("chat", "policy_denied"),
        ("embeddings", "policy_denied"),
        ("embeddings", "policy_denied"),
    ]
    assert all(e["endpoint"] is None for e in refused)


def test_gates_redaction_auth_and_fitness_refuse_before_any_call(tmp_path):
    out, _ = _run(
        tmp_path,
        f"""
def raw(headers, body):
    r = client.post("/v1/embeddings", json=body, headers=headers)
    return [r.status_code, r.json()]
sent = {{
    "gate": embed("emb_gated", "x"),
    "redact_vpn": embed("emb_vpn", "x", cls="secret"),
    "redact_local": embed("emb_local", "kept {CANARY}", cls="secret"),
    "not_embedding": embed("chat", "x"),
    "ambiguous_tier": embed("both", "x"),
    "unknown": embed("nope", "x"),
    "no_key": raw({{"X-Data-Class": "open"}}, {{"model": "emb_local", "input": "x"}}),
    "bad_key": raw(H("sk-nope"), {{"model": "emb_local", "input": "x"}}),
    "class_not_allowed": embed("emb_local", "x", key={KEY_B!r}, cls="internal"),
    "empty_input": embed("emb_local", []),
    "loop": raw({{**H({KEY_A!r}), "X-RouteLLM-Hop": "1"}}, {{"model": "emb_local", "input": "x"}}),
}}
emit({{"sent": sent, "events": events(), "L": hits("L"),
       "others": {{n: len(UP[n].hits) for n in ("C", "V", "G", "H")}}}})
""",
    )
    sent = out["sent"]
    assert {k: v[0] for k, v in sent.items()} == {
        "gate": 403,
        "redact_vpn": 403,
        "redact_local": 200,
        "not_embedding": 400,
        "ambiguous_tier": 400,
        "unknown": 400,
        "no_key": 401,
        "bad_key": 401,
        "class_not_allowed": 403,
        "empty_input": 422,
        "loop": 508,
    }
    assert sent["gate"][1]["message"].startswith("gate:gated:")
    assert sent["redact_vpn"][1]["message"].startswith("redact:secret:aux_not_local")
    assert "embeddings: true" in sent["not_embedding"][1]["message"]
    assert "emb_cloud, emb_local" in sent["ambiguous_tier"][1]["message"]
    assert out["others"] == {"C": 0, "V": 0, "G": 0, "H": 0}
    # A redact class embeds on a local endpoint only, and the text is not rewritten.
    assert [h["body"]["input"] for h in out["L"]] == [f"kept {CANARY}"]
    events = out["events"]
    assert len(events) == len(sent)
    assert {e["route"] for e in events} == {"embeddings"}
    reasons = [e["reason"] for e in events]
    assert reasons.count("policy_denied") == 2 and reasons.count("routing_error") == 3
    assert {"unauthorized", "class_refused", "invalid_request", "loop_detected"} <= set(reasons)


_DIMS_ENDPOINT = """
cfg["endpoints"]["emb_dims"] = ep("emb-dims", "V", ["local", "jur:ca"],
                                  extra={"max_retries": 0, "allowed_openai_params": ["dimensions"]})
open(os.environ["ROUTELLM_SYSTEM_CONFIG"], "w").write(json.dumps(cfg))
"""


def test_dimensions_litellm_will_not_send_is_a_400_before_any_call(tmp_path):
    out, _ = _run(
        tmp_path,
        """
sent = {
    "dims": embed("emb_cloud", "x", dimensions=8),
    "dims_keys": embed("emb_keys", "x", dimensions=8),
    "dims_user": embed("emb_cloud", "x", dimensions=8, user="u-1"),
    "allowed": embed("emb_dims", "x", dimensions=8),
}
emit({"sent": sent, "events": events(), "V": hits("V"),
      "others": {n: len(UP[n].hits) for n in ("C", "K1", "K2")}})
""",
        setup=_DIMS_ENDPOINT,
    )
    sent = out["sent"]
    assert {k: v[0] for k, v in sent.items()} == {
        "dims": 400,
        "dims_keys": 400,
        "dims_user": 400,
        "allowed": 200,
    }
    message = sent["dims"][1]["message"]
    assert message.startswith("dimensions is not supported for endpoint 'emb_cloud'")
    assert "'openai/emb-cloud'" in message
    assert "one of dimensions, user" in sent["dims_user"][1]["message"]
    # Refused inside litellm: neither the endpoint nor any of its keys was called.
    assert out["others"] == {"C": 0, "K1": 0, "K2": 0}
    reasons = [(e["outcome"], e["reason"]) for e in out["events"][:3]]
    assert reasons == [("refused", "routing_error")] * 3
    # An endpoint that allows the parameter sends it.
    assert [h["body"]["dimensions"] for h in out["V"]] == [8]


def test_the_ollama_embed_route_runs_this_pipeline(tmp_path):
    out, _ = _run(
        tmp_path,
        """
def native(body, cls="open", key=KEY, **h):
    r = client.post("/api/embed", json=body, headers=H(key, cls, **h))
    return [r.status_code, r.json()]
sent = {
    "served": native({"model": "emb_local", "input": ["a", "bb"]}),
    "reach": native({"model": "emb_cloud", "input": "x"}, cls="internal"),
    "gate": native({"model": "emb_gated", "input": "x"}),
    "loop": native({"model": "emb_local", "input": "x"}, **{"X-RouteLLM-Hop": "1"}),
}
emit({"sent": sent, "events": events(), "L": len(UP["L"].hits),
      "others": {n: len(UP[n].hits) for n in ("C", "G")}})
""".replace("KEY", repr(KEY_A)),
    )
    sent = out["sent"]
    assert {k: v[0] for k, v in sent.items()} == {
        "served": 200,
        "reach": 403,
        "gate": 403,
        "loop": 508,
    }
    assert sent["served"][1]["embeddings"] == [[0.0, 1.0, 0.5], [1.0, 2.0, 0.5]]
    assert sent["reach"][1]["error"].startswith("policy:internal:reach: 'emb_cloud'")
    assert sent["gate"][1]["error"].startswith("gate:gated:")
    assert out["L"] == 1 and out["others"] == {"C": 0, "G": 0}
    events = out["events"]
    assert {e["route"] for e in events} == {"embeddings"}
    served = events[0]
    assert (served["outcome"], served["endpoint"]) == ("served", "emb_local")
    assert served["prompt_hmac"] == prompt_hmac("a\nbb")
    assert served["cost_usd"] == pytest.approx(2 * 2.0 / 1e6)
    assert [e["reason"] for e in events[1:]] == ["policy_denied", "policy_denied", "loop_detected"]


def test_key_rotation_retries_and_failure_classes_on_a_failing_upstream(tmp_path):
    out, logs = _run(
        tmp_path,
        """
UP["K1"].mode = "429"
UP["K1"].retry_after = "300"
calls = []
def flaky(body):
    calls.append(1)
    return "500" if len(calls) == 1 else "ok"
UP["F"].mode = flaky
server.CONTROLLER.resilience.config.max_retries = 1
server.CONTROLLER.resilience.config.initial_backoff_ms = 1
rotated = [embed("emb_keys", "x"), embed("emb_keys", "y")]
retried = embed("emb_flaky", "x")
UP["F"].mode = "500"
failed = embed("emb_flaky", "x")
UP["K2"].mode = "429"
UP["K2"].retry_after = "120"
cooling = client.post("/v1/embeddings", json={"model": "emb_keys", "input": "z"},
                      headers=H(KEY))
emit({"rotated": rotated, "retried": retried, "failed": failed,
      "cooling": [cooling.status_code, cooling.headers.get("retry-after"), cooling.json()],
      "hits": {n: len(UP[n].hits) for n in ("K1", "K2", "F")}, "events": events()})
""".replace("KEY", repr(KEY_A)),
    )
    assert [r[0] for r in out["rotated"]] == [200, 200]
    assert out["rotated"][0][1]["routellm"]["path"][0]["key"] == "kb"
    assert out["retried"][0] == 200
    status, body = out["failed"]
    assert status == 502 and "request id" in body["message"] and "boom" not in json.dumps(body)
    status, retry, _ = out["cooling"]
    assert status == 503 and 100 <= int(retry) <= 120
    # ka once (then cooling, skipped without a call), kb for both requests and the last;
    # the flaky endpoint answered on its retry, then failed twice.
    assert out["hits"] == {"K1": 1, "K2": 3, "F": 4}
    first, second = out["events"][0], out["events"][1]
    walk = [(w["endpoint"], w.get("key"), w["outcome"]) for w in first["routing"]["walk"]]
    assert walk == [("emb_keys", "ka", "failed"), ("emb_keys", "kb", "served")]
    assert first["routing"]["walk"][0]["failure_class"] == "rate_limit"
    assert second["routing"]["key"] == "kb"
    assert "walk" not in second["routing"]  # the usable key goes first; ka is never called
    failed_event = out["events"][3]
    assert (failed_event["outcome"], failed_event["reason"]) == ("failed", "provider_error")
    assert failed_event["routing"]["walk"][0]["failure_class"] == "transient"
    assert out["events"][4]["reason"] == "endpoints_cooling"
    assert "sk-fake" not in logs


def test_quota_admits_and_charges_an_embedding_like_a_chat(tmp_path):
    out, _ = _run(
        tmp_path,
        f"""
import dataclasses
first = embed("emb_local", "x", key={KEY_B!r})
second = embed("emb_local", "x", key={KEY_B!r})
usage = dataclasses.asdict(server.app.state.quota.store.usage("team-b", "2026-09"))
emit({{"first": first[0], "second": second, "usage": usage, "L": len(UP["L"].hits)}})
""",
        limits={"requests_per_minute": 1, "budget_usd": 1.0},
    )
    assert out["first"] == 200
    status, body = out["second"]
    assert status == 429 and body["code"] == "quota_rate"
    assert out["L"] == 1
    assert out["usage"]["requests"] == 1 and out["usage"]["tokens_in"] == 1
    assert out["usage"]["cost_usd"] == pytest.approx(2.0 / 1e6)


_TRACING = """
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import routellm.telemetry as telemetry
MEM = InMemorySpanExporter()
telemetry._exporter = lambda config: MEM
"""


@pytest.mark.needs("telemetry")
def test_the_request_and_its_attempt_are_traced_as_embeddings(tmp_path):
    out, _ = _run(
        tmp_path,
        """
embed("emb_local", "x")
telemetry._provider.force_flush()
emit({"spans": [{"name": s.name, "attrs": dict(s.attributes)} for s in MEM.get_finished_spans()]})
""",
        setup=_TRACING,
        config_extra={"telemetry": {"enabled": True}},
    )
    ops = {s["name"]: s["attrs"].get("gen_ai.operation.name") for s in out["spans"]}
    assert ops.get(f"embeddings openai/{MODEL}") == "embeddings"
    request = next(s for s in out["spans"] if s["name"].startswith("POST"))
    assert request["attrs"]["gen_ai.operation.name"] == "embeddings"
    assert request["attrs"]["routellm.endpoint"] == "emb_local"
    assert request["attrs"]["gen_ai.usage.input_tokens"] == 1
