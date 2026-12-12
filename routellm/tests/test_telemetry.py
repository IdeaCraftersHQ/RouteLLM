"""OpenTelemetry spans for the request pipeline, through the real app.

Server cases run in process against local fake upstreams with the OTLP
exporter swapped for the SDK's in-memory one; fresh-interpreter
import-isolation tests run in a subprocess. Nothing leaves the machine.
"""

import json

import pytest

from routellm.config import ConfigError
from routellm.server_config import build_telemetry_config
from routellm.tests import optional, test_audit_server
from routellm.tests.test_audit_server import CANARY, KEY_A, KEY_B, _run, _run_subproc

pytestmark = pytest.mark.slow


# Swaps the exporter before the app's lifespan configures telemetry, and
# gives the case body `spans()`: every finished span, as plain data.
_MEMORY = """
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import routellm.telemetry as telemetry
MEM = InMemorySpanExporter()
telemetry._exporter = lambda config: MEM
def _hex(n, w):
    return format(n, "0%dx" % w)
def spans():
    telemetry._provider.force_flush()
    return [
        {
            "name": s.name,
            "kind": s.kind.name,
            "trace": _hex(s.context.trace_id, 32),
            "id": _hex(s.context.span_id, 16),
            "parent": _hex(s.parent.span_id, 16) if s.parent else None,
            "status": s.status.status_code.name,
            "attrs": dict(s.attributes),
            "start": s.start_time,
            "end": s.end_time,
        }
        for s in MEM.get_finished_spans()
    ]
"""

# Refuses the SDK and the exporter, as an install without the extra does.
_NO_SDK = """
import importlib.abc
class _Absent(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.startswith(("opentelemetry.sdk", "opentelemetry.exporter")):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return None
sys.meta_path.insert(0, _Absent())
"""

# Records every `opentelemetry` import made by a routellm module.
_IMPORT_WATCH = """
import builtins
OTEL_FROM_ROUTELLM = []
_real_import = builtins.__import__
def _watch(name, globals=None, *args, **kwargs):
    caller = (globals or {}).get("__name__", "")
    if name.startswith("opentelemetry") and caller.startswith("routellm"):
        OTEL_FROM_ROUTELLM.append([caller, name])
    return _real_import(name, globals, *args, **kwargs)
builtins.__import__ = _watch
"""

_IMPORTED = "import routellm.openai_server as server\n"


def _literal(code):
    """`code` escaped for the preamble, which is a format string."""
    return code.replace("{", "{{").replace("}", "}}")


PRICED = {
    "a": {"price": {"input": 4.0, "output": 4.0}},
    "b": {"price": {"input": 1.0, "output": 1.0}},
}
COST_A = 24 / 1e6
OPEN = {"X-Data-Class": "open"}


def _traced(
    monkeypatch, tmp_path, body, *, telemetry=None, insert=_MEMORY, subproc=False, **kwargs
):
    """Run `body` in the app with `telemetry:` set (enabled by default)."""
    if insert is _MEMORY:
        optional.importorskip("opentelemetry.sdk", "telemetry")
    section = {"enabled": True, **(telemetry or {})}
    config_extra = {"telemetry": section, **kwargs.pop("config_extra", {})}
    if subproc or insert is not _MEMORY:
        monkeypatch.setattr(
            test_audit_server,
            "_PREAMBLE",
            test_audit_server._PREAMBLE.replace(_IMPORTED, _IMPORTED + _literal(insert)),
        )
        return _run_subproc(tmp_path, body, config_extra=config_extra, **kwargs)
    return _run(tmp_path, body, config_extra=config_extra, setup=insert, **kwargs)


def _post(key, headers=None, extra=""):
    h = {**OPEN, **(headers or {})}
    return f"""
r = client.post("/v1/chat/completions", json={{**BODY{extra}}}, headers=H("{key}", **{h!r}))
emit({{"status": r.status_code, "spans": spans(), "hits": [h for _, h, _ in A.hits + B.hits]}})
"""


def _one(spans, **match):
    found = [s for s in spans if all(s.get(k) == v for k, v in match.items())]
    assert len(found) == 1, (match, [s["name"] for s in spans])
    return found[0]


def _server(spans):
    return _one(spans, kind="SERVER")


def _attempts(spans):
    return sorted((s for s in spans if s["kind"] == "CLIENT"), key=lambda s: s["start"])


def _routers(spans):
    return [s for s in spans if s["name"].startswith("routellm.route")]


# --- config ------------------------------------------------------------------


def test_section_defaults_to_off():
    config = build_telemetry_config({})
    assert config.enabled is False
    assert config.service_name == "routellm"
    assert config.sample_ratio == 1.0 and config.capture_content is False
    assert config.endpoint is None and config.headers_env is None


@pytest.mark.parametrize(
    "section",
    [{"enable": True}, {"protocol": "grpc"}, {"sample_ratio": 1.5}, {"headers": "k=v"}],
)
def test_section_refuses_unknown_keys_and_bad_values(section):
    with pytest.raises(ConfigError, match="telemetry"):
        build_telemetry_config({"telemetry": section})


def test_absent_section_never_imports_opentelemetry(monkeypatch, tmp_path):
    monkeypatch.setattr(
        test_audit_server,
        "_PREAMBLE",
        _literal(_IMPORT_WATCH) + test_audit_server._PREAMBLE,
    )
    out = _run_subproc(
        tmp_path,
        f"""
h = H("{KEY_A}", **{OPEN!r})
r = client.post("/v1/chat/completions", json=BODY, headers=h)
s = client.post("/v1/chat/completions", json={{**BODY, "stream": True}}, headers=h)
import routellm.telemetry as telemetry
emit({{
    "status": [r.status_code, s.status_code],
    "from_routellm": OTEL_FROM_ROUTELLM,
    "sdk": sorted(m for m in sys.modules if m.startswith(("opentelemetry.sdk", "opentelemetry.exporter"))),
    "tracer": telemetry._tracer is None,
}})
""",
    )
    assert out["status"] == [200, 200]
    assert out["from_routellm"] == []
    assert out["sdk"] == [] and out["tracer"] is True


def test_enabled_without_the_packages_stops_startup_with_the_install_hint(monkeypatch, tmp_path):
    result = _traced(monkeypatch, tmp_path, "emit({})", insert=_NO_SDK, expect_ok=False)
    assert result.returncode != 0
    assert "pip install 'routellm[telemetry]'" in result.stderr


# --- span tree ----------------------------------------------------------------


def test_plain_request_has_a_server_span_a_router_span_and_one_attempt(monkeypatch, tmp_path):
    out = _traced(monkeypatch, tmp_path, _post(KEY_A), ep_extra=PRICED)
    assert out["status"] == 200
    spans = out["spans"]
    server = _server(spans)
    (router,) = _routers(spans)
    (attempt,) = _attempts(spans)
    assert {s["trace"] for s in spans} == {server["trace"]}
    assert server["parent"] is None
    assert router["parent"] == server["id"] and attempt["parent"] == server["id"]

    assert server["name"] == "POST /v1/chat/completions"
    sa = server["attrs"]
    assert sa["http.request.method"] == "POST" and sa["http.route"] == "/v1/chat/completions"
    assert sa["http.response.status_code"] == 200 and server["status"] == "UNSET"
    assert sa["gen_ai.operation.name"] == "chat" and sa["gen_ai.request.model"] == "default"
    assert sa["routellm.outcome"] == "served" and sa["routellm.endpoint"] == "a"
    assert sa["routellm.principal"] == "team-a"
    assert sa["routellm.data_class"] == "open" and sa["routellm.effective_class"] == "open"
    assert sa["routellm.cache.hit"] is False
    assert (sa["gen_ai.usage.input_tokens"], sa["gen_ai.usage.output_tokens"]) == (3, 3)
    assert sa["routellm.cost_usd"] == pytest.approx(COST_A)
    assert sa["routellm.request_id"]

    ra = router["attrs"]
    assert ra["routellm.tier"] == "default" and ra["routellm.router.name"] == "random"
    assert ra["routellm.router.threshold"] == 0.0 and "routellm.router.win_rate" in ra
    assert ra["routellm.router.picked"] == "a" and ra["routellm.router.side"] == "strong"

    aa = attempt["attrs"]
    assert attempt["name"] == "chat openai/model-a"
    assert aa["routellm.endpoint"] == "a" and aa["gen_ai.request.model"] == "openai/model-a"
    assert aa["routellm.attempt.number"] == 1 and aa["routellm.attempt.reason"] == "initial"
    assert aa["routellm.attempt.outcome"] == "served" and attempt["status"] == "UNSET"
    assert (aa["gen_ai.usage.input_tokens"], aa["gen_ai.usage.output_tokens"]) == (3, 3)


def test_a_rule_pair_router_span_names_the_side(monkeypatch, tmp_path):
    body = """
from routellm.traffic import TrafficManager, TrafficRule
server.CONTROLLER.traffic_manager = TrafficManager(
    rules=[TrafficRule(pattern="please", strong_model="b", weak_model="a")]
)
""" + _post(KEY_A)
    out = _traced(monkeypatch, tmp_path, body)
    assert out["status"] == 200
    (router,) = _routers(out["spans"])
    ra = router["attrs"]
    assert "routellm.tier" not in ra
    assert ra["routellm.router.picked"] == "b" and ra["routellm.router.side"] == "strong"


def test_fallback_shows_the_failed_attempt_and_the_one_that_served(monkeypatch, tmp_path):
    out = _traced(monkeypatch, tmp_path, 'A.mode = "500"\n' + _post(KEY_A))
    assert out["status"] == 200
    spans = out["spans"]
    server = _server(spans)
    failed, served = _attempts(spans)
    assert failed["parent"] == served["parent"] == server["id"]

    fa = failed["attrs"]
    assert fa["routellm.endpoint"] == "a" and fa["routellm.attempt.outcome"] == "failed"
    assert fa["routellm.attempt.reason"] == "initial"
    assert failed["status"] == "ERROR" and fa["http.response.status_code"] == 500
    assert fa["error.type"]

    sa = served["attrs"]
    assert sa["routellm.endpoint"] == "b" and sa["routellm.attempt.outcome"] == "served"
    assert sa["routellm.attempt.reason"] == "fallback"
    assert sa["routellm.attempt.after_error"] == fa["error.type"]
    assert served["status"] == "UNSET"

    assert server["attrs"]["routellm.endpoint"] == "b"
    assert server["attrs"]["routellm.fallback_from"] == "b"
    assert server["status"] == "UNSET"


# Refuses the metrics client, as an install without that extra does;
# goes before the app is imported.
_NO_METRICS = """
import importlib.abc, sys
class _NoMetrics(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] == "prometheus_client":
            raise ModuleNotFoundError(f"No module named {name!r}")
        return None
sys.meta_path.insert(0, _NoMetrics())
"""


def test_a_retry_in_place_is_traced_without_the_metrics_extra(monkeypatch, tmp_path):
    monkeypatch.setattr(
        test_audit_server, "_PREAMBLE", _literal(_NO_METRICS) + test_audit_server._PREAMBLE
    )
    body = f"""
server.CONTROLLER.resilience.config.max_retries = 2
server.CONTROLLER.resilience.config.initial_backoff_ms = 0
A.mode = lambda body: "500" if len(A.hits) <= 2 else "ok"
r = client.post("/v1/chat/completions", json=BODY, headers=H("{KEY_A}", **{OPEN!r}))
emit({{"status": r.status_code, "spans": spans(), "metrics": "prometheus_client" in sys.modules}})
"""
    out = _traced(monkeypatch, tmp_path, body, subproc=True)
    assert out["status"] == 200 and out["metrics"] is False
    attempts = [s["attrs"] for s in _attempts(out["spans"])]
    assert [(a["routellm.endpoint"], a["routellm.attempt.number"]) for a in attempts] == [
        ("a", 1),
        ("a", 2),
        ("a", 3),
    ]
    reasons = [a["routellm.attempt.reason"] for a in attempts]
    assert reasons == ["initial", "retry", "retry"]
    assert [a["routellm.attempt.outcome"] for a in attempts] == ["failed", "failed", "served"]
    assert attempts[1]["routellm.attempt.after_error"] == attempts[0]["error.type"]


def test_upstream_failure_marks_the_server_span_as_an_error(monkeypatch, tmp_path):
    out = _traced(monkeypatch, tmp_path, 'A.mode = B.mode = "500"\n' + _post(KEY_A))
    assert out["status"] == 502
    server = _server(out["spans"])
    assert server["status"] == "ERROR"
    assert server["attrs"]["http.response.status_code"] == 502
    assert server["attrs"]["routellm.outcome"] == "failed"
    assert [s["attrs"]["routellm.attempt.outcome"] for s in _attempts(out["spans"])] == [
        "failed",
        "failed",
    ]


def test_class_refusal_ends_the_server_span_with_no_routing_or_upstream_span(monkeypatch, tmp_path):
    out = _traced(monkeypatch, tmp_path, _post(KEY_B, {"X-Data-Class": "internal"}))
    assert out["status"] == 403
    spans = out["spans"]
    server = _server(spans)
    assert len(spans) == 1
    sa = server["attrs"]
    assert sa["http.response.status_code"] == 403 and sa["routellm.outcome"] == "refused"
    # HTTP semantic conventions: a 4xx is the caller's, not a server error.
    assert server["status"] == "UNSET"
    assert sa["routellm.principal"] == "team-b"


def test_streamed_attempt_ends_with_the_stream_and_its_token_counts(monkeypatch, tmp_path):
    body = f"""
body = {{**BODY, "stream": True, "stream_options": {{"include_usage": True}}}}
with client.stream("POST", "/v1/chat/completions", json=body, headers=H("{KEY_A}", **{OPEN!r})) as r:
    lines = list(r.iter_lines())
emit({{"status": r.status_code, "spans": spans(), "done": any("[DONE]" in ln for ln in lines)}})
"""
    out = _traced(monkeypatch, tmp_path, body, ep_extra=PRICED)
    assert out["status"] == 200 and out["done"]
    spans = out["spans"]
    server = _server(spans)
    (attempt,) = _attempts(spans)
    aa = attempt["attrs"]
    # Usage arrives in the last chunk: a span ended at the first chunk
    # could not carry it.
    assert (aa["gen_ai.usage.input_tokens"], aa["gen_ai.usage.output_tokens"]) == (3, 3)
    assert aa["routellm.attempt.outcome"] == "served"
    assert attempt["end"] <= server["end"]
    sa = server["attrs"]
    assert sa["routellm.stream"] is True and sa["http.response.status_code"] == 200
    assert (sa["gen_ai.usage.input_tokens"], sa["gen_ai.usage.output_tokens"]) == (3, 3)
    assert sa["routellm.cost_usd"] == pytest.approx(COST_A)


def test_cache_hit_is_on_the_server_span_and_calls_no_upstream(monkeypatch, tmp_path):
    body = f"""
h = H("{KEY_A}", **{OPEN!r})
client.post("/v1/chat/completions", json=BODY, headers=h)
r = client.post("/v1/chat/completions", json=BODY, headers=h)
emit({{"status": r.status_code, "spans": spans()}})
"""
    out = _traced(monkeypatch, tmp_path, body, ep_extra=PRICED)
    first, second = sorted(
        (s for s in out["spans"] if s["kind"] == "SERVER"), key=lambda s: s["start"]
    )
    assert first["attrs"]["routellm.cache.hit"] is False
    assert second["attrs"]["routellm.cache.hit"] is True
    assert second["attrs"]["routellm.cost_usd"] == 0.0
    in_second = [s for s in out["spans"] if s["trace"] == second["trace"]]
    assert not [s for s in in_second if s["kind"] == "CLIENT"]


def test_incoming_traceparent_is_the_parent_and_goes_on_upstream(monkeypatch, tmp_path):
    trace_id, parent_id = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    header = {"traceparent": f"00-{trace_id}-{parent_id}-01"}
    out = _traced(monkeypatch, tmp_path, _post(KEY_A, header))
    spans = out["spans"]
    server = _server(spans)
    assert server["trace"] == trace_id and server["parent"] == parent_id
    (attempt,) = _attempts(spans)
    (sent,) = [h for h in out["hits"] if "traceparent" in {k.lower() for k in h}]
    value = next(v for k, v in sent.items() if k.lower() == "traceparent")
    assert value.split("-")[1:3] == [trace_id, attempt["id"]]


# --- content -------------------------------------------------------------------


def _content_keys(spans):
    return sorted(
        {k for s in spans for k in s["attrs"] if k.startswith(("gen_ai.input", "gen_ai.output"))}
    )


def test_no_content_session_or_key_by_default(monkeypatch, tmp_path):
    out = _traced(monkeypatch, tmp_path, _post(KEY_A))
    assert _content_keys(out["spans"]) == []
    dump = json.dumps(out["spans"])
    # The prompt and the session (`user`) both carry the canary.
    assert CANARY not in dump and KEY_A not in dump


SEALED = {
    "classes": {
        "open": {"treatment": "raw", "reach": ["local"], "tiers": ["default"]},
        "sealed": {"treatment": "block", "reach": ["local"], "tiers": ["default"]},
    },
    "principals": {"team-a": {"classes": ["open", "sealed"]}},
}


def test_capture_content_keeps_text_for_a_raw_class(monkeypatch, tmp_path):
    out = _traced(
        monkeypatch,
        tmp_path,
        _post(KEY_A),
        telemetry={"capture_content": True},
        policy_extra=SEALED,
    )
    (attempt,) = _attempts(out["spans"])
    assert CANARY in attempt["attrs"]["gen_ai.input.messages"]
    assert "hello from" in attempt["attrs"]["gen_ai.output.messages"]
    assert f"{CANARY}-user" not in json.dumps(out["spans"])


def test_capture_content_never_keeps_text_for_a_class_that_is_not_raw(monkeypatch, tmp_path):
    out = _traced(
        monkeypatch,
        tmp_path,
        _post(KEY_A, {"X-Data-Class": "sealed"}),
        telemetry={"capture_content": True},
        policy_extra=SEALED,
    )
    assert out["status"] == 200
    assert _content_keys(out["spans"]) == []
    assert CANARY not in json.dumps(out["spans"])


# --- hooks in process ---------------------------------------------------------


@pytest.fixture
def memory(monkeypatch):
    optional.importorskip("opentelemetry.sdk", "telemetry")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from routellm import telemetry

    exporter = InMemorySpanExporter()
    monkeypatch.setattr(telemetry, "_exporter", lambda config: exporter)
    telemetry.configure(telemetry.TelemetryConfig(enabled=True))

    def finished():
        telemetry._provider.force_flush()
        return exporter.get_finished_spans()

    yield finished
    telemetry.shutdown()


class _Decision:
    def as_dict(self):
        return {"data_class": "internal", "source": "llm", "detail": CANARY}


def test_decision_step_has_its_own_span_without_its_detail(memory):
    import asyncio

    from routellm import telemetry

    async def classify():
        return _Decision()

    asyncio.run(telemetry.decide(classify()))
    (span,) = memory()
    assert span.name == "routellm.decide"
    assert span.attributes["routellm.decision.data_class"] == "internal"
    assert span.attributes["routellm.decision.source"] == "llm"
    assert CANARY not in json.dumps(dict(span.attributes))


def test_hooks_do_nothing_once_shut_down(memory):
    import asyncio

    from routellm import telemetry
    from routellm.types import ModelPair

    telemetry.shutdown()

    async def classify():
        return _Decision()

    run = lambda router, threshold, prompt, pair: (pair.weak, 0.1)  # noqa: E731
    assert asyncio.run(telemetry.decide(classify())).as_dict()["source"] == "llm"
    assert telemetry.call_router("t", run, "r", 0.5, "p", ModelPair(strong="a", weak="b")) == (
        "b",
        0.1,
    )
    assert telemetry.inject() == {}
    assert telemetry.attempt(host=None, model="m", streaming=False, messages=[], reqs=None) is None


def test_metrics_and_tracing_together_count_and_trace_a_streamed_request(monkeypatch, tmp_path):
    """Both wrap the stream's end; neither may swallow the other's signal."""
    optional.importorskip("prometheus_client", "metrics")
    from routellm.tests.test_metrics import _SCRAPE, value

    body = (
        _SCRAPE
        + f"""
body = {{**BODY, "stream": True, "stream_options": {{"include_usage": True}}}}
with client.stream("POST", "/v1/chat/completions", json=body, headers=H("{KEY_A}", **{OPEN!r})) as r:
    lines = list(r.iter_lines())
emit({{
    "status": r.status_code,
    "done": any("[DONE]" in ln for ln in lines),
    "spans": spans(),
    "scrape": scrape(),
}})
"""
    )
    out = _traced(monkeypatch, tmp_path, body, config_extra={"metrics": {"enabled": True}})
    assert out["status"] == 200 and out["done"]
    server = _server(out["spans"])
    (attempt,) = _attempts(out["spans"])
    assert server["attrs"]["routellm.outcome"] == "served"
    assert attempt["attrs"]["gen_ai.usage.input_tokens"] == 3
    assert attempt["end"] <= server["end"]
    text = out["scrape"]["text"]
    served = {"tier": "default", "endpoint": "a", "outcome": "served", "status_class": "2xx"}
    assert value(text, "routellm_requests_total", **served) == 1
    assert value(text, "routellm_input_tokens_total", endpoint="a") == 3


def _failed_attempt(memory, call, **resilience):
    import asyncio

    from routellm import telemetry
    from routellm.attempts import Attempts
    from routellm.resilience import Resilience, ResilienceConfig

    span = telemetry.attempt(host=None, model="openai/m", streaming=False, messages=[], reqs=None)
    traced = Attempts().observe(call, endpoint="a", span=span)
    config = ResilienceConfig(max_retries=0, cb_enabled=False, **resilience)

    async def go():
        await Resilience(config).wrap_acompletion("a", traced)

    with pytest.raises((Exception, asyncio.CancelledError)):
        asyncio.run(go())
    (span,) = memory()
    return span.attributes


def test_a_failed_attempt_carries_its_failure_class(memory):
    class Denied(Exception):
        status_code = 401

    async def call():
        raise Denied("no")

    attrs = _failed_attempt(memory, call)
    assert attrs["routellm.attempt.failure_class"] == "credential"


def test_an_attempt_past_its_deadline_is_a_timeout_not_a_cancellation(memory):
    import asyncio

    async def call():
        await asyncio.sleep(5)

    attrs = _failed_attempt(memory, call, timeout_ms=20)
    assert attrs["routellm.attempt.failure_class"] == "timeout"


def test_an_attempt_the_caller_abandons_is_cancelled(memory):
    import asyncio

    async def call():
        asyncio.current_task().cancel()
        await asyncio.sleep(5)

    attrs = _failed_attempt(memory, call)
    assert attrs["routellm.attempt.failure_class"] == "cancelled"
