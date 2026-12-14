"""The Prometheus scrape endpoint: off by default, bounded labels, no content.

Server cases run in process through the audit suite's harness against
local fake upstreams, scrape `/metrics` and hand the text back for
parsing here; fresh-interpreter import-isolation tests run in a
subprocess. Nothing leaves the machine.
"""

import sys

import pytest

from routellm.config import ConfigError
from routellm.tests import optional
from routellm.tests.test_audit_server import CANARY, KEY_A, KEY_B, _run, _run_subproc

SESSION = "SESSION-7c41e0"
ENABLED = {"metrics": {"enabled": True}}

#: Every label name a scrape may carry; `le` is the histogram bucket.
ALLOWED_LABELS = {
    "tier",
    "endpoint",
    "outcome",
    "status_class",
    "router",
    "side",
    "state",
    "reason",
    "le",
    # Config reloads, by result.
    "result",
}

#: The one label allowed only on one series: the digest of the config in
#: force (a one-way hash; routellm.config_digest), on routellm_config_info.
INFO_SERIES, INFO_LABEL = "routellm_config_info", "digest"

_SCRAPE = f"""
def scrape(key="{KEY_A}"):
    r = client.get("/metrics", headers=H(key) if key else {{}})
    return {{"status": r.status_code, "type": r.headers.get("content-type"), "text": r.text}}
"""


def _families(text: str):
    parser = optional.importorskip("prometheus_client.parser", "metrics")
    return list(parser.text_string_to_metric_families(text))


def _samples(text: str):
    return [s for family in _families(text) for s in family.samples]


def value(text: str, name: str, **labels) -> float:
    """Sum of the samples called `name` whose labels include `labels`."""
    return sum(
        s.value
        for s in _samples(text)
        if s.name == name and all(s.labels.get(k) == v for k, v in labels.items())
    )


def label_names(text: str) -> set[str]:
    """Label names on the scrape; `digest` counts only where it is not on the info series."""
    return {
        k
        for s in _samples(text)
        for k in s.labels
        if not (k == INFO_LABEL and s.name == INFO_SERIES)
    }


def label_values(text: str) -> set[str]:
    return {v for s in _samples(text) for v in s.labels.values()}


SERVED_A = {"tier": "default", "endpoint": "a", "outcome": "served", "status_class": "2xx"}

# Refuses the tracing SDK and exporter, as an install without the
# telemetry extra does; goes before the app is imported.
_NO_OTEL = """
import importlib.abc, sys
class _NoOtel(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.startswith(("opentelemetry.sdk", "opentelemetry.exporter")):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return None
sys.meta_path.insert(0, _NoOtel())
"""


def _retrying(times: int) -> str:
    """Case-body lines: `times` retries in place, no backoff."""
    return f"""
server.CONTROLLER.resilience.config.max_retries = {times}
server.CONTROLLER.resilience.config.initial_backoff_ms = 0
"""


# --- config and install -------------------------------------------------------


def test_metrics_section_is_off_by_default_and_refuses_unknown_keys():
    from routellm.server_config import SERVER_SECTIONS, build_metrics_config

    assert "metrics" in SERVER_SECTIONS
    config = build_metrics_config({})
    assert (config.enabled, config.data_class_label) == (False, False)
    assert build_metrics_config({"metrics": {"enabled": True}}).enabled is True
    with pytest.raises(ConfigError, match="metrics"):
        build_metrics_config({"metrics": {"enabled": True, "principal_label": True}})
    with pytest.raises(ConfigError, match="metrics"):
        build_metrics_config({"metrics": "on"})


def test_enabled_without_the_package_names_the_extra(monkeypatch):
    from routellm.metrics import MetricsConfig, build_metrics

    monkeypatch.setitem(sys.modules, "prometheus_client", None)
    assert build_metrics(MetricsConfig(), None) is None
    with pytest.raises(ConfigError, match=r"pip install 'routellm\[metrics\]'"):
        build_metrics(MetricsConfig(enabled=True), None)


def test_server_without_the_package_fails_at_startup(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import routellm.openai_server as server

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROUTELLM_SYSTEM_CONFIG", str(tmp_path / "none.yaml"))
    config = tmp_path / "gateway.yaml"
    config.write_text(
        "metrics:\n  enabled: true\n"
        "endpoints:\n  a: {model: m-a}\n  b: {model: m-b}\n"
        "tiers:\n  default: {router: random, strong: a, weak: b}\n"
    )
    monkeypatch.setitem(sys.modules, "prometheus_client", None)
    app = server.create_app(config=str(config), routers=["random"], no_user_config=True)
    with pytest.raises(ConfigError, match=r"routellm\[metrics\]"), TestClient(app):
        pass


def _metrics(**config):
    optional.importorskip("prometheus_client", "metrics")
    from types import SimpleNamespace

    from routellm.cost import Ledger
    from routellm.endpoints import EndpointRegistry
    from routellm.metrics import Metrics, MetricsConfig
    from routellm.resilience import Resilience

    registry = EndpointRegistry.from_config(
        {
            "endpoints": {"a": {"model": "m-a"}, "b": {"model": "m-b"}},
            "tiers": {"default": {"router": "random", "strong": "a", "weak": "b"}},
        }
    )
    controller = SimpleNamespace(
        endpoints=registry,
        default_model_pair=None,
        policy=None,
        decision=None,
        resilience=Resilience(),
        session_affinity=None,
    )
    return Metrics(MetricsConfig(enabled=True, **config), controller, ledger=Ledger())


def _scrape(metrics) -> str:
    from prometheus_client import generate_latest

    return generate_latest(metrics.registry).decode()


def test_names_outside_the_config_are_labelled_other():
    from routellm.metrics import Observation

    metrics = _metrics(data_class_label=True)
    path = [
        {"tier": f"{CANARY}-tier", "router": f"{CANARY}-router", "win_rate": 0.4, "picked": "x"},
        {"tier": "default", "router": "random", "win_rate": 0.9, "picked": "b", "walk": [{}]},
    ]
    obs = Observation(
        settled=True,
        outcome=f"{CANARY}-outcome",
        status=200,
        path=path,
        endpoint=f"{CANARY}-endpoint",
        data_class=f"{CANARY}-class",
    )
    metrics.record(obs, 0.5)
    text = _scrape(metrics)

    assert not any(CANARY in v for v in label_values(text))
    other = {"tier": "other", "endpoint": "other", "outcome": "other", "data_class": "other"}
    assert value(text, "routellm_requests_total", **other, status_class="2xx") == 1
    assert value(text, "routellm_router_win_rate_count", tier="other", router="other") == 1
    assert value(text, "routellm_router_win_rate_count", tier="default", router="random") == 1
    # An unknown level has no known pair, so no side; the known one picked weak.
    assert value(text, "routellm_router_picks_total", tier="default", side="weak") == 1
    assert value(text, "routellm_router_picks_total", tier="other") == 0
    assert value(text, "routellm_fallbacks_total", tier="other", endpoint="other") == 1


def test_a_bypassed_pair_is_counted_by_the_side_it_recorded():
    from routellm.metrics import Observation

    metrics = _metrics()
    pair = {"strong": "a", "weak": "b"}
    for source, side in (("traffic_rule", "strong"), ("middleware", "weak"), ("middleware", "x")):
        level = {"tier": None, "picked": "b", "pair_from": source, "pair": pair, "side": side}
        metrics.record(Observation(settled=True, outcome="served", status=200, path=[level]), 1)
    # A bypassed level that did not record its side is still not guessed at.
    unrecorded = {"tier": None, "picked": "b", "pair_from": "middleware"}
    metrics.record(Observation(settled=True, outcome="served", status=200, path=[unrecorded]), 1)
    text = _scrape(metrics)
    assert value(text, "routellm_router_picks_total", tier="none", side="strong") == 1
    assert value(text, "routellm_router_picks_total", tier="none", side="weak") == 1
    assert value(text, "routellm_router_picks_total") == 2


def test_retry_labels_are_bounded():
    from routellm.metrics import Observation

    metrics = _metrics()
    retries = [(f"{CANARY}-endpoint", f"{CANARY}-class"), ("a", "timeout"), ("a", None)]
    metrics.record(Observation(settled=True, outcome="served", status=200, retries=retries), 1)
    text = _scrape(metrics)
    assert not any(CANARY in v for v in label_values(text))
    assert value(text, "routellm_upstream_retries_total", endpoint="other", reason="other") == 1
    assert value(text, "routellm_upstream_retries_total", endpoint="a", reason="timeout") == 1
    assert value(text, "routellm_upstream_retries_total", endpoint="a", reason="other") == 1


def test_a_refusal_without_a_decision_is_labelled_none():
    from routellm.metrics import Observation

    metrics = _metrics()
    metrics.record(Observation(settled=True, outcome="refused", status=401), 0.01)
    text = _scrape(metrics)
    refused = {"tier": "none", "endpoint": "none", "outcome": "refused", "status_class": "4xx"}
    assert value(text, "routellm_requests_total", **refused) == 1
    assert "data_class" not in label_names(text)


# --- through the server -------------------------------------------------------


@pytest.mark.slow
def test_disabled_by_default_no_route_and_no_client_import(tmp_path):
    out = _run_subproc(
        tmp_path,
        _SCRAPE
        + f"""
r = client.post("/v1/chat/completions", json=BODY, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
emit({{"served": r.status_code, "with_key": scrape(), "without_key": scrape(None),
      "imported": "prometheus_client" in sys.modules}})
""",
    )
    assert out["served"] == 200
    # Not there at all: no 401 that would reveal a route behind auth.
    assert out["with_key"]["status"] == 404 and out["without_key"]["status"] == 404
    assert out["imported"] is False


@pytest.mark.slow
def test_routed_request_cache_hit_and_sticky_series(tmp_path):
    optional.importorskip("prometheus_client", "metrics")
    out = _run(
        tmp_path,
        _SCRAPE
        + f"""
h = H("{KEY_A}", **{{"X-Data-Class": "open", "X-RouteLLM-Session": "{SESSION}"}})
r1 = client.post("/v1/chat/completions", json=BODY, headers=h)
r2 = client.post("/v1/chat/completions", json=BODY, headers=h)
odd = client.post("/v1/chat/completions", json={{**BODY, "model": "{CANARY}-model"}}, headers=h)
emit({{"s": [r1.status_code, r2.status_code, odd.status_code], "scrape": scrape()}})
""",
        config_extra={**ENABLED, "session_affinity": {"enabled": True}},
    )
    assert out["s"] == [200, 200, 400]
    scrape = out["scrape"]
    assert scrape["status"] == 200 and scrape["type"].startswith("text/plain")
    text = scrape["text"]

    assert value(text, "routellm_requests_total", **SERVED_A) == 2
    assert value(text, "routellm_request_duration_seconds_count", **SERVED_A) == 2
    refused = {"tier": "none", "endpoint": "none", "outcome": "refused", "status_class": "4xx"}
    assert value(text, "routellm_requests_total", **refused) == 1
    # Threshold 0 takes the strong side; the second turn is steered there.
    assert value(text, "routellm_router_picks_total", tier="default", side="strong") == 2
    assert value(text, "routellm_router_picks_total", side="weak") == 0
    # Only the first turn ran the router; the steered one reports no score.
    assert value(text, "routellm_router_win_rate_count", tier="default", router="random") == 1
    assert value(text, "routellm_cache_hits_total", tier="default") == 1
    assert value(text, "routellm_sticky_routing_total", outcome="miss") == 1
    assert value(text, "routellm_sticky_routing_total", outcome="hit") == 1
    assert value(text, "routellm_session_affinity_bindings") == 1
    assert value(text, "routellm_fallbacks_total") == 0
    assert value(text, "routellm_capability_forced_total") == 0
    # From the ledger: 3 + 3 tokens per request, the cache hit included;
    # the unpriced upstream call is counted, the free cache hit is not.
    assert value(text, "routellm_input_tokens_total", endpoint="a") == 6
    assert value(text, "routellm_output_tokens_total", endpoint="a") == 6
    assert value(text, "routellm_unpriced_requests_total", endpoint="a") == 1
    assert value(text, "routellm_cost_usd_total", endpoint="a") == 0
    assert value(text, "routellm_circuit_breaker_state", endpoint="a", state="closed") == 1
    assert value(text, "routellm_circuit_breaker_state", endpoint="a", state="open") == 0

    assert label_names(text) <= ALLOWED_LABELS
    for leaked in ("team-a", "prof-a", SESSION, CANARY):
        assert not any(leaked in v for v in label_values(text)), leaked


@pytest.mark.slow
def test_fallback_and_cooling_series(tmp_path):
    optional.importorskip("prometheus_client", "metrics")
    out = _run(
        tmp_path,
        _SCRAPE
        + f"""
import time
A.mode = "500"
r = client.post("/v1/chat/completions", json=BODY, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
after_fallback = scrape()
server.CONTROLLER.resilience.cooldowns["a"] = time.time() + 600
emit({{"s": r.status_code, "fallback": after_fallback, "cooling": scrape()}})
""",
        config_extra=ENABLED,
    )
    assert out["s"] == 200
    text = out["fallback"]["text"]
    served_b = {**SERVED_A, "endpoint": "b"}
    assert value(text, "routellm_requests_total", **served_b) == 1
    assert value(text, "routellm_requests_total", endpoint="a") == 0
    assert value(text, "routellm_fallbacks_total", tier="default", endpoint="b") == 1
    # The pick is still what the router chose, whatever served.
    assert value(text, "routellm_router_picks_total", tier="default", side="strong") == 1
    assert value(text, "routellm_cooling_endpoints") == 0

    cooling = out["cooling"]["text"]
    assert value(cooling, "routellm_endpoint_cooling", endpoint="a") == 1
    assert value(cooling, "routellm_endpoint_cooling", endpoint="b") == 0
    assert value(cooling, "routellm_cooling_endpoints") == 1


@pytest.mark.slow
def test_retries_in_place_are_counted_without_tracing_or_its_extra(monkeypatch, tmp_path):
    optional.importorskip("prometheus_client", "metrics")
    from routellm.tests import test_audit_server

    preamble = _NO_OTEL.replace("{", "{{").replace("}", "}}") + test_audit_server._PREAMBLE
    monkeypatch.setattr(test_audit_server, "_PREAMBLE", preamble)
    out = _run_subproc(
        tmp_path,
        _SCRAPE
        + _retrying(3)
        + f"""
A.mode = lambda body: "500" if len(A.hits) <= 2 else "ok"
r = client.post("/v1/chat/completions", json=BODY, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
emit({{"s": r.status_code, "hits": [len(A.hits), len(B.hits)], "scrape": scrape(),
      "otel": sorted(m for m in sys.modules if m.startswith("opentelemetry.sdk"))}})
""",
        config_extra=ENABLED,
    )
    assert out["s"] == 200 and out["hits"] == [3, 0]
    assert out["otel"] == []
    text = out["scrape"]["text"]
    assert value(text, "routellm_upstream_retries_total", endpoint="a", reason="transient") == 2
    assert value(text, "routellm_upstream_retries_total") == 2
    assert value(text, "routellm_fallbacks_total") == 0
    assert value(text, "routellm_requests_total", **SERVED_A) == 1
    assert label_names(text) <= ALLOWED_LABELS


@pytest.mark.slow
def test_a_fallback_is_not_counted_as_a_retry(tmp_path):
    optional.importorskip("prometheus_client", "metrics")
    out = _run(
        tmp_path,
        _SCRAPE
        + _retrying(1)
        + f"""
A.mode = "500"
r = client.post("/v1/chat/completions", json=BODY, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
emit({{"s": r.status_code, "hits": [len(A.hits), len(B.hits)], "scrape": scrape()}})
""",
        config_extra=ENABLED,
    )
    # One retry on `a`, then the move to `b`: a fallback, and only that.
    assert out["s"] == 200 and out["hits"] == [2, 1]
    text = out["scrape"]["text"]
    assert value(text, "routellm_upstream_retries_total", endpoint="a", reason="transient") == 1
    assert value(text, "routellm_upstream_retries_total", endpoint="b") == 0
    assert value(text, "routellm_upstream_retries_total") == 1
    assert value(text, "routellm_fallbacks_total", tier="default", endpoint="b") == 1


@pytest.mark.slow
def test_disabled_a_retried_request_is_not_observed_and_imports_no_client(tmp_path):
    out = _run_subproc(
        tmp_path,
        _retrying(1)
        + """
import routellm.metrics as metrics
seen = []
metrics.observe_attempt = seen.append
A.mode = lambda body: "500" if len(A.hits) <= 1 else "ok"
r = client.post("/v1/chat/completions", json=BODY)
emit({"s": r.status_code, "hits": len(A.hits), "seen": len(seen),
      "metrics": server.app.state.metrics is None, "scrape": client.get("/metrics").status_code,
      "imported": "prometheus_client" in sys.modules})
""",
        policy=False,
        auth=False,
        audit=False,
    )
    assert out["s"] == 200 and out["hits"] == 2
    assert out["seen"] == 0 and out["metrics"] is True and out["scrape"] == 404
    assert out["imported"] is False


_BYPASS = """
from routellm.traffic import TrafficManager, TrafficRule
from routellm.types import ModelPair
class _Middleware:
    def get_model_pair(self, prompt):
        return ModelPair(strong="a", weak="b") if "middle" in prompt else None
server.CONTROLLER.traffic_manager = TrafficManager(
    rules=[TrafficRule(pattern="ruled", strong_model="a", weak_model="b")]
)
server.CONTROLLER.middleware.append(_Middleware())
def ask(text):
    body = {**BODY, "messages": [{"role": "user", "content": text}]}
    r = client.post("/v1/chat/completions", json=body)
    return {"status": r.status_code, **r.json()["routellm"]}
"""


@pytest.mark.slow
def test_a_rule_or_middleware_pair_is_counted_by_side_and_has_a_baseline(tmp_path):
    optional.importorskip("prometheus_client", "metrics")
    out = _run(
        tmp_path,
        _SCRAPE
        + _BYPASS
        + """
answers = [ask("a ruled prompt"), ask("a middle prompt"), ask("a tiered prompt")]
emit({"answers": answers, "events": events(), "scrape": scrape(None)})
""",
        policy=False,
        auth=False,
        config_extra=ENABLED,
        ep_extra={"a": {"price": {"input": 4.0, "output": 4.0}}},
    )
    ruled, middle, tiered = out["answers"]
    pair = {"strong": "a", "weak": "b"}
    for answer, source in ((ruled, "traffic_rule"), (middle, "middleware")):
        assert answer["status"] == 200
        (level,) = answer["path"]
        assert level["pair_from"] == source and level["tier"] is None
        assert level["pair"] == pair and level["picked"] == "a" and level["side"] == "strong"
        assert answer["baseline_cost_usd"] == pytest.approx(24 / 1e6)
    # A tier level is unchanged: its tier names the pair.
    (level,) = tiered["path"]
    assert level["tier"] == "default" and not {"pair", "side", "pair_from"} & set(level)
    assert tiered["baseline_cost_usd"] == pytest.approx(24 / 1e6)

    text = out["scrape"]["text"]
    assert value(text, "routellm_router_picks_total", tier="none", side="strong") == 2
    assert value(text, "routellm_router_picks_total", tier="default", side="strong") == 1
    assert value(text, "routellm_router_picks_total", side="weak") == 0

    chats = [e for e in out["events"] if e["route"] == "chat"]
    routing = [e["routing"] for e in chats]
    assert [r.get("pair_from") for r in routing] == ["traffic_rule", "middleware", None]
    assert [r.get("pair") for r in routing] == [pair, pair, None]
    assert [r.get("side") for r in routing] == ["strong", "strong", None]
    assert [e["baseline_cost_usd"] for e in chats] == [pytest.approx(24 / 1e6)] * 3


@pytest.mark.slow
def test_refusals_are_counted_and_the_scrape_needs_a_key(tmp_path):
    optional.importorskip("prometheus_client", "metrics")
    out = _run(
        tmp_path,
        _SCRAPE
        + f"""
no_key = client.post("/v1/chat/completions", json=BODY)
not_allowed = client.post(
    "/v1/chat/completions", json=BODY, headers=H("{KEY_B}", **{{"X-Data-Class": "internal"}})
)
emit({{"s": [no_key.status_code, not_allowed.status_code], "anon": scrape(None),
      "bad": scrape("sk-test-nope"), "ok": scrape()}})
""",
        config_extra=ENABLED,
    )
    assert out["s"] == [401, 403]
    assert out["anon"]["status"] == 401 and out["bad"]["status"] == 401
    text = out["ok"]["text"]
    refused = {"tier": "none", "endpoint": "none", "outcome": "refused", "status_class": "4xx"}
    # The two refusals only: refused scrapes are not requests.
    assert value(text, "routellm_requests_total", **refused) == 2
    assert value(text, "routellm_requests_total", outcome="served") == 0
    assert "team-b" not in label_values(text)


@pytest.mark.slow
def test_streamed_request_with_the_data_class_label(tmp_path):
    optional.importorskip("prometheus_client", "metrics")
    out = _run(
        tmp_path,
        _SCRAPE
        + f"""
body = {{**BODY, "stream": True, "stream_options": {{"include_usage": True}}}}
h = H("{KEY_A}", **{{"X-Data-Class": "open"}})
with client.stream("POST", "/v1/chat/completions", json=body, headers=h) as r:
    lines = list(r.iter_lines())
emit({{"s": r.status_code, "done": any("[DONE]" in ln for ln in lines), "scrape": scrape()}})
""",
        config_extra={"metrics": {"enabled": True, "data_class_label": True}},
    )
    assert out["s"] == 200 and out["done"]
    text = out["scrape"]["text"]
    labelled = {**SERVED_A, "data_class": "open"}
    assert value(text, "routellm_requests_total", **labelled) == 1
    assert value(text, "routellm_request_duration_seconds_count", **labelled) == 1
    assert value(text, "routellm_input_tokens_total", endpoint="a") == 3
    assert label_names(text) <= ALLOWED_LABELS | {"data_class"}


@pytest.mark.slow
def test_stream_that_fails_after_its_first_chunk_is_counted_failed(tmp_path):
    optional.importorskip("prometheus_client", "metrics")
    out = _run(
        tmp_path,
        _SCRAPE
        + f"""
A.mode = "die_after"
body = {{**BODY, "stream": True}}
with client.stream("POST", "/v1/chat/completions", json=body, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}})) as r:
    list(r.iter_lines())
emit({{"scrape": scrape()}})
""",
        config_extra=ENABLED,
    )
    text = out["scrape"]["text"]
    failed = {**SERVED_A, "outcome": "failed"}
    assert value(text, "routellm_requests_total", **failed) == 1
    assert value(text, "routellm_requests_total", outcome="served") == 0


@pytest.mark.slow
def test_two_apps_in_one_process_keep_their_own_counters(tmp_path):
    optional.importorskip("prometheus_client", "metrics")
    # `a` is priced; every prompt differs, so none is a cache hit.
    out = _run(
        tmp_path,
        _SCRAPE
        + """
r = client.post("/v1/chat/completions", json=BODY)
second = server.create_app(server.ServerSettings.from_args(server.parse_args()))
with TestClient(second) as other:
    r2, r3 = (
        other.post("/v1/chat/completions",
                   json={**BODY, "messages": [{"role": "user", "content": prompt}]})
        for prompt in ("second prompt", "third prompt")
    )
    theirs = other.get("/metrics").text
mine = client.get("/metrics").text
emit({"s": [r.status_code, r2.status_code, r3.status_code], "mine": mine, "theirs": theirs,
      "shared": server.app.state.metrics.registry is second.state.metrics.registry})
""",
        policy=False,
        auth=False,
        audit=False,
        config_extra=ENABLED,
        ep_extra={"a": {"price": {"input": 4.0, "output": 4.0}}},
    )
    assert out["s"] == [200, 200, 200] and out["shared"] is False
    assert value(out["mine"], "routellm_requests_total", **SERVED_A) == 1
    assert value(out["theirs"], "routellm_requests_total", **SERVED_A) == 2
    # 3 + 3 tokens per upstream call at 4 USD per 1M: one call in the
    # first app, two in the second, and neither sees the other's.
    mine = out["mine"]
    assert value(mine, "routellm_input_tokens_total", endpoint="a") == 3
    assert value(mine, "routellm_output_tokens_total", endpoint="a") == 3
    assert value(mine, "routellm_cost_usd_total", endpoint="a") == pytest.approx(24 / 1e6)
    assert value(mine, "routellm_unpriced_requests_total") == 0
    theirs = out["theirs"]
    assert value(theirs, "routellm_input_tokens_total", endpoint="a") == 6
    assert value(theirs, "routellm_output_tokens_total", endpoint="a") == 6
    assert value(theirs, "routellm_cost_usd_total", endpoint="a") == pytest.approx(48 / 1e6)
    assert value(theirs, "routellm_unpriced_requests_total") == 0
