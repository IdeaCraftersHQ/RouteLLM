"""Per-endpoint concurrency as others see it: metrics, spans and the HTTP answer.

The slots gauges and the `saturated` failure class label, the attempt
span of a saturated candidate, and the 503 with `Retry-After` when every
candidate is saturated. Same world as `test_endpoint_concurrency`.
"""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from routellm.tests import optional
from routellm.tests.subproc import SUBPROCESS_TIMEOUT
from routellm.tests.test_endpoint_concurrency import (  # noqa: F401  (autouse fixtures)
    _ask,
    _hold,
    _keys,
    _one_slot,
    _warm,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# --- metrics, tracing and the HTTP answer ------------------------------------------------


def test_slots_gauge_and_failure_class_label():
    optional.importorskip("prometheus_client", "metrics")
    from prometheus_client import generate_latest

    from routellm.cost import Ledger
    from routellm.metrics import Metrics, MetricsConfig, Observation

    controller, _, _ = _one_slot()

    async def run():
        held = await _hold(controller, "a")
        metrics = Metrics(MetricsConfig(enabled=True), controller, ledger=Ledger())
        metrics.record(Observation(settled=True, failed=[("a", "saturated")]), 0.1)
        text = generate_latest(metrics.registry).decode()
        held.release()
        return text, generate_latest(metrics.registry).decode()

    busy, idle = asyncio.run(run())
    assert 'routellm_endpoint_slots_in_use{endpoint="a"} 1.0' in busy
    assert 'routellm_endpoint_slots_waiting{endpoint="a"} 0.0' in busy
    assert 'routellm_endpoint_slots_in_use{endpoint="b"}' not in busy  # no limit
    assert 'routellm_candidate_failures_total{endpoint="a",failure_class="saturated"} 1.0' in busy
    assert 'routellm_endpoint_slots_in_use{endpoint="a"} 0.0' in idle


def test_a_saturated_candidate_has_an_attempt_span(monkeypatch):
    optional.importorskip("opentelemetry.sdk", "telemetry")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from routellm import telemetry

    exporter = InMemorySpanExporter()
    monkeypatch.setattr(telemetry, "_exporter", lambda config: exporter)
    telemetry.configure(telemetry.TelemetryConfig(enabled=True))
    try:
        controller, _, _ = _one_slot()

        async def run():
            held = await _hold(controller, "a")
            await _ask(controller)
            held.release()

        asyncio.run(run())
        telemetry._provider.force_flush()
        attempts = [
            dict(s.attributes)
            for s in exporter.get_finished_spans()
            if "routellm.attempt.outcome" in s.attributes
        ]
    finally:
        telemetry.shutdown()
    outcomes = [(a["routellm.endpoint"], a["routellm.attempt.outcome"]) for a in attempts]
    assert outcomes == [("a", "saturated"), ("b", "served")]
    assert attempts[0]["routellm.attempt.failure_class"] == "saturated"


_SERVER = """
import json, sys
sys.argv = ["x", "--routers", "random"]
from fastapi.testclient import TestClient
import routellm.openai_server as server
server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
from routellm.concurrency import EndpointsSaturated


class Fake:
    model_counts = {}
    decision = None
    policy_routing = None

    async def acompletion(self, **kwargs):
        raise EndpointsSaturated(["a", "b"])


server.CONTROLLER = Fake()
client = TestClient(server.app, raise_server_exceptions=False)
out = {}
for stream in (False, True):
    r = client.post(
        "/v1/chat/completions",
        json={"model": "default", "messages": [{"role": "user", "content": "hi"}], "stream": stream},
    )
    out[str(stream)] = {"status": r.status_code, "headers": dict(r.headers), "text": r.text}
print(json.dumps(out))
"""


def test_every_candidate_saturated_is_a_503_with_retry_after(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", _SERVER],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    for answer in out.values():
        assert answer["status"] == 503
        assert answer["headers"]["retry-after"] == "1"
        body = json.loads(answer["text"])
        assert body["code"] == "endpoints_saturated" and body["type"] == "server_error"
        assert body["request_id"] in body["message"]
        assert "a, b" not in answer["text"]  # endpoint names stay in the log
