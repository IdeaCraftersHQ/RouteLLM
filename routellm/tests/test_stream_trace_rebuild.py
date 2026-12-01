"""A stream's answer is rebuilt at its end only when traces are recorded.

Rebuilding (`assemble_stream`, then pricing the rebuilt answer) serves the
trace alone. With trace recording off it never runs, and the stream's cost
still reaches the audit outcome event and the ledger, which read the
stream's usage rather than the rebuilt answer. With it on it runs once and
the trace is written.

Cases run in a subprocess through the audit suite's harness (one process
serves one app) against local fake upstreams that report 3 prompt and 3
completion tokens. Nothing leaves the machine.
"""

import pytest

from routellm.tests.test_audit_server import KEY_A, _run
from routellm.tests.test_request_cost_server import _LEDGER, COST, PRICED, WEAK_TIERS, _ledger

pytestmark = pytest.mark.slow

_STREAM = """
import pathlib, time
import routellm.controller as ctl
REBUILDS = []
_real = ctl.assemble_stream
def counting(chunks, messages=None):
    REBUILDS.append(len(chunks))
    return _real(chunks, messages)
ctl.assemble_stream = counting
h = H("{key}", **{{"X-Data-Class": "open"}})
with client.stream("POST", "/v1/chat/completions", json={{**BODY, "stream": True}}, headers=h) as r:
    lines = list(r.iter_lines())
for _ in range(200):  # the trace is written on a worker thread
    if not server.CONTROLLER._trace_writes:
        break
    time.sleep(0.05)
traces = sorted(pathlib.Path({trace_dir!r}).glob("*.json"))
emit({{"events": events(), "ledger": ledger(), "rebuilds": REBUILDS, "traces": len(traces)}})
"""


def _stream(tmp_path, traces):
    trace_dir = str(tmp_path / "traces")
    return _run(
        tmp_path,
        _LEDGER + _STREAM.format(key=KEY_A, trace_dir=trace_dir),
        ep_extra=PRICED,
        config_extra={**WEAK_TIERS, "traces": {"enabled": traces, "trace_dir": trace_dir}},
    )


def _priced(out):
    (outcome,) = [e for e in out["events"] if e.get("phase") == "outcome"]
    assert (outcome["tokens_in"], outcome["tokens_out"]) == (3, 3)
    assert outcome["cost_usd"] == pytest.approx(COST["b"])
    entry = _ledger(out)[("team-a", "b")]
    assert entry["cost_usd"] == pytest.approx(COST["b"]) and entry["unpriced"] == 0


def test_with_traces_off_a_stream_is_never_rebuilt_and_still_priced(tmp_path):
    out = _stream(tmp_path, traces=False)

    assert out["rebuilds"] == []
    assert out["traces"] == 0
    _priced(out)


def test_with_traces_on_a_stream_is_rebuilt_once_and_its_trace_written(tmp_path):
    out = _stream(tmp_path, traces=True)

    assert len(out["rebuilds"]) == 1
    assert out["traces"] == 1
    _priced(out)
