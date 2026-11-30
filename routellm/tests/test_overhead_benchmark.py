"""The overhead benchmark harness (`python -m benchmarks.overhead`) end to end.

A handful of requests through three scenarios and both modes, checking
only that the run completes and its JSON and Markdown are well formed.
Nothing here asserts on a time: a loaded runner makes every number
meaningless, and the harness is not a performance gate.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from routellm.tests.subproc import SUBPROCESS_TIMEOUT

REPO_ROOT = Path(__file__).resolve().parents[2]
#: `cache_hit` carries a scratch path (`db_path`) the results must not name.
SCENARIOS = ["random", "constant", "cache_hit"]
MODES = ["json", "stream"]
STATS = {"p50", "p95", "p99", "mean"}


def _finite_stats(stats):
    assert set(stats) == STATS
    assert all(isinstance(v, float) and math.isfinite(v) for v in stats.values())


@pytest.mark.slow
def test_harness_writes_well_formed_results(tmp_path):
    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.overhead",
            "--scenarios",
            *SCENARIOS,
            "--modes",
            *MODES,
            "--concurrency",
            "2",
            "--requests",
            "4",
            "--warmup",
            "1",
            "--rounds",
            "2",
            "--delay-ms",
            "1",
            "--out",
            str(out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr

    text = (out / "overhead.json").read_text()
    assert "routellm-overhead-" not in text, "a scratch path leaked into the results"
    results = json.loads(text)
    meta = results["meta"]
    for key in ("date", "command", "python", "platform", "cpu_count", "parameters"):
        assert meta[key], key
    assert meta["parameters"]["requests"] == 4
    assert list(results["scenarios"]) == SCENARIOS

    for name, scenario in results["scenarios"].items():
        assert scenario["status"] == "measured", name
        assert scenario["config"]["tiers"]["default"]["strong"] == "a"
        runs = scenario["runs"]
        modes = ["json"] if name == "cache_hit" else MODES  # streams are never cached
        assert [(r["mode"], r["concurrency"]) for r in runs] == [(m, 2) for m in modes]
        for run in runs:
            for side in ("direct", "gateway"):
                assert run[side]["errors"] == 0, run[side]["first_error"]
                assert run[side]["requests"] == 4
                assert run[side]["rps"] > 0
                _finite_stats(run[side]["latency"])
            _finite_stats(run["added"]["latency"])
            if run["mode"] == "stream":
                _finite_stats(run["added"]["first_chunk"])
            else:
                assert run["added"]["first_chunk"] is None

    table = (out / "overhead.md").read_text()
    for mode in MODES:
        assert f"## {mode}" in table
    assert table.count("| random | 2 |") == len(MODES)
