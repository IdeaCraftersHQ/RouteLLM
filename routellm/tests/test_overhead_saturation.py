"""The overhead harness's saturation mode (`python -m benchmarks.overhead.saturation`).

Pure checks of the pieces (median and range, rotation, the CPU readers'
parsing, the usage request), a CPU reader check against a child that
burns a known amount of CPU in a worker thread, and one tiny end-to-end
run. Nothing asserts on a time or a rate: a loaded runner makes those
meaningless. CPU figures are checked for sign and order of magnitude
only, and for being read from the gateway process.
"""

import json
import math
import subprocess
import sys
import textwrap

import pytest

from benchmarks.overhead import cpu, load, saturation
from benchmarks.overhead.fake_upstream import build_app
from benchmarks.overhead.saturation_report import FIGURES, spread, summarise

# --- median and range -------------------------------------------------------


def test_spread_is_median_min_max_and_range_over_the_median():
    assert spread([3.0, 1.0, 2.0]) == {
        "median": 2.0,
        "min": 1.0,
        "max": 3.0,
        "n": 3,
        "range_pct": 100.0,
    }
    assert spread([10.0, 1.0, 2.0, 3.0])["median"] == 2.5
    assert spread([4.0])["range_pct"] == 0.0
    assert spread([]) is None


def test_summarise_groups_cells_by_variant_and_mode():
    def cell(variant, mode, value):
        latency = {"p50": value, "p95": value, "p99": value * 2, "mean": value}
        return {
            "variant": variant,
            "mode": mode,
            "rps": value * 100,
            "latency": latency,
            "cpu_ms_per_req": value,
            "idle_cpu_ms_per_req": 0.0,
            "errors": 0,
        }

    cells = [cell("a", "json", v) for v in (1.0, 2.0, 4.0)] + [cell("b", "stream", 5.0)]
    summary = summarise(cells)
    assert set(summary) == {"a", "b"}
    assert set(summary["a"]["json"]) == set(FIGURES) | {"errors"}
    assert summary["a"]["json"]["cpu_ms_per_req"]["median"] == 2.0
    assert summary["a"]["json"]["latency_p99"] == spread([2.0, 4.0, 8.0])
    assert summary["b"]["stream"]["rps"]["n"] == 1


# --- rotation ---------------------------------------------------------------


def test_each_repetition_starts_one_variant_later():
    names = ["a", "b", "c"]
    assert [saturation.rotated(names, rep) for rep in range(4)] == [
        ["a", "b", "c"],
        ["b", "c", "a"],
        ["c", "a", "b"],
        ["a", "b", "c"],
    ]
    assert saturation.rotated(["only"], 5) == ["only"]


# --- CPU readers ------------------------------------------------------------


def test_proc_stat_is_read_after_the_last_parenthesis():
    # A command name may hold spaces and parentheses; utime=250, stime=50 ticks.
    fields = ["S", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "250", "50", "7", "8"]
    text = "4242 (odd) name (x)) " + " ".join(fields) + "\n"
    assert cpu.parse_proc_stat(text, 100) == 3.0


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("0:00.47\n", 0.47), ("  736:38.82", 736 * 60 + 38.82), ("01:02:03", 3723.0)],
)
def test_ps_time_column(text, seconds):
    assert cpu.parse_ps_time(text) == pytest.approx(seconds)


def test_ps_time_with_days():
    assert cpu.parse_ps_time("2-00:00:01") == pytest.approx(2 * 86400 + 1)


_BURNER = textwrap.dedent(
    """
    import sys, threading, time

    def burn():
        while time.process_time() < 0.4:
            pass

    worker = threading.Thread(target=burn)
    worker.start()
    worker.join()
    print("burnt", flush=True)
    sys.stdin.read()
    """
)


@pytest.mark.skipif(cpu.method() is None, reason="no CPU reader on this platform")
def test_reader_counts_cpu_burnt_in_a_worker_thread():
    child = subprocess.Popen(
        [sys.executable, "-c", _BURNER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline().strip() == "burnt"
        # The child stopped at 0.4 s of its own CPU, all of it in a non-main thread.
        assert cpu.process_cpu_seconds(child.pid) >= 0.38
    finally:
        child.stdin.close()
        child.wait(timeout=30)


# --- usage ------------------------------------------------------------------


def test_request_body_asks_for_usage_only_on_a_stream_with_the_flag():
    assert saturation.request_body(True, True)["stream_options"] == {"include_usage": True}
    assert "stream_options" not in saturation.request_body(True, False)
    assert "stream_options" not in saturation.request_body(False, True)


def _stream_events(include_usage: bool) -> list[dict]:
    from starlette.testclient import TestClient

    client = TestClient(build_app(0, 64, 4, 0))
    body = saturation.request_body(True, include_usage)
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        lines = [line for line in response.iter_lines() if line.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    return [json.loads(line[5:]) for line in lines[:-1]]


def test_fake_upstream_sends_a_usage_chunk_only_when_asked():
    with_usage = _stream_events(True)
    assert with_usage[-1]["usage"]["total_tokens"] > 0
    assert with_usage[-1]["choices"] == []
    assert not any("usage" in e for e in _stream_events(False))


def test_usage_lines_are_counted_only_when_asked():
    line = 'data: {"choices": [], "usage": {"total_tokens": 3}}'
    assert load._has_usage(line)
    assert not load._has_usage('data: {"choices": [], "usage": null}')
    assert not load._has_usage("data: [DONE]")


# --- variants ---------------------------------------------------------------


def test_variant_takes_a_scenario_or_a_file_and_environment(tmp_path):
    config = tmp_path / "gw.yaml"
    config.write_text("tiers: {}\n")
    args = saturation.parse_args(
        ["--variant", "base", "constant", "--variant", "alt", str(config), "FOO=1", "BAR=a=b"]
    )
    base, alt = args.variants
    assert (base.name, base.source, base.env, base.is_file) == ("base", "constant", {}, False)
    assert alt.is_file and alt.env == {"FOO": "1", "BAR": "a=b"}
    assert [v.name for v in saturation.parse_args([]).variants] == ["constant"]


@pytest.mark.parametrize(
    "argv",
    [
        ["--variant", "a"],
        ["--variant", "a", "no-such-scenario-or-file"],
        ["--variant", "a", "constant", "NOEQUALS"],
        ["--variant", "a", "constant", "--variant", "a", "random"],
    ],
)
def test_bad_variants_are_usage_errors(argv):
    with pytest.raises(SystemExit):
        saturation.parse_args(argv)


# --- end to end -------------------------------------------------------------

_CONFIG_FILE = """\
endpoints:
  a: {model: openai/bench-a, api_base: "${BENCH_UPSTREAM_BASE}", api_key_env: BENCH_UPSTREAM_KEY}
  b: {model: openai/bench-b, api_base: "${BENCH_UPSTREAM_BASE}", api_key_env: BENCH_UPSTREAM_KEY}
tiers:
  default: {router: random, threshold: 0.5, strong: a, weak: b}
"""


def _finite(value):
    return isinstance(value, float) and math.isfinite(value)


@pytest.mark.slow
def test_saturation_run_end_to_end(tmp_path, monkeypatch):
    config = tmp_path / "file.yaml"
    config.write_text(_CONFIG_FILE)
    started: dict[int, str] = {}
    read: list[int] = []

    class RecordingChild(saturation.Child):
        def __init__(self, module, *a, **kw):
            super().__init__(module, *a, **kw)
            started[self.process.pid] = module

    real_read = cpu.process_cpu_seconds

    def recording_read(pid):
        read.append(pid)
        return real_read(pid)

    monkeypatch.setattr(saturation, "Child", RecordingChild)
    monkeypatch.setattr(cpu, "process_cpu_seconds", recording_read)
    out = tmp_path / "out"
    requests = 50
    code = saturation.run(
        [
            *("--variant", "scen", "constant", "--variant", "file", str(config), "X_BENCH=1"),
            *("--repetitions", "2", "--connections", "2", "--warmup", "2"),
            *("--requests", str(requests), "--delay-ms", "1", "--include-usage"),
            *("--out", str(out)),
        ]
    )
    results = json.loads((out / "saturation.json").read_text())
    assert code == 0, results["failures"] or [c["first_error"] for c in results["cells"]]
    assert "routellm-saturation-" not in (out / "saturation.json").read_text()

    meta = results["meta"]
    for key in ("date", "command", "python", "litellm", "platform", "cpu_count", "loadavg_end"):
        assert meta[key], key
    assert meta["parameters"]["include_usage"] is True
    assert meta["variants"]["file"] == {"source": "file.yaml", "env": {"X_BENCH": "1"}}

    # Rotation: the second repetition starts with the second variant.
    assert [r["order"] for r in results["repetitions"]] == [["scen", "file"], ["file", "scen"]]
    assert all(len(r["loadavg_start"]) == 3 for r in results["repetitions"])
    assert [(c["rep"], c["variant"], c["mode"]) for c in results["cells"]] == [
        (rep, variant, mode)
        for rep, order in enumerate([["scen", "file"], ["file", "scen"]])
        for variant in order
        for mode in ("json", "stream")
    ]

    # CPU is read from gateway processes only, never the upstream or this one.
    assert read and {started.get(pid) for pid in read} == {"benchmarks.overhead.gateway"}
    for cell in results["cells"]:
        assert cell["errors"] == 0, cell["first_error"]
        assert cell["requests"] == requests
        assert cell["rps"] > 0
        assert set(cell["latency"]) == {"p50", "p95", "p99", "mean"}
        if cpu.method() is not None:
            # Positive and of a plausible order: a request costs the gateway
            # well under a CPU-second and more than a few microseconds.
            assert _finite(cell["cpu_ms_per_req"])
            assert 0.005 < cell["cpu_ms_per_req"] < 1000
            assert _finite(cell["idle_cpu_ms_per_req"]) and cell["idle_cpu_ms_per_req"] >= 0
        assert cell["window_s"] > 0
        # Every streamed answer carried the usage chunk the flag asked for.
        assert cell["usage_chunks"] == (requests if cell["mode"] == "stream" else 0)

    for variant in ("scen", "file"):
        for mode in ("json", "stream"):
            stats = results["summary"][variant][mode]
            assert stats["cpu_ms_per_req"]["n"] == 2
            assert stats["errors"] == 0

    table = (out / "saturation.md").read_text()
    assert "usage chunk requested on streams: yes" in table
    assert "| 1 | file, scen |" in table
    for mode in ("json", "stream"):
        assert f"## {mode}" in table
    assert table.count("| scen | ") == 2


@pytest.mark.slow
def test_streams_carry_no_usage_chunk_by_default(tmp_path):
    out = tmp_path / "out"
    code = saturation.run(
        [
            *("--modes", "stream", "--repetitions", "1", "--connections", "2"),
            *("--warmup", "1", "--requests", "6", "--delay-ms", "1", "--out", str(out)),
        ]
    )
    results = json.loads((out / "saturation.json").read_text())
    assert code == 0, results
    assert results["meta"]["parameters"]["include_usage"] is False
    (cell,) = results["cells"]
    assert cell["usage_chunks"] == 0
    assert "usage chunk requested on streams: no" in (out / "saturation.md").read_text()


def test_overhead_runner_does_not_count_usage():
    """The overhead mode's per-side summary keeps exactly its fields."""
    from benchmarks.overhead import runner

    samples = load.Samples(latency=[0.01], wall=1.0, usage_chunks=3)
    assert set(runner._side(samples, 1)) == {
        "requests",
        "latency",
        "first_chunk",
        "rps",
        "errors",
        "first_error",
    }
