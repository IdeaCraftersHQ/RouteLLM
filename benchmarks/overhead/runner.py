"""Drive every selected scenario and collect the numbers.

For each scenario the gateway is started fresh against a generated
config. For each mode and concurrency level the same requests are sent
straight to the fake upstream and through the gateway, in alternating
rounds so slow drift in host load falls on both paths alike. Warm-up
requests on both paths come first and are not recorded.
"""

import argparse
import datetime
import importlib.util
import json
import os
import platform
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

from benchmarks.overhead import load, report
from benchmarks.overhead.procs import REPO_ROOT, Child, ChildFailed
from benchmarks.overhead.scenarios import DEFAULT_SCENARIOS, SCENARIOS, UPSTREAM_KEY_ENV

MODES = ("json", "stream")
ML_MODULES = ("torch", "transformers", "huggingface_hub")


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.overhead",
        description="Measure what the RouteLLM gateway adds to a request, against a fake upstream.",
    )
    parser.add_argument(
        "--scenarios", nargs="+", choices=list(SCENARIOS), default=list(DEFAULT_SCENARIOS)
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument(
        "--concurrency",
        nargs="+",
        type=int,
        default=[1, 8, 16],
        help=(
            "connection counts; the load generator is one process, and above about 20 "
            "connections its own latency tail swamps the direct baseline"
        ),
    )
    parser.add_argument(
        "--requests", type=int, default=1000, help="recorded requests per path and level"
    )
    parser.add_argument("--warmup", type=int, default=50, help="unrecorded requests per path")
    parser.add_argument("--rounds", type=int, default=4, help="direct/gateway alternations")
    parser.add_argument("--delay-ms", type=float, default=10.0, help="upstream delay")
    parser.add_argument("--response-bytes", type=int, default=1024)
    parser.add_argument("--stream-chunks", type=int, default=16)
    parser.add_argument("--embed-delay-ms", type=float, default=0.0)
    parser.add_argument("--startup-timeout", type=float, default=180.0, help="seconds")
    parser.add_argument(
        "--keep-workdir", action="store_true", help="keep generated configs and process logs"
    )
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks/overhead/results")
    return parser.parse_args(argv)


def _ml_missing() -> list[str]:
    return [m for m in ML_MODULES if importlib.util.find_spec(m) is None]


def _gateway_env(config_path: Path) -> dict:
    env = dict(os.environ)
    env.pop("ROUTELLM_CONFIG", None)
    env.update(
        {
            "ROUTELLM_SYSTEM_CONFIG": str(config_path),
            "ROUTELLM_NO_USER_CONFIG": "1",
            UPSTREAM_KEY_ENV: "bench-upstream",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
    )
    return env


def _side(samples: load.Samples, count: int) -> dict:
    return {
        "requests": count,
        "latency": load.summary(samples.latency),
        "first_chunk": load.summary(samples.first_chunk),
        "rps": round(len(samples.latency) / samples.wall, 1) if samples.wall else 0.0,
        "errors": samples.errors,
        "first_error": samples.first_error,
    }


def _measure(args, direct_url, gateway_url, built, mode, concurrency) -> dict:
    stream = mode == "stream"
    per_round = [args.requests // args.rounds] * args.rounds
    per_round[-1] += args.requests - sum(per_round)
    paths = {
        "direct": (direct_url, load.request_body("bench", stream)),
        "gateway": (gateway_url, load.request_body("default", stream)),
    }
    pooled = {name: load.Samples() for name in paths}

    def batch(name, count):
        url, body = paths[name]
        return load.run_batch(
            url,
            body,
            built.headers,
            concurrency=concurrency,
            count=count,
            stream=stream,
            session_per_worker=built.session_per_worker,
        )

    for name in paths:
        batch(name, args.warmup)
    for count in per_round:
        for name in paths:
            pooled[name].extend(batch(name, count))
    direct, gateway = (_side(pooled[n], args.requests) for n in paths)
    return {
        "mode": mode,
        "concurrency": concurrency,
        "direct": direct,
        "gateway": gateway,
        "added": {
            "latency": load.added(gateway["latency"], direct["latency"]),
            "first_chunk": load.added(gateway["first_chunk"], direct["first_chunk"]),
        },
    }


def _scenario(args, name, upstream: Child, workdir: Path) -> dict:
    scenario = SCENARIOS[name]
    result = {"summary": scenario.summary, "routers": list(scenario.routers)}
    missing = _ml_missing() if scenario.needs_ml else []
    if missing:
        reason = f"the `ml` extra is not installed (missing: {', '.join(missing)})"
        return {**result, "status": "not measured", "reason": reason}
    scenario_dir = workdir / name
    scenario_dir.mkdir()
    built = scenario.build(scenario_dir, f"{upstream.base}/v1")
    config_path = scenario_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(built.config, sort_keys=False))
    # The results name no host path: the scratch directory becomes a placeholder.
    result["config"] = json.loads(json.dumps(built.config).replace(str(workdir), "<workdir>"))
    gateway = Child(
        "benchmarks.overhead.gateway",
        ["--routers", *scenario.routers],
        workdir=scenario_dir,
        env=_gateway_env(config_path),
        name="gateway",
    )
    try:
        gateway.wait_ready(args.startup_timeout)
        result["loadavg_start"] = _loadavg()
        modes = [m for m in args.modes if m == "json" or scenario.stream]
        result["runs"] = [
            _measure(
                args,
                f"{upstream.base}/v1/chat/completions",
                f"{gateway.base}/v1/chat/completions",
                built,
                mode,
                concurrency,
            )
            for mode in modes
            for concurrency in args.concurrency
        ]
        result["loadavg_end"] = _loadavg()
    except ChildFailed as exc:
        return {**result, "status": "failed", "reason": str(exc)}
    finally:
        gateway.stop()
    if gateway.process.returncode not in (0, -15):
        result["gateway_exit"] = gateway.process.returncode
    errors = sum(r[s]["errors"] for r in result["runs"] for s in ("direct", "gateway"))
    if errors:
        result["gateway_log_tail"] = gateway.log_tail()
    return {**result, "status": "measured"}


def _loadavg() -> list[float]:
    return [round(x, 2) for x in os.getloadavg()]


def run(argv=None) -> int:
    args = parse_args(argv)
    workdir = Path(tempfile.mkdtemp(prefix="routellm-overhead-"))
    params = {
        "scenarios": args.scenarios,
        "modes": args.modes,
        "concurrency": args.concurrency,
        "requests": args.requests,
        "warmup": args.warmup,
        "rounds": args.rounds,
        "delay_ms": args.delay_ms,
        "response_bytes": args.response_bytes,
        "stream_chunks": args.stream_chunks,
        "embed_delay_ms": args.embed_delay_ms,
    }
    results = {
        "meta": {
            "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "command": shlex.join(["python", "-m", "benchmarks.overhead", *(argv or [])]),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "gateway": "create_app + uvicorn defaults (one worker, access log on)",
            "parameters": params,
            "loadavg_start": _loadavg(),
        },
        "scenarios": {},
    }
    upstream = Child(
        "benchmarks.overhead.fake_upstream",
        [
            "--delay-ms",
            str(args.delay_ms),
            "--response-bytes",
            str(args.response_bytes),
            "--stream-chunks",
            str(args.stream_chunks),
            "--embed-delay-ms",
            str(args.embed_delay_ms),
        ],
        workdir=workdir,
        env=dict(os.environ),
        name="upstream",
    )
    try:
        upstream.wait_ready(args.startup_timeout)
        for name in args.scenarios:
            print(f"scenario {name} ...", file=sys.stderr, flush=True)
            results["scenarios"][name] = _scenario(args, name, upstream, workdir)
            print(f"scenario {name}: {results['scenarios'][name]['status']}", file=sys.stderr)
    finally:
        upstream.stop()
        if args.keep_workdir:
            print(f"kept {workdir}", file=sys.stderr)
        else:
            shutil.rmtree(workdir, ignore_errors=True)
    results["meta"]["loadavg_end"] = _loadavg()
    as_json, as_md = report.write(results, args.out)
    print(f"wrote {as_json} and {as_md}", file=sys.stderr)
    failed = [n for n, s in results["scenarios"].items() if s["status"] == "failed"]
    errored = [
        n
        for n, s in results["scenarios"].items()
        if any(r[p]["errors"] for r in s.get("runs", []) for p in ("direct", "gateway"))
    ]
    return 1 if failed or errored else 0
