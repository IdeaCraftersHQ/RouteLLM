"""Saturation mode: the gateway alone under a closed loop at a fixed connection count.

Run `python -m benchmarks.overhead.saturation --help` from the repository root.

One or more named variants (a scenario, or a config file, each with
optional extra environment) are measured over several repetitions.
Every repetition visits the variants in a rotated order so slow drift
in host load spreads over all of them. For each variant a fresh
gateway is started; for each mode it takes unrecorded warm-up requests,
then a fixed number of recorded ones, then sits idle for as long as the
recorded batch took. The gateway's CPU time is read from outside the
process (see `benchmarks.overhead.cpu`) around the recorded window and
the idle window. The report gives each figure as the median over
repetitions with its min and max, and the load average at the start of
each repetition.
"""

import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from benchmarks.overhead import cpu, load, saturation_report
from benchmarks.overhead.procs import REPO_ROOT, Child, ChildFailed
from benchmarks.overhead.runner import MODES, _gateway_env, _loadavg, _ml_missing
from benchmarks.overhead.scenarios import SCENARIOS, Built

#: Set for the gateway: the fake upstream's `/v1` base, for config files to read as `${...}`.
UPSTREAM_BASE_ENV = "BENCH_UPSTREAM_BASE"


@dataclass(frozen=True)
class Variant:
    """One configuration under test: a scenario name or a config file, plus environment."""

    name: str
    source: str
    env: dict = field(default_factory=dict)

    @property
    def is_file(self) -> bool:
        return self.source not in SCENARIOS


def parse_variant(tokens: list[str]) -> Variant:
    """`NAME SOURCE [KEY=VALUE ...]` from the command line."""
    if len(tokens) < 2:
        raise argparse.ArgumentTypeError("--variant takes NAME SOURCE [KEY=VALUE ...]")
    name, source, *pairs = tokens
    env = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise argparse.ArgumentTypeError(f"--variant {name}: {pair!r} is not KEY=VALUE")
        env[key] = value
    if source not in SCENARIOS and not Path(source).is_file():
        raise argparse.ArgumentTypeError(
            f"--variant {name}: {source!r} is neither a scenario nor a config file"
        )
    return Variant(name, source, env)


def rotated(items: list, rep: int) -> list:
    """`items` started at position `rep` (mod its length) and wrapped round."""
    if not items:
        return []
    k = rep % len(items)
    return items[k:] + items[:k]


def request_body(stream: bool, include_usage: bool) -> dict:
    """The gateway request; a stream asks for a usage chunk when `include_usage`."""
    body = load.request_body("default", stream)
    if stream and include_usage:
        body["stream_options"] = {"include_usage": True}
    return body


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.overhead.saturation",
        description="Saturate the RouteLLM gateway alone and report its CPU per request.",
    )
    parser.add_argument(
        "--variant",
        action="append",
        nargs="+",
        metavar=("NAME", "SOURCE"),
        default=[],
        help=(
            "NAME SOURCE [KEY=VALUE ...]: a configuration to measure. SOURCE is a scenario "
            "name or a config file (its endpoints may read the fake upstream's base from "
            f"${{{UPSTREAM_BASE_ENV}}}); KEY=VALUE pairs are set in the gateway's environment. "
            "Repeat to compare; without any, --scenario is measured alone."
        ),
    )
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS),
        default="constant",
        help="the scenario measured when no --variant is given",
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--connections", type=int, default=16, help="closed-loop connections")
    parser.add_argument("--warmup", type=int, default=200, help="unrecorded requests per cell")
    parser.add_argument("--requests", type=int, default=2000, help="recorded requests per cell")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--include-usage",
        action="store_true",
        help="streams send stream_options.include_usage; the fake upstream then adds a usage chunk",
    )
    parser.add_argument("--delay-ms", type=float, default=10.0, help="upstream delay")
    parser.add_argument("--response-bytes", type=int, default=1024)
    parser.add_argument("--stream-chunks", type=int, default=16)
    parser.add_argument("--startup-timeout", type=float, default=180.0, help="seconds")
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "benchmarks/overhead/results/saturation"
    )
    args = parser.parse_args(argv)
    try:
        args.variants = [parse_variant(tokens) for tokens in args.variant] or [
            Variant(args.scenario, args.scenario)
        ]
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    names = [v.name for v in args.variants]
    if len(set(names)) != len(names):
        parser.error(f"variant names must differ: {names}")
    return args


def _prepare(variant: Variant, upstream_base: str, workdir: Path) -> tuple[Built, list, Path]:
    """Write the variant's config; return what each request carries, its routers, the path."""
    workdir.mkdir(parents=True)
    path = workdir / "config.yaml"
    if variant.is_file:
        text = Path(variant.source).read_text()
        path.write_text(text)
        config = yaml.safe_load(text) or {}
        tiers = config.get("tiers") or {}
        routers = sorted({t["router"] for t in tiers.values() if t.get("router")}) or ["random"]
        return Built(config, {}), routers, path
    scenario = SCENARIOS[variant.source]
    missing = _ml_missing() if scenario.needs_ml else []
    if missing:
        raise ChildFailed(f"the `ml` extra is not installed (missing: {', '.join(missing)})")
    built = scenario.build(workdir, upstream_base)
    path.write_text(yaml.safe_dump(built.config, sort_keys=False))
    return built, list(scenario.routers), path


def _read_cpu(pid: int) -> float | None:
    try:
        return cpu.process_cpu_seconds(pid)
    except cpu.CpuUnavailable:
        return None


def _per_request_ms(before, after, count) -> float | None:
    if before is None or after is None or not count:
        return None
    return round((after - before) / count * 1000, 4)


def _cell(args, url: str, built: Built, mode: str, pid: int) -> dict:
    stream = mode == "stream"
    body = request_body(stream, args.include_usage)

    def batch(count):
        return load.run_batch(
            url,
            body,
            built.headers,
            concurrency=args.connections,
            count=count,
            stream=stream,
            session_per_worker=built.session_per_worker,
            count_usage=stream,
        )

    batch(args.warmup)
    loadavg = _loadavg()
    cpu0 = _read_cpu(pid)
    samples = batch(args.requests)
    cpu1 = _read_cpu(pid)
    time.sleep(samples.wall)
    cpu2 = _read_cpu(pid)
    return {
        "mode": mode,
        "loadavg_start": loadavg,
        "requests": args.requests,
        "rps": round(len(samples.latency) / samples.wall, 1) if samples.wall else 0.0,
        "latency": load.summary(samples.latency),
        "first_chunk": load.summary(samples.first_chunk),
        "cpu_ms_per_req": _per_request_ms(cpu0, cpu1, args.requests),
        "idle_cpu_ms_per_req": _per_request_ms(cpu1, cpu2, args.requests),
        "window_s": round(samples.wall, 3),
        "usage_chunks": samples.usage_chunks,
        "errors": samples.errors,
        "first_error": samples.first_error,
    }


def _variant_cells(args, variant: Variant, rep: int, upstream: Child, workdir: Path) -> list:
    upstream_base = f"{upstream.base}/v1"
    scratch = workdir / f"{variant.name}-{rep}"
    built, routers, config_path = _prepare(variant, upstream_base, scratch)
    env = {**_gateway_env(config_path), UPSTREAM_BASE_ENV: upstream_base, **variant.env}
    gateway = Child(
        "benchmarks.overhead.gateway",
        ["--routers", *routers],
        workdir=config_path.parent,
        env=env,
        name="gateway",
    )
    streams = variant.is_file or SCENARIOS[variant.source].stream
    modes = [m for m in args.modes if m == "json" or streams]
    try:
        gateway.wait_ready(args.startup_timeout)
        url = f"{gateway.base}/v1/chat/completions"
        cells = [_cell(args, url, built, mode, gateway.process.pid) for mode in modes]
    finally:
        gateway.stop()
    if any(c["errors"] for c in cells):
        cells[-1]["gateway_log_tail"] = gateway.log_tail()
    return [{"rep": rep, "variant": variant.name, **c} for c in cells]


def _cores() -> str | None:
    """Performance and efficiency core counts on macOS; None elsewhere."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{out[0]} performance + {out[1]} efficiency" if len(out) == 2 else None


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _describe(variant: Variant) -> dict:
    out = {"source": variant.source if not variant.is_file else Path(variant.source).name}
    if variant.env:
        out["env"] = variant.env
    return out


def run(argv=None) -> int:
    args = parse_args(argv)
    workdir = Path(tempfile.mkdtemp(prefix="routellm-saturation-"))
    params = {
        "connections": args.connections,
        "warmup": args.warmup,
        "requests": args.requests,
        "repetitions": args.repetitions,
        "modes": args.modes,
        "include_usage": args.include_usage,
        "delay_ms": args.delay_ms,
        "response_bytes": args.response_bytes,
        "stream_chunks": args.stream_chunks,
    }
    results = {
        "meta": {
            "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "command": shlex.join(
                ["python", "-m", "benchmarks.overhead.saturation", *(argv or [])]
            ),
            "python": platform.python_version(),
            "litellm": _version("litellm"),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "cores": _cores(),
            "cpu_method": cpu.method(),
            "gateway": "create_app + uvicorn defaults (one worker, access log on)",
            "parameters": params,
            "variants": {v.name: _describe(v) for v in args.variants},
            "loadavg_start": _loadavg(),
        },
        "repetitions": [],
        "cells": [],
        "failures": [],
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
        ],
        workdir=workdir,
        env=dict(os.environ),
        name="upstream",
    )
    try:
        upstream.wait_ready(args.startup_timeout)
        for rep in range(args.repetitions):
            order = rotated(args.variants, rep)
            results["repetitions"].append(
                {"rep": rep, "order": [v.name for v in order], "loadavg_start": _loadavg()}
            )
            for variant in order:
                print(f"rep {rep}: {variant.name} ...", file=sys.stderr, flush=True)
                try:
                    results["cells"] += _variant_cells(args, variant, rep, upstream, workdir)
                except ChildFailed as exc:
                    results["failures"].append(
                        {"rep": rep, "variant": variant.name, "reason": str(exc)}
                    )
    finally:
        upstream.stop()
        shutil.rmtree(workdir, ignore_errors=True)
    results["meta"]["loadavg_end"] = _loadavg()
    results["summary"] = saturation_report.summarise(results["cells"])
    # The results name no host path: the scratch directory becomes a placeholder.
    results = json.loads(json.dumps(results).replace(str(workdir), "<workdir>"))
    as_json, as_md = saturation_report.write(results, args.out)
    print(f"wrote {as_json} and {as_md}", file=sys.stderr)
    errored = any(c["errors"] for c in results["cells"])
    return 1 if results["failures"] or errored else 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
