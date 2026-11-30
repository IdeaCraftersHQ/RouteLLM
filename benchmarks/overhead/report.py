"""Write a run's results as JSON and as Markdown tables."""

import json
from pathlib import Path


def _ms(stats: dict | None, key: str) -> str:
    return "-" if stats is None else f"{stats[key]:.2f}"


def _rows(results: dict, mode: str) -> list[str]:
    stream = mode == "stream"
    head = (
        "| scenario | conc | added p50 | added p95 | added p99 | added mean "
        + ("| added TTFC p50 | added TTFC p95 " if stream else "")
        + "| gateway p50 | direct p50 | gateway req/s | direct req/s | errors |"
    )
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    for name, scenario in results["scenarios"].items():
        for run in scenario.get("runs", []):
            if run["mode"] != mode:
                continue
            gateway, direct, add = run["gateway"], run["direct"], run["added"]
            cells = [name, str(run["concurrency"])]
            cells += [_ms(add["latency"], k) for k in ("p50", "p95", "p99", "mean")]
            if stream:
                cells += [_ms(add["first_chunk"], k) for k in ("p50", "p95")]
            cells += [
                _ms(gateway["latency"], "p50"),
                _ms(direct["latency"], "p50"),
                f"{gateway['rps']:.0f}",
                f"{direct['rps']:.0f}",
                str(gateway["errors"] + direct["errors"]),
            ]
            rows.append("| " + " | ".join(cells) + " |")
    return rows


def markdown(results: dict) -> str:
    """The run as Markdown: parameters, one table per mode, what was not measured."""
    meta = results["meta"]
    params = meta["parameters"]
    lines = [
        "# Gateway overhead",
        "",
        f"- date: {meta['date']}",
        f"- command: `{meta['command']}`",
        f"- python: {meta['python']}",
        f"- platform: {meta['platform']}",
        f"- cpus: {meta['cpu_count']}",
        f"- load average (1, 5, 15 min) at start: {meta['loadavg_start']}, "
        f"at end: {meta['loadavg_end']}",
        "- parameters: " + ", ".join(f"{k}={v}" for k, v in params.items()),
        "",
        "Milliseconds. `added` is the gateway's statistic minus the direct one,",
        "statistic by statistic, over the same requests count and concurrency.",
        "",
    ]
    for mode in params["modes"]:
        lines += [f"## {mode}", "", *_rows(results, mode), ""]
    skipped = [(name, s) for name, s in results["scenarios"].items() if s["status"] != "measured"]
    if skipped:
        lines += ["## Not measured", ""]
        lines += [f"- {name}: {s['status']}: {s['reason']}" for name, s in skipped]
        lines.append("")
    return "\n".join(lines)


def write(results: dict, out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    as_json, as_md = out / "overhead.json", out / "overhead.md"
    as_json.write_text(json.dumps(results, indent=2) + "\n")
    as_md.write_text(markdown(results))
    return as_json, as_md
