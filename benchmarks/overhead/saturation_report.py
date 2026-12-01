"""Summarise and write a saturation run: median with min and max per cell, as JSON and Markdown."""

import json
import statistics
from pathlib import Path

#: The per-cell figures summarised across repetitions, with their Markdown labels.
FIGURES = {
    "rps": "req/s",
    "latency_p50": "p50 ms",
    "latency_p99": "p99 ms",
    "cpu_ms_per_req": "CPU ms/req",
    "idle_cpu_ms_per_req": "idle CPU ms/req",
}


def spread(values: list[float]) -> dict | None:
    """Median, min, max and the range as a percentage of the median; None with no values."""
    if not values:
        return None
    median = statistics.median(values)
    low, high = min(values), max(values)
    return {
        "median": round(median, 3),
        "min": round(low, 3),
        "max": round(high, 3),
        "n": len(values),
        "range_pct": round((high - low) / median * 100, 1) if median else None,
    }


def _figure(cell: dict, key: str) -> float | None:
    if key.startswith("latency_"):
        latency = cell["latency"]
        return None if latency is None else latency[key.removeprefix("latency_")]
    return cell[key]


def summarise(cells: list[dict]) -> dict:
    """`{variant: {mode: {figure: spread}}}` over every repetition of each cell."""
    out: dict = {}
    for cell in cells:
        out.setdefault(cell["variant"], {}).setdefault(cell["mode"], []).append(cell)
    return {
        variant: {
            mode: {
                key: spread([v for c in group if (v := _figure(c, key)) is not None])
                for key in FIGURES
            }
            | {"errors": sum(c["errors"] for c in group)}
            for mode, group in modes.items()
        }
        for variant, modes in out.items()
    }


def _cell_text(stats: dict | None) -> str:
    if stats is None:
        return "-"
    pct = "" if stats["range_pct"] is None else f", {stats['range_pct']:.1f}%"
    return f"{_num(stats['median'])} ({_num(stats['min'])}-{_num(stats['max'])}{pct})"


def _num(value: float) -> str:
    """Three significant figures, never in exponent form."""
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


def markdown(results: dict) -> str:
    meta = results["meta"]
    params = meta["parameters"]
    lines = [
        "# Gateway saturation",
        "",
        f"- date: {meta['date']}",
        f"- command: `{meta['command']}`",
        f"- python: {meta['python']}, litellm: {meta['litellm']}",
        f"- platform: {meta['platform']}",
        f"- cpus: {meta['cpu_count']}" + (f" ({meta['cores']})" if meta.get("cores") else ""),
        f"- load average (1, 5, 15 min) at start: {meta['loadavg_start']}, "
        f"at end: {meta['loadavg_end']}",
        f"- gateway CPU read with: {meta['cpu_method'] or 'unavailable on this platform'}",
        f"- usage chunk requested on streams: {'yes' if params['include_usage'] else 'no'}",
        "- parameters: " + ", ".join(f"{k}={v}" for k, v in params.items()),
        "",
        "Closed loop at a fixed connection count, gateway only. Each cell is the",
        "median over repetitions with (min-max, range as % of the median).",
        "CPU is the gateway process's user+system time over the recorded window,",
        "all threads, divided by recorded requests; idle CPU is the same process",
        "over an equal window with no requests, divided by the same count.",
        "CPU figures compare only within one connection count.",
        "",
        "## Repetitions",
        "",
        "| rep | order | load average at start |",
        "|---|---|---|",
    ]
    lines += [
        f"| {r['rep']} | {', '.join(r['order'])} | {r['loadavg_start']} |"
        for r in results["repetitions"]
    ]
    lines.append("")
    head = "| variant | " + " | ".join(FIGURES.values()) + " | errors |"
    for mode in params["modes"]:
        rows = [
            (variant, modes[mode]) for variant, modes in results["summary"].items() if mode in modes
        ]
        if not rows:
            continue
        lines += [f"## {mode}", "", head, "|" + "---|" * (head.count("|") - 1)]
        for variant, stats in rows:
            cells = [_cell_text(stats[key]) for key in FIGURES]
            lines.append(f"| {variant} | " + " | ".join(cells) + f" | {stats['errors']} |")
        lines.append("")
    if results.get("failures"):
        lines += ["## Not measured", ""]
        for failure in results["failures"]:
            reason = failure["reason"].splitlines()[0]
            lines.append(f"- {failure['variant']} (rep {failure['rep']}): {reason}")
        lines.append("")
    return "\n".join(lines)


def write(results: dict, out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    as_json, as_md = out / "saturation.json", out / "saturation.md"
    as_json.write_text(json.dumps(results, indent=2) + "\n")
    as_md.write_text(markdown(results))
    return as_json, as_md
