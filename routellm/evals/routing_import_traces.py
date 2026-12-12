"""Build an outcome set from a trace directory written by compare replay or shadow comparison.

One trace file per call (`routellm.quality.QualityManager.record_trace`). The
calls of one comparison share `routellm.comparison.id`; that id is the
prompt id and each trace is one endpoint's cell:

- `score`: `reward.score`, else `routellm.comparison.score`, else the row
  of a scores file (`routellm.quality_scores score`) for the trace id. It
  is null when no judge ran, and the primary of a shadow comparison is
  never judged, so a primary cell has a score only from the scores file.
- `cost_usd`: `routellm.comparison.metrics.cost_usd` (candidate, shadow),
  `routellm.cost_usd` (primary).
- `answer_len`: `frontier.usage.completion_tokens`, else
  `frontier.output_len` (characters). One unit for the whole file: tokens
  when every cell has a token count, characters otherwise.
- `messages`: one user message from `input.prompt`, only when content was
  captured.
- `scores`: `routellm.path[*].win_rate` keyed by router name.
- `group`: `routellm.area`.

Left out: traces with no comparison block, a comparison error, or a cache
hit (its cost is not the endpoint's). Two traces for one endpoint on one
comparison id make that cell missing, because the pair cannot be told apart.
A judge score is a rubric or model reward, not correctness.
"""

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routellm.evals.outcomes import Cell, Meta, OutcomeError, OutcomeSet, Prompt

__all__ = ["TraceImportReport", "import_traces", "read_scores_file"]

_PRIMARY = "primary"


@dataclass
class TraceImportReport:
    """What the import read, kept and left out."""

    traces: int = 0
    skipped: Counter = field(default_factory=Counter)
    prompts: int = 0
    cells: int = 0
    cells_without_score: int = 0
    cells_without_cost: int = 0
    duplicate_cells: int = 0
    answer_len_unit: str = "none"

    def lines(self) -> list[str]:
        out = [
            f"traces read: {self.traces}",
            f"prompts: {self.prompts}, cells: {self.cells} "
            f"(no score: {self.cells_without_score}, no cost: {self.cells_without_cost})",
        ]
        if self.duplicate_cells:
            out.append(f"duplicate endpoint cells made missing: {self.duplicate_cells}")
        for reason, count in sorted(self.skipped.items()):
            out.append(f"skipped {reason}: {count}")
        return out


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def read_scores_file(path: str | Path) -> dict[str, float]:
    """`trace_id` to score from a `quality_scores score` file; rows without a score are skipped."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise OutcomeError(f"cannot read the scores file {path}: {exc}") from exc
    out: dict[str, float] = {}
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise OutcomeError(f"scores file line {n}: not valid JSON") from None
        if not isinstance(row, dict) or not isinstance(row.get("trace_id"), str):
            raise OutcomeError(f"scores file line {n}: a row needs a string trace_id")
        score = _number(row.get("score"))
        if score is not None:
            out[row["trace_id"]] = score
    return out


def _load(directory: Path, report: TraceImportReport) -> list[dict[str, Any]]:
    if not directory.is_dir():
        raise OutcomeError(f"{directory} is not a directory")
    traces = []
    for path in sorted(directory.glob("*.json")):
        try:
            trace = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report.skipped["unreadable file"] += 1
            continue
        if not isinstance(trace, dict):
            report.skipped["unreadable file"] += 1
            continue
        report.traces += 1
        traces.append(trace)
    return traces


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _cost(block: dict[str, Any], comparison: dict[str, Any]) -> float | None:
    metrics = _dict(comparison.get("metrics"))
    order = (block.get("cost_usd"), metrics.get("cost_usd"))
    if comparison.get("role") != _PRIMARY:
        order = order[::-1]
    for value in order:
        number = _number(value)
        if number is not None:
            return number
    return None


def _score(trace: dict[str, Any], comparison: dict[str, Any], scored: dict[str, float]):
    for value in (_dict(trace.get("reward")).get("score"), comparison.get("score")):
        number = _number(value)
        if number is not None:
            return number
    return scored.get(trace.get("id"))


def _answer_len(trace: dict[str, Any]) -> tuple[float | None, float | None]:
    """(tokens, characters); None where the trace has none."""
    frontier = _dict(trace.get("frontier"))
    tokens = _number(_dict(frontier.get("usage")).get("completion_tokens"))
    chars = _number(frontier.get("output_len"))
    return (tokens if tokens else None), chars


def _router_scores(block: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for step in block.get("path") or []:
        if not isinstance(step, dict) or not isinstance(step.get("router"), str):
            continue
        rate = _number(step.get("win_rate"))
        if rate is not None:
            out.setdefault(step["router"], rate)
    return out


def import_traces(
    traces_dir: str | Path,
    *,
    scores_path: str | Path | None = None,
    created: str | None = None,
) -> tuple[OutcomeSet, TraceImportReport]:
    """Return the outcome set for the comparison traces in `traces_dir`, and a report."""
    report = TraceImportReport()
    scored = read_scores_file(scores_path) if scores_path else {}
    traces = _load(Path(traces_dir), report)

    # comparison id -> endpoint -> [(trace, tokens, chars)]
    groups: dict[str, dict[str, list[tuple[dict[str, Any], float | None, float | None]]]] = {}
    for trace in traces:
        block = _dict(trace.get("routellm"))
        comparison = _dict(block.get("comparison"))
        cid, endpoint = comparison.get("id"), block.get("endpoint")
        if not isinstance(cid, str) or not isinstance(endpoint, str):
            report.skipped["no comparison"] += 1
        elif comparison.get("error") is not None:
            report.skipped["comparison error"] += 1
        elif block.get("cached"):
            report.skipped["cache hit"] += 1
        else:
            tokens, chars = _answer_len(trace)
            groups.setdefault(cid, {}).setdefault(endpoint, []).append((trace, tokens, chars))

    unit_tokens = all(
        tokens is not None
        for by in groups.values()
        for hits in by.values()
        for _, tokens, _ in hits
    )
    prompts: list[Prompt] = []
    for cid in sorted(groups):
        prompt = Prompt(cid)
        for endpoint, hits in sorted(groups[cid].items()):
            if len(hits) > 1:
                report.duplicate_cells += 1
                prompt.cells[endpoint] = Cell()
                continue
            trace, tokens, chars = hits[0]
            block = _dict(trace.get("routellm"))
            comparison = _dict(block.get("comparison"))
            length = tokens if unit_tokens else chars
            prompt.cells[endpoint] = Cell(
                score=_score(trace, comparison, scored),
                cost_usd=_cost(block, comparison),
                answer_len=length,
            )
        for trace, _, _ in (hit for hits in groups[cid].values() for hit in hits):
            block = _dict(trace.get("routellm"))
            text = _dict(trace.get("input")).get("prompt")
            if prompt.messages is None and isinstance(text, str):
                prompt.messages = [{"role": "user", "content": text}]
            if prompt.group is None and isinstance(block.get("area"), str):
                prompt.group = block["area"]
            for router, rate in _router_scores(block).items():
                prompt.scores.setdefault(router, rate)
        prompts.append(prompt)

    for prompt in prompts:
        for cell in prompt.cells.values():
            report.cells += 1
            report.cells_without_score += cell.score is None
            report.cells_without_cost += cell.cost_usd is None
    report.prompts = len(prompts)
    report.answer_len_unit = "tokens" if unit_tokens and prompts else "chars"
    if not prompts:
        raise OutcomeError(f"no comparison traces in {traces_dir}")
    meta = Meta(
        source="traces",
        answer_len_unit=report.answer_len_unit,
        created=created or datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return OutcomeSet(meta, prompts), report
