"""Matched-outcome sets: what each endpoint scored and cost on the same prompts.

One JSONL file, UTF-8. Line 1 is a meta record, every later line is one
prompt::

    {"kind":"meta","schema":1,"source":"traces","cost_unit":"usd_per_request",
     "score_range":[0,1],"answer_len_unit":"tokens","created":"2026-01-01T00:00:00Z"}
    {"kind":"prompt","prompt_id":"p1","messages":[{"role":"user","content":"..."}],
     "group":"g1","scores":{"mf":0.2},
     "cells":{"big":{"score":1.0,"cost_usd":0.1,"answer_len":20}}}

A cell exists only when the call completed. A cell whose `score` or
`cost_usd` is null or absent is a MISSING cell: the endpoint has no
usable outcome for that prompt. A free endpoint carries `cost_usd: 0`,
never null. Costs are dollars per request; no other unit is read.

`prompt_id` is the join key; text never is. A `prompt` string is read as
one user message. Endpoints a caller does not ask for stay in the set and
are listed by `OutcomeSet.ignored_endpoints`.

The loader refuses, with one `OutcomeError` message naming the line: a
duplicate `prompt_id`, an unknown `schema`, a non-finite number, a score
outside `score_range`, a negative cost, and a file with no prompt.
"""

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "SCHEMA",
    "Cell",
    "Meta",
    "OutcomeError",
    "OutcomeSet",
    "Prompt",
    "dumps",
    "parse_outcomes",
    "read_outcomes",
    "write_outcomes",
]

#: The only `schema` value this module reads and writes.
SCHEMA = 1


class OutcomeError(ValueError):
    """An outcome file that cannot be read, or a set that cannot be written."""


@dataclass(frozen=True)
class Cell:
    """One endpoint's result on one prompt. None means not recorded."""

    score: float | None = None
    cost_usd: float | None = None
    answer_len: float | None = None

    @property
    def complete(self) -> bool:
        """True when both the score and the cost are recorded."""
        return self.score is not None and self.cost_usd is not None


@dataclass(frozen=True)
class Meta:
    """The first line of the file."""

    schema: int = SCHEMA
    source: str | None = None
    cost_unit: str = "usd_per_request"
    score_range: tuple[float, float] = (0.0, 1.0)
    answer_len_unit: str = "none"
    created: str | None = None


@dataclass
class Prompt:
    """One prompt row: what it was, and each endpoint's cell on it."""

    prompt_id: str
    messages: list[dict[str, Any]] | None = None
    group: str | None = None
    scores: dict[str, float] = field(default_factory=dict)
    cells: dict[str, Cell] = field(default_factory=dict)


@dataclass
class OutcomeSet:
    """A loaded file: its meta record and its prompts, in file order."""

    meta: Meta
    prompts: list[Prompt]

    @property
    def endpoints(self) -> tuple[str, ...]:
        """Every endpoint with a cell on any prompt, sorted."""
        return tuple(sorted({e for p in self.prompts for e in p.cells}))

    def ignored_endpoints(self, pool: Iterable[str]) -> tuple[str, ...]:
        """Endpoints in the file that `pool` does not name, sorted."""
        return tuple(sorted(set(self.endpoints) - set(pool)))


class _NonFinite(Exception):
    """json.loads met NaN or an infinity literal."""


def _refuse_constant(name: str) -> Any:
    raise _NonFinite(name)


def _fail(line_no: int, message: str) -> OutcomeError:
    return OutcomeError(f"line {line_no}: {message}")


def _number(value: Any, line_no: int, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _fail(line_no, f"{what} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise _fail(line_no, f"{what} is not finite")
    return value


def _optional(value: Any, line_no: int, what: str, lo: float | None, hi: float | None):
    if value is None:
        return None
    number = _number(value, line_no, what)
    if lo is not None and number < lo:
        raise _fail(line_no, f"{what} {number!r} is below {lo!r}")
    if hi is not None and number > hi:
        raise _fail(line_no, f"{what} {number!r} is above {hi!r}")
    return number


def _decode(text: str, line_no: int) -> dict[str, Any]:
    try:
        record = json.loads(text, parse_constant=_refuse_constant)
    except _NonFinite as exc:
        raise _fail(line_no, f"non-finite number {exc.args[0]}") from None
    except ValueError as exc:
        raise _fail(line_no, f"not valid JSON ({exc})") from None
    if not isinstance(record, dict):
        raise _fail(line_no, "a record must be a JSON object")
    return record


def _meta(record: dict[str, Any], line_no: int) -> Meta:
    if record.get("kind") != "meta":
        raise _fail(line_no, 'the first line must be the meta record (kind "meta")')
    schema = record.get("schema")
    if type(schema) is not int or schema != SCHEMA:
        raise _fail(line_no, f"unknown schema {schema!r}, this reader takes {SCHEMA}")
    raw_range = record.get("score_range", [0, 1])
    if not isinstance(raw_range, list) or len(raw_range) != 2:
        raise _fail(line_no, "score_range must be [low, high]")
    low = _number(raw_range[0], line_no, "score_range low")
    high = _number(raw_range[1], line_no, "score_range high")
    if not low < high:
        raise _fail(line_no, f"score_range {raw_range!r} is not low < high")
    return Meta(
        schema=schema,
        source=record.get("source"),
        cost_unit=record.get("cost_unit", "usd_per_request"),
        score_range=(low, high),
        answer_len_unit=record.get("answer_len_unit", "none"),
        created=record.get("created"),
    )


def _cell(raw: Any, meta: Meta, line_no: int, endpoint: str) -> Cell:
    if raw is None:
        return Cell()
    if not isinstance(raw, dict):
        raise _fail(line_no, f"cell {endpoint!r} must be an object or null")
    low, high = meta.score_range
    where = f"cell {endpoint!r}"
    return Cell(
        score=_optional(raw.get("score"), line_no, f"{where} score", low, high),
        cost_usd=_optional(raw.get("cost_usd"), line_no, f"{where} cost_usd", 0.0, None),
        answer_len=_optional(raw.get("answer_len"), line_no, f"{where} answer_len", 0.0, None),
    )


def _messages(record: dict[str, Any], line_no: int) -> list[dict[str, Any]] | None:
    messages, text = record.get("messages"), record.get("prompt")
    if messages is not None and text is not None:
        raise _fail(line_no, "give messages or prompt, not both")
    if text is not None:
        if not isinstance(text, str):
            raise _fail(line_no, "prompt must be a string")
        return [{"role": "user", "content": text}]
    if messages is None:
        return None
    ok = isinstance(messages, list) and all(
        isinstance(m, dict) and isinstance(m.get("role"), str) for m in messages
    )
    if not ok:
        raise _fail(line_no, "messages must be a list of objects with a string role")
    return messages


def _prompt(record: dict[str, Any], meta: Meta, line_no: int) -> Prompt:
    if record.get("kind") != "prompt":
        kind = record.get("kind")
        raise _fail(line_no, f'expected a prompt record (kind "prompt"), got {kind!r}')
    prompt_id = record.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id:
        raise _fail(line_no, "prompt_id must be a non-empty string")
    group = record.get("group")
    if group is not None and not isinstance(group, str):
        raise _fail(line_no, "group must be a string")
    raw_scores = record.get("scores") or {}
    raw_cells = record.get("cells") or {}
    if not isinstance(raw_scores, dict) or not isinstance(raw_cells, dict):
        raise _fail(line_no, "scores and cells must be objects")
    return Prompt(
        prompt_id=prompt_id,
        messages=_messages(record, line_no),
        group=group,
        scores={k: _number(v, line_no, f"scores[{k!r}]") for k, v in raw_scores.items()},
        cells={k: _cell(v, meta, line_no, k) for k, v in raw_cells.items()},
    )


def parse_outcomes(text: str) -> OutcomeSet:
    """Return the set in `text`, or raise `OutcomeError` naming the first problem."""
    lines = [(n, s) for n, s in enumerate(text.splitlines(), start=1) if s.strip()]
    if not lines:
        raise OutcomeError("the file is empty")
    meta = _meta(_decode(lines[0][1], lines[0][0]), lines[0][0])
    prompts: list[Prompt] = []
    seen: dict[str, int] = {}
    for line_no, raw in lines[1:]:
        prompt = _prompt(_decode(raw, line_no), meta, line_no)
        if prompt.prompt_id in seen:
            first = seen[prompt.prompt_id]
            raise _fail(
                line_no, f"duplicate prompt_id {prompt.prompt_id!r} (first on line {first})"
            )
        seen[prompt.prompt_id] = line_no
        prompts.append(prompt)
    if not prompts:
        raise OutcomeError("the file has a meta line but no prompt")
    return OutcomeSet(meta=meta, prompts=prompts)


def read_outcomes(path: str | Path) -> OutcomeSet:
    """Load the outcome file at `path`."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise OutcomeError(f"cannot read {path}: {exc}") from exc
    return parse_outcomes(text)


def _cell_record(cell: Cell) -> dict[str, Any]:
    record: dict[str, Any] = {"score": cell.score, "cost_usd": cell.cost_usd}
    if cell.answer_len is not None:
        record["answer_len"] = cell.answer_len
    return record


def _prompt_record(prompt: Prompt) -> dict[str, Any]:
    record: dict[str, Any] = {"kind": "prompt", "prompt_id": prompt.prompt_id}
    if prompt.messages is not None:
        record["messages"] = prompt.messages
    if prompt.group is not None:
        record["group"] = prompt.group
    if prompt.scores:
        record["scores"] = prompt.scores
    record["cells"] = {e: _cell_record(c) for e, c in prompt.cells.items()}
    return record


def _meta_record(meta: Meta) -> Mapping[str, Any]:
    return {
        "kind": "meta",
        "schema": meta.schema,
        "source": meta.source,
        "cost_unit": meta.cost_unit,
        "score_range": list(meta.score_range),
        "answer_len_unit": meta.answer_len_unit,
        "created": meta.created,
    }


def dumps(outcomes: OutcomeSet) -> str:
    """Return the file text for `outcomes`, checked by reading it back."""
    records = [_meta_record(outcomes.meta), *map(_prompt_record, outcomes.prompts)]
    try:
        lines = (json.dumps(r, allow_nan=False, ensure_ascii=False) for r in records)
        text = "".join(f"{line}\n" for line in lines)
    except ValueError as exc:
        raise OutcomeError(f"cannot write a non-finite number ({exc})") from exc
    parse_outcomes(text)
    return text


def write_outcomes(path: str | Path, outcomes: OutcomeSet) -> None:
    """Write `outcomes` to `path`; a set the reader would refuse is refused here."""
    text = dumps(outcomes)
    try:
        Path(path).write_text(text, encoding="utf-8")
    except OSError as exc:
        raise OutcomeError(f"cannot write {path}: {exc}") from exc
