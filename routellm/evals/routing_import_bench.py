"""Build an outcome set from a local copy of an LLMRouterBench-style results release.

The release is read from a path the user supplies: a `.tar.gz` (streamed,
never extracted) or an extracted directory. Nothing is downloaded. The
data keeps the licences of the benchmarks it was built from; this module
copies no release content except the prompt text of the rows it writes to
the file the user asked for. `ground_truth` and `raw_output` are never read
into the set.

Layout, one JSON file per (dataset, split, model); a dataset may have no
split directory::

    <root>/<dataset>/<split>/<model dir>/<dataset>-<split>-<model>-<stamp>.json
    <root>/<dataset>/<model dir>/<dataset>-<split>-<model>-<stamp>.json

File fields used: `model_name`, `dataset_name`, `split`, `records`. Record
fields used: `origin_query`, `prompt`, `score`, `cost`, `completion_tokens`.
The directory names are not trusted: dataset, split and model come from the
file's `dataset_name`, `split` and `model_name`. A file without a dataset or
model name, or with no record list, is counted as unreadable and left out; a
missing or empty `split` reads as `-`.

Join: prompt id `<dataset>/<split>/<sha256(origin_query)[:16]>`, `-` for a
missing split. `index` is never used. A query that repeats inside one file
gets `#2`, `#3`, ... on its later occurrences, so the n-th copy pairs with the
n-th copy of the same query in the other models' files. Files are joined on
that id alone: a file that is a subset of, or differs from, the others is
kept; the prompts it lacks have no cell for that model (counted as absent),
and prompts only it has are prompts with fewer endpoints. When a model has
several files for one dataset and split, the one with the latest timestamp in
its name is kept.

A null `score` makes a missing cell, a null `cost` too. The report counts
missing and absent cells, and coverage by model, dataset and complete-case
prompts.
"""

import hashlib
import json
import math
import re
import tarfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routellm.evals.outcomes import Cell, Meta, OutcomeError, OutcomeSet, Prompt

__all__ = ["BenchImportReport", "import_bench"]

_STAMP = re.compile(r"(\d{8}[-_T]?\d{6}|\d{14})(?=\.json$)")
_NO_SPLIT = "-"


@dataclass
class _File:
    name: str
    dataset: str
    split: str
    model: str
    stamp: str
    hashes: tuple[str, ...]
    rows: tuple[tuple[float | None, float | None, float | None], ...]


@dataclass
class BenchImportReport:
    """What the import kept and left out."""

    files_read: int = 0
    unreadable: int = 0
    files_used: int = 0
    older_duplicates: list[str] = field(default_factory=list)
    duplicate_queries: int = 0
    prompts: int = 0
    complete_prompts: int = 0
    cells_missing: int = 0
    cells_absent: int = 0
    models: dict[str, int] = field(default_factory=dict)  # model -> prompts with a cell
    datasets: dict[str, int] = field(default_factory=dict)  # dataset -> prompts
    unselected_models: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [
            f"files read: {self.files_read}, used: {self.files_used}, "
            f"unreadable: {self.unreadable}",
            f"prompts: {self.prompts}, complete for every model: {self.complete_prompts}, "
            f"missing cells (null score or cost): {self.cells_missing}, "
            f"absent cells (file lacks the prompt): {self.cells_absent}",
            f"repeated queries (prompts suffixed #n): {self.duplicate_queries}",
        ]
        out += [f"model {m}: {n} prompts" for m, n in sorted(self.models.items())]
        out += [f"dataset {d}: {n} prompts" for d, n in sorted(self.datasets.items())]
        out += [f"older duplicate file ignored: {m}" for m in self.older_duplicates]
        return out


def _members(path: Path) -> Iterator[tuple[str, bytes]]:
    """(name, bytes) of every `.json` file in the tarball or directory, in a stable order."""
    if path.is_dir():
        for item in sorted(p for p in path.rglob("*.json") if p.is_file()):
            yield str(item.relative_to(path)), item.read_bytes()
    elif path.is_file():
        try:
            with tarfile.open(path, "r:*") as tar:
                for member in tar:
                    if member.isfile() and member.name.endswith(".json"):
                        handle = tar.extractfile(member)
                        if handle is not None:
                            yield member.name, handle.read()
        except (tarfile.TarError, OSError, EOFError) as exc:
            raise OutcomeError(f"cannot read {path} as a tarball: {exc}") from exc
    else:
        raise OutcomeError(f"{path} is neither a file nor a directory")


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _hash(query: Any) -> str:
    text = query if isinstance(query, str) else json.dumps(query, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _parse(name: str, raw: bytes, prompts: dict[tuple[str, str, str], str | None]) -> _File | None:
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        return None
    model = data.get("model_name")
    if not isinstance(model, str) or not model:
        return None
    dataset, split = data.get("dataset_name"), data.get("split")
    if not isinstance(dataset, str) or not dataset:
        return None
    if not isinstance(split, str) or not split:
        split = _NO_SPLIT
    hashes, rows = [], []
    for record in data["records"]:
        if not isinstance(record, dict) or "origin_query" not in record:
            return None
        h = _hash(record["origin_query"])
        hashes.append(h)
        score = _num(record.get("score"))
        if score is not None and not 0.0 <= score <= 1.0:
            raise OutcomeError(f"{name}: score {score!r} outside [0, 1]")
        cost = _num(record.get("cost"))
        if cost is not None and cost < 0:
            raise OutcomeError(f"{name}: negative cost {cost!r}")
        rows.append((score, cost, _num(record.get("completion_tokens"))))
        text = record.get("prompt")
        prompts.setdefault((dataset, split, h), text if isinstance(text, str) else None)
    stamp = _STAMP.search(Path(name).name)
    return _File(
        name, dataset, split, model, stamp.group(1) if stamp else Path(name).name,
        tuple(hashes), tuple(rows),
    )  # fmt: skip


def _ids(dataset: str, split: str, hashes: tuple[str, ...]) -> list[str]:
    seen: Counter = Counter()
    out = []
    for h in hashes:
        seen[h] += 1
        base = f"{dataset}/{split}/{h}"
        out.append(base if seen[h] == 1 else f"{base}#{seen[h]}")
    return out


def _csv(text: str | None) -> set[str] | None:
    if text is None:
        return None
    return {part.strip() for part in text.split(",") if part.strip()} or None


def import_bench(
    path: str | Path,
    *,
    models: str | None = None,
    datasets: str | None = None,
    created: str | None = None,
) -> tuple[OutcomeSet, BenchImportReport]:
    """Return the outcome set for the release at `path`, and a coverage report."""
    want_models, want_sets = _csv(models), _csv(datasets)
    report = BenchImportReport()
    texts: dict[tuple[str, str, str], str | None] = {}
    latest: dict[tuple[str, str, str], _File] = {}
    skipped_models: set[str] = set()
    for name, raw in _members(Path(path)):
        file = _parse(name, raw, texts)
        if file is None:
            report.unreadable += 1
            continue
        report.files_read += 1
        if want_models is not None and file.model not in want_models:
            skipped_models.add(file.model)
            continue
        if want_sets is not None and file.dataset not in want_sets:
            continue
        key = (file.dataset, file.split, file.model)
        old = latest.get(key)
        if old is None or file.stamp > old.stamp:
            if old is not None:
                report.older_duplicates.append(old.name)
            latest[key] = file
        else:
            report.older_duplicates.append(file.name)
    report.unselected_models = sorted(skipped_models)

    by_split: dict[tuple[str, str], list[_File]] = {}
    for file in latest.values():
        by_split.setdefault((file.dataset, file.split), []).append(file)

    prompts: list[Prompt] = []
    for (dataset, split), group in sorted(by_split.items()):
        files = sorted(group, key=lambda f: (-len(f.hashes), f.model))
        report.files_used += len(files)
        merged: dict[str, dict[str, tuple]] = {}
        for f in files:
            for pid, row in zip(_ids(dataset, split, f.hashes), f.rows, strict=True):
                merged.setdefault(pid, {})[f.model] = row
        models_here = {f.model for f in files}
        report.duplicate_queries += sum("#" in pid for pid in merged)
        hash_of = {
            pid: h
            for f in files
            for pid, h in zip(_ids(dataset, split, f.hashes), f.hashes, strict=True)
        }
        for pid, cells in merged.items():
            text = texts.get((dataset, split, hash_of[pid]))
            prompt = Prompt(
                pid,
                messages=[{"role": "user", "content": text}] if text is not None else None,
                group=dataset,
            )
            for model in sorted(cells):
                score, cost, tokens = cells[model]
                prompt.cells[model] = Cell(score, cost, tokens)
            report.cells_absent += len(models_here - set(cells))
            prompts.append(prompt)

    if not prompts:
        raise OutcomeError("no usable results in the release for the selected models and datasets")
    names = sorted({m for p in prompts for m in p.cells})
    for prompt in prompts:
        report.datasets[prompt.group] = report.datasets.get(prompt.group, 0) + 1
        for model, cell in prompt.cells.items():
            report.models[model] = report.models.get(model, 0) + 1
            report.cells_missing += not cell.complete
        report.complete_prompts += all(
            m in prompt.cells and prompt.cells[m].complete for m in names
        )
    report.prompts = len(prompts)
    meta = Meta(
        source="bench",
        answer_len_unit="tokens",
        created=created or datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return OutcomeSet(meta, prompts), report
