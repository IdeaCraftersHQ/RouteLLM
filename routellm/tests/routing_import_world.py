"""Fixtures for the outcome-set importers.

Traces are written by the real `QualityManager.record_trace`, so their shape
is the recorded one. The benchmark release is a synthetic tarball (or
directory) in the layout of the real one; every name and number in it is made
up.

Release content, per dataset/split (query -> score by model; `-` is a null):

alpha/test        q1 q2 q3 q4      big 1 1 0 1, mid 1 0 - 1, small 0 0 0 1,
                                   openrouter 1 1 1 0; `odd` has other queries
                                   (left out). `small` sits in a dir named
                                   `renamed-dir`; `big` has an older file too.
arenahard_coding  (no split dir)   big 1 0, mid 0 0; file `split` absent
beta/v1           qa qb qa         big 1 0 1, mid 1 1 0 (qa repeats)
gamma/test        g1 / h1          big and mid on different queries (no majority)
"""

import io
import json
import tarfile
from pathlib import Path

from routellm.quality import FineTuneConfig, QualityManager

# --- traces -----------------------------------------------------------------------------


def response(text: str = "answer", completion: int | None = 4) -> dict:
    out: dict = {"choices": [{"message": {"role": "assistant", "content": text}}]}
    if completion is not None:
        out["usage"] = {"prompt_tokens": 3, "completion_tokens": completion, "total_tokens": 7}
    return out


def manager(directory: Path, *, capture: bool) -> QualityManager:
    config = FineTuneConfig(enabled=True, trace_dir=str(directory), capture_content=capture)
    return QualityManager(fine_tune_config=config)


def comparison(cid, role, *, cost=0.01, score=None, error=None) -> dict:
    metrics = {"latency_ms": 5, "completion_tokens": 4, "cost_usd": cost}
    return {
        "id": cid,
        "role": role,
        "trigger": "replay",
        "experiment": None,
        "error": error,
        "metrics": metrics,
        "score": score,
    }


def candidate(qm, prompt, cid, endpoint, *, cost, score, **extra) -> None:
    """One compare-replay call; `score` reaches `reward.score` as a judge's does."""
    qm.record_trace(
        prompt,
        endpoint,
        extra.pop("response", response(f"{endpoint} says")),
        None,
        path=[],
        endpoint=endpoint,
        session_id=cid,
        comparison=comparison(cid, "candidate", cost=cost, score=score, **extra.pop("cmp", {})),
        score=score,
        **extra,
    )


def primary(qm, prompt, cid, endpoint, *, cost, win_rate=None, area=None) -> None:
    """The primary of a shadow comparison: priced in `routellm.cost_usd`, never judged."""
    path = [{"tier": "default", "router": "mf", "win_rate": win_rate, "picked": endpoint}]
    qm.record_trace(
        prompt,
        endpoint,
        response(f"{endpoint} says"),
        None,
        path=path if win_rate is not None else [],
        endpoint=endpoint,
        session_id=cid,
        area=area,
        comparison={"id": cid, "role": "primary"},
        cost_usd=cost,
    )


def shadow(qm, prompt, cid, endpoint, *, cost, score, win_rate=None, **extra) -> None:
    path = [{"tier": "default", "router": "mf", "win_rate": win_rate}]
    qm.record_trace(
        prompt,
        endpoint,
        response(f"{endpoint} says"),
        None,
        path=path if win_rate is not None else [],
        endpoint=endpoint,
        session_id=cid,
        comparison=comparison(cid, "shadow", cost=cost, score=score),
        score=score,
        **extra,
    )


def replay_dir(directory: Path, *, judged: bool = True, capture: bool = True) -> Path:
    """Compare replay of c1 and c2 on big, mid, small; c2's `small` timed out.

    Judged scores: c1 big .9 mid .6 small .2; c2 big .8 mid .5. Costs are
    big .10, mid .02, small .004 on both prompts.
    """
    qm = manager(directory, capture=capture)
    judge = {
        "c1": {"big": 0.9, "mid": 0.6, "small": 0.2},
        "c2": {"big": 0.8, "mid": 0.5},
    }
    costs = {"big": 0.10, "mid": 0.02, "small": 0.004}
    for cid, text in (("c1", "first question"), ("c2", "second question")):
        for endpoint, cost in costs.items():
            if cid == "c2" and endpoint == "small":
                candidate(qm, text, cid, endpoint, cost=0.0, score=None, cmp={"error": "timeout"})
            else:
                score = judge[cid][endpoint] if judged else None
                candidate(qm, text, cid, endpoint, cost=cost, score=score)
    return directory


def shadow_dir(directory: Path) -> Path:
    """Shadow comparison of s1 and s2: primary `big`, shadow `mid`, no capture.

    The primary has a cost and no score. `mid` is judged on s1 (.5) only.
    Router `mf` scored .7 and .3.
    """
    qm = manager(directory, capture=False)
    primary(qm, "one", "s1", "big", cost=0.10, win_rate=0.7, area="code")
    shadow(qm, "one", "s1", "mid", cost=0.02, score=0.5, win_rate=0.7)
    primary(qm, "two", "s2", "big", cost=0.12, win_rate=0.3)
    shadow(qm, "two", "s2", "mid", cost=0.03, score=None, win_rate=0.3)
    return directory


def traces_of(directory: Path) -> dict[tuple[str, str], dict]:
    """(comparison id, endpoint) -> the trace as written."""
    out = {}
    for path in directory.glob("*.json"):
        trace = json.loads(path.read_text())
        block = trace["routellm"]
        out[(block["comparison"]["id"], block["endpoint"])] = trace
    return out


def rewrite(directory: Path, cid: str, endpoint: str, edit) -> None:
    for path in directory.glob("*.json"):
        trace = json.loads(path.read_text())
        block = trace["routellm"]
        if block["comparison"]["id"] == cid and block["endpoint"] == endpoint:
            edit(trace)
            path.write_text(json.dumps(trace))


# --- benchmark release ------------------------------------------------------------------


def record(query, score, cost, tokens=10) -> dict:
    return {
        "index": 0,
        "origin_query": query,
        "prompt": f"templated: {query}",
        "prompt_tokens": 5,
        "completion_tokens": tokens,
        "cost": cost,
        "score": score,
        "prediction": "p",
        "ground_truth": "SECRET-TRUTH",
        "raw_output": "SECRET-OUTPUT",
    }


def result(model, dataset, split, rows) -> dict:
    out = {
        "performance": 0.5,
        "model_name": model,
        "dataset_name": dataset,
        "records": [record(*row) for row in rows],
    }
    if split is not None:
        out["split"] = split
    return out


def rows(queries, scores, cost):
    return [(q, s, cost) for q, s in zip(queries, scores, strict=True)]


ALPHA = ["q1", "q2", "q3", "q4"]

#: relative path -> file content
RELEASE: dict[str, dict] = {
    "bench-release/alpha/test/big/alpha-test-big-20250201_000000.json": result(
        "big", "alpha", "test", rows(ALPHA, [1, 1, 0, 1], 0.10)
    ),
    "bench-release/alpha/test/big/alpha-test-big-20250101_000000.json": result(
        "big", "alpha", "test", rows(ALPHA, [0, 0, 0, 0], 9.0)
    ),
    "bench-release/alpha/test/mid/alpha-test-mid-20250201_000000.json": result(
        "mid", "alpha", "test", rows(ALPHA, [1, 0, None, 1], 0.02)
    ),
    "bench-release/alpha/test/renamed-dir/alpha-test-small-20250201_000000.json": result(
        "small", "alpha", "test", rows(ALPHA, [0, 0, 0, 1], 0.004)
    ),
    "bench-release/alpha/test/openrouter/alpha-test-openrouter-20250201_000000.json": result(
        "openrouter", "alpha", "test", rows(ALPHA, [1, 1, 1, 0], 0.05)
    ),
    "bench-release/alpha/test/odd/alpha-test-odd-20250201_000000.json": result(
        "odd", "alpha", "test", rows(["x1", "x2", "x3", "x4"], [1, 1, 1, 1], 0.01)
    ),
    "bench-release/arenahard_coding/big/arenahard_coding-big-20250201_000000.json": result(
        "big", "arenahard_coding", None, rows(["c1", "c2"], [1, 0], 0.10)
    ),
    "bench-release/arenahard_coding/mid/arenahard_coding-mid-20250201_000000.json": result(
        "mid", "arenahard_coding", None, rows(["c1", "c2"], [0, 0], 0.02)
    ),
    "bench-release/beta/v1/big/beta-v1-big-20250201_000000.json": result(
        "big", "beta", "v1", rows(["qa", "qb", "qa"], [1, 0, 1], 0.10)
    ),
    "bench-release/beta/v1/mid/beta-v1-mid-20250201_000000.json": result(
        "mid", "beta", "v1", rows(["qa", "qb", "qa"], [1, 1, 0], 0.02)
    ),
    "bench-release/gamma/test/big/gamma-test-big-20250201_000000.json": result(
        "big", "gamma", "test", rows(["g1"], [1], 0.10)
    ),
    "bench-release/gamma/test/mid/gamma-test-mid-20250201_000000.json": result(
        "mid", "gamma", "test", rows(["h1"], [1], 0.02)
    ),
}


def write_release_dir(root: Path, files: dict[str, dict] | None = None) -> Path:
    for name, content in (RELEASE if files is None else files).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")
    return root


def write_release_tar(path: Path, files: dict[str, dict] | None = None) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, content in (RELEASE if files is None else files).items():
            data = json.dumps(content).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path
