"""The scored set S: prompts with a complete outcome row for a decision vector.

A decision vector maps each prompt id to the endpoint a routing chose.
A prompt is in S when the chosen endpoint and every endpoint of the pool
have a complete cell (score and cost recorded). Every figure is computed
on the same S. A prompt outside S is counted under one reason, tested in
this order:

- `no_router_score`: no decision exists because a router had no score for
  the prompt; the caller names these prompts (`pre_excluded`) and they
  have no entry in `decisions`. Counted only when `pre_excluded` is given;
- `choice_not_in_outcomes`: the chosen endpoint has no cell on any prompt;
- `choice_no_cell`: the chosen endpoint has no usable cell on this prompt;
- `incomplete_pool`: the choice has a cell but another pool endpoint does not.

A choice outside the pool but present in the file is a caller error: the
pool is the endpoints the routing can reach.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from routellm.evals.outcomes import OutcomeSet, Prompt

__all__ = ["REASONS", "ScoredSet", "build_scored_set", "mean"]

REASONS = (
    "no_router_score",
    "choice_not_in_outcomes",
    "choice_no_cell",
    "incomplete_pool",
)


def mean(values: Sequence[float] | np.ndarray) -> float:
    """Correctly rounded sum over the count, so equal multisets give equal means."""
    return math.fsum(np.asarray(values, dtype=float).tolist()) / len(values)


@dataclass(frozen=True)
class ScoredSet:
    """Arrays over the n scored prompts; columns follow `pool`."""

    pool: tuple[str, ...]
    prompt_ids: tuple[str, ...]
    choices: tuple[str, ...]
    choice_index: np.ndarray  # (n,) column of the chosen endpoint
    score: np.ndarray  # (n, E)
    cost: np.ndarray  # (n, E) dollars per request
    answer_len: np.ndarray  # (n, E), NaN where not recorded
    n_total: int
    excluded: Mapping[str, int]
    ignored_endpoints: tuple[str, ...]

    @property
    def n(self) -> int:
        return len(self.prompt_ids)

    @property
    def routing_score(self) -> np.ndarray:
        return self.score[np.arange(self.n), self.choice_index]

    @property
    def routing_cost(self) -> np.ndarray:
        return self.cost[np.arange(self.n), self.choice_index]

    def take(self, rows: np.ndarray) -> "ScoredSet":
        """The scored prompts at positions `rows`, in that order; coverage fields carry over."""
        picked = [int(i) for i in rows]
        return replace(
            self,
            prompt_ids=tuple(self.prompt_ids[i] for i in picked),
            choices=tuple(self.choices[i] for i in picked),
            choice_index=self.choice_index[picked],
            score=self.score[picked],
            cost=self.cost[picked],
            answer_len=self.answer_len[picked],
        )

    def coverage_json(self) -> dict[str, Any]:
        """`coverage{n, scored, excluded{reason: count}}` plus the ignored endpoints."""
        return {
            "n": self.n_total,
            "scored": self.n,
            "excluded": {r: int(self.excluded[r]) for r in REASONS if r in self.excluded},
            "ignored_endpoints": list(self.ignored_endpoints),
        }


def _complete(prompt: Prompt, endpoint: str) -> bool:
    cell = prompt.cells.get(endpoint)
    return cell is not None and cell.complete


def build_scored_set(
    outcomes: OutcomeSet,
    decisions: Mapping[str, str],
    pool: Sequence[str],
    pre_excluded: Collection[str] | None = None,
) -> ScoredSet:
    """Return S for `decisions` over `pool`, with the exclusions counted.

    `decisions` must name every prompt id of `outcomes` except the ones in
    `pre_excluded`, and no other. `pre_excluded` (None: not used) lists
    the prompts that have no decision; they are counted first, as
    `no_router_score`, and the count then appears in `excluded`.
    """
    pool = tuple(dict.fromkeys(pool))
    if not pool:
        raise ValueError("the pool is empty")
    ids = [p.prompt_id for p in outcomes.prompts]
    skipped = set(pre_excluded or ())
    if skipped - set(ids) or skipped & set(decisions):
        raise ValueError("pre-excluded prompts must be prompts of the set with no decision")
    unmatched = sorted(set(ids) - set(decisions) - skipped)
    unknown = sorted(set(decisions) - set(ids))
    if unmatched or unknown:
        raise ValueError(
            f"decisions do not match the prompts: {len(unmatched)} prompt(s) without a "
            f"decision, {len(unknown)} decision(s) for an unknown prompt"
        )
    in_file = set(outcomes.endpoints)
    column = {endpoint: j for j, endpoint in enumerate(pool)}
    excluded = dict.fromkeys(REASONS if pre_excluded is not None else REASONS[1:], 0)
    kept: list[tuple[Prompt, str]] = []
    for prompt in outcomes.prompts:
        if prompt.prompt_id in skipped:
            excluded["no_router_score"] += 1
            continue
        choice = decisions[prompt.prompt_id]
        if choice not in in_file:
            excluded["choice_not_in_outcomes"] += 1
        elif choice not in column:
            raise ValueError(
                f"decision for {prompt.prompt_id!r} names {choice!r}, outside the pool"
            )
        elif not _complete(prompt, choice):
            excluded["choice_no_cell"] += 1
        elif not all(_complete(prompt, endpoint) for endpoint in pool):
            excluded["incomplete_pool"] += 1
        else:
            kept.append((prompt, choice))
    shape = (len(kept), len(pool))
    score, cost = np.empty(shape), np.empty(shape)
    answer_len = np.full(shape, np.nan)
    for i, (prompt, _) in enumerate(kept):
        for endpoint, j in column.items():
            cell = prompt.cells[endpoint]
            score[i, j], cost[i, j] = cell.score, cell.cost_usd
            if cell.answer_len is not None:
                answer_len[i, j] = cell.answer_len
    return ScoredSet(
        pool=pool,
        prompt_ids=tuple(p.prompt_id for p, _ in kept),
        choices=tuple(c for _, c in kept),
        choice_index=np.array([column[c] for _, c in kept], dtype=int),
        score=score,
        cost=cost,
        answer_len=answer_len,
        n_total=len(ids),
        excluded=excluded,
        ignored_endpoints=outcomes.ignored_endpoints(pool),
    )
