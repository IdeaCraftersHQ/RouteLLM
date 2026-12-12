"""Goodman-Kruskal gamma, and the two rank correlations a routing report prints.

`gamma = (C - D) / (C + D)` over prompt pairs, C concordant, D
discordant, pairs tied in either variable ignored. Counts are exact and
come from a contingency table of the ranks, not from sampling or from
a pairwise loop.

- Difficulty against chosen ability: difficulty is the number of pool
  endpoints scoring below `pass_threshold` on the prompt (gamma is
  unchanged by dividing by the pool size); ability is that of the
  endpoint the routing chose. Positive: harder prompts go to stronger
  endpoints. The default ability is the endpoint's mean score on S, which
  shares its scores with difficulty; a supplied mapping avoids that.
- Answer length against chosen cost: length is the mean `answer_len` over
  the pool, needing every pool cell to carry one; cost is the chosen
  endpoint's mean cost on S, so length-driven cost differences drop out.
  Negative: long answers go to cheap endpoints.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from routellm.evals.routing_set import ScoredSet, mean

__all__ = ["Gamma", "difficulty_gamma", "goodman_kruskal", "length_gamma"]


@dataclass(frozen=True)
class Gamma:
    """A gamma with the counts behind it; `gamma` is None when C + D is 0."""

    gamma: float | None
    concordant: int
    discordant: int
    ties: int  # pairs tied in either variable
    n: int
    note: dict[str, Any]  # source or exclusion counts

    def as_json(self) -> dict[str, Any]:
        return {
            "gamma": self.gamma,
            "concordant": self.concordant,
            "discordant": self.discordant,
            "ties": self.ties,
            "n": self.n,
            **self.note,
        }


def _counts(x: np.ndarray, y: np.ndarray) -> tuple[int, int]:
    xr = np.unique(x, return_inverse=True)[1].ravel()
    yr = np.unique(y, return_inverse=True)[1].ravel()
    table = np.zeros((xr.max() + 1, yr.max() + 1), dtype=np.int64)
    np.add.at(table, (xr, yr), 1)
    # Suffix sums: cells with a larger x and a larger y (both_up), or a larger x
    # and a smaller y (x_up_y_down); a cell's rows/columns past its own are
    # what `greater` and `lesser` read.
    both_up = np.cumsum(np.cumsum(table[::-1, ::-1], axis=0), axis=1)[::-1, ::-1]
    x_up_y_down = np.cumsum(np.cumsum(table[::-1, :], axis=0)[::-1, :], axis=1)
    greater = np.zeros_like(table)
    greater[:-1, :-1] = both_up[1:, 1:]
    lesser = np.zeros_like(table)
    lesser[:-1, 1:] = x_up_y_down[1:, :-1]
    return int((table * greater).sum()), int((table * lesser).sum())


def goodman_kruskal(x: np.ndarray, y: np.ndarray, note: Mapping[str, Any] | None = None) -> Gamma:
    """Return the gamma of two equal-length variables with its pair counts."""
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    if n == 0:
        return Gamma(None, 0, 0, 0, 0, dict(note or {}))
    concordant, discordant = _counts(x, y)
    total = concordant + discordant
    return Gamma(
        gamma=(concordant - discordant) / total if total else None,
        concordant=concordant,
        discordant=discordant,
        ties=n * (n - 1) // 2 - total,
        n=n,
        note=dict(note or {}),
    )


def difficulty_gamma(
    s: ScoredSet,
    pass_threshold: float = 0.5,
    ability: Mapping[str, float] | None = None,
    source: str = "supplied",
) -> Gamma:
    """Gamma of difficulty against the ability of the chosen endpoint.

    `source` names where a supplied `ability` came from, for the report.
    """
    if ability is None:
        by_endpoint = {e: mean(s.score[:, j]) for j, e in enumerate(s.pool)}
        source = "measured"
    else:
        missing = sorted(set(s.choices) - set(ability))
        if missing:
            raise ValueError(f"ability has no value for chosen endpoint(s) {missing}")
        by_endpoint = dict(ability)
    difficulty = (s.score < pass_threshold).sum(axis=1)
    chosen = np.array([by_endpoint[c] for c in s.choices], dtype=float)
    return goodman_kruskal(difficulty, chosen, {"ability_source": source})


def length_gamma(s: ScoredSet) -> Gamma:
    """Gamma of mean answer length against the chosen endpoint's mean cost."""
    has_length = ~np.isnan(s.answer_len).any(axis=1)
    excluded = int((~has_length).sum())
    endpoint_cost = np.array([mean(s.cost[:, j]) for j in range(len(s.pool))])
    chosen_cost = endpoint_cost[s.choice_index][has_length]
    length = np.array([math.fsum(row.tolist()) for row in s.answer_len[has_length]])
    return goodman_kruskal(length, chosen_cost, {"excluded": excluded})
