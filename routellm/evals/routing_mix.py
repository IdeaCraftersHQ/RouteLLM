"""Cost-matched random mix of two endpoints, and the paired Wald interval.

The baseline for a routing that spends `cost_pi` per request: send a
share `w` of requests to the costlier endpoint i and the rest to the
cheaper endpoint k, with `w` chosen so the mix costs exactly `cost_pi`.

- Candidate pairs: ordered (i, k) with `cost_k < cost_i` and
  `cost_k <= cost_pi <= cost_i`, costs being per-endpoint means on S.
- `w = (cost_pi - cost_k) / (cost_i - cost_k)`; mix score
  `w acc_i + (1 - w) acc_k`.
- The pair with the highest mix score wins; ties go to the smaller cost
  gap, then to the names (costlier, then cheaper). A forced pair skips
  the search.
- Per prompt `d_p = s[p, pi(p)] - (w s[p, i] + (1 - w) s[p, k])`, the
  expectation of the mix, so no draw noise. `delta` is the mean, `sd` the
  sample deviation (ddof 1), the interval `delta +/- Z sd / sqrt(n)`.
  With n < 2 there is no interval; with sd 0 it collapses to delta.
- `mix_saving`: the mix reaches the routing's score at cost
  `cost_mix`, on the pair's line; `mix_saving = cost_mix - cost_pi`
  (positive: the routing is cheaper than a mix of equal score). Null when
  the routing's score lies outside the pair's scores.

No candidate pair gives `unmatched` as a reason and nulls elsewhere.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from routellm.evals.routing_set import mean

__all__ = ["Mix", "Z", "cost_matched_mix", "paired_wald"]

#: The normal quantile the paired Wald interval uses.
Z = 1.959964


@dataclass(frozen=True)
class Mix:
    """The mix baseline, or the reason there is none."""

    pair: tuple[str, str] | None  # (costlier, cheaper)
    w: float | None  # share of requests to the costlier endpoint
    score: float | None
    delta: float | None
    sd: float | None
    ci: tuple[float, float] | None
    mix_saving: float | None
    unmatched: str | None

    def as_json(self) -> dict[str, Any]:
        return {
            "pair": list(self.pair) if self.pair else None,
            "w": self.w,
            "score": self.score,
            "delta": self.delta,
            "sd": self.sd,
            "ci": list(self.ci) if self.ci else None,
            "mix_saving": self.mix_saving,
            "unmatched": self.unmatched,
        }


def paired_wald(d: np.ndarray) -> tuple[float, float | None, tuple[float, float] | None]:
    """Mean, sample sd (ddof 1) and `mean +/- Z sd / sqrt(n)` of paired differences.

    With n < 2 there is no sd and no interval; with sd 0 the interval is the mean.
    """
    delta = mean(d)
    if len(d) < 2:
        return delta, None, None
    sd = math.sqrt(math.fsum(((d - delta) ** 2).tolist()) / (len(d) - 1))
    half = Z * sd / math.sqrt(len(d))
    return delta, sd, (delta - half, delta + half)


def _unmatched(reason: str) -> Mix:
    return Mix(None, None, None, None, None, None, None, reason)


def _unmatched_reason(costs: Sequence[float], cost_pi: float) -> str:
    if len(costs) < 2:
        return "one endpoint"
    if min(costs) == max(costs):
        return "equal costs"
    if cost_pi < min(costs):
        return "routing cheaper than every endpoint"
    return "routing dearer than every endpoint"


def _forced(pool: Sequence[str], costs: Sequence[float], pair: Sequence[str]):
    if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= set(pool):
        raise ValueError(f"the mix pair must be two distinct pool endpoints, got {tuple(pair)!r}")
    a, b = pool.index(pair[0]), pool.index(pair[1])
    return (a, b) if costs[a] >= costs[b] else (b, a)


def _best_pair(pool: Sequence[str], accs: Sequence[float], costs: Sequence[float], cost_pi: float):
    best, best_key = None, None
    for i in range(len(pool)):
        for k in range(len(pool)):
            if not (costs[k] < costs[i] and costs[k] <= cost_pi <= costs[i]):
                continue
            w = (cost_pi - costs[k]) / (costs[i] - costs[k])
            key = (-(w * accs[i] + (1 - w) * accs[k]), costs[i] - costs[k], pool[i], pool[k])
            if best_key is None or key < best_key:
                best, best_key = (i, k), key
    return best


def _saving(
    acc_pi: float, acc_i: float, acc_k: float, cost_i: float, cost_k: float, cost_pi: float
) -> float | None:
    if acc_i == acc_k or not min(acc_i, acc_k) <= acc_pi <= max(acc_i, acc_k):
        return None
    share = (acc_pi - acc_k) / (acc_i - acc_k)
    return share * cost_i + (1 - share) * cost_k - cost_pi


def cost_matched_mix(
    pool: Sequence[str],
    score: np.ndarray,
    cost: np.ndarray,
    routing_score: np.ndarray,
    routing_cost: np.ndarray,
    pair: Sequence[str] | None = None,
) -> Mix:
    """Return the cost-matched mix of two endpoints against the routing.

    `score` and `cost` are (n, E) with columns in `pool` order;
    `routing_score` and `routing_cost` are the routing's per-prompt values.
    `pair` forces the two endpoints (either order).
    """
    pool = list(pool)
    accs = [mean(score[:, j]) for j in range(len(pool))]
    costs = [mean(cost[:, j]) for j in range(len(pool))]
    acc_pi, cost_pi = mean(routing_score), mean(routing_cost)
    if pair is not None:
        chosen = _forced(pool, costs, pair)
        i, k = chosen
        if costs[i] == costs[k]:
            return _unmatched("equal costs")
        if not costs[k] <= cost_pi <= costs[i]:
            return _unmatched("routing cost outside the forced pair")
    else:
        chosen = _best_pair(pool, accs, costs, cost_pi)
        if chosen is None:
            return _unmatched(_unmatched_reason(costs, cost_pi))
        i, k = chosen
    w = (cost_pi - costs[k]) / (costs[i] - costs[k])
    d = np.asarray(routing_score) - (w * score[:, i] + (1 - w) * score[:, k])
    delta, sd, ci = paired_wald(d)
    return Mix(
        pair=(pool[i], pool[k]),
        w=w,
        score=w * accs[i] + (1 - w) * accs[k],
        delta=delta,
        sd=sd,
        ci=ci,
        mix_saving=_saving(acc_pi, accs[i], accs[k], costs[i], costs[k], cost_pi),
        unmatched=None,
    )
