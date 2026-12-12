"""Figures for one routing over a matched-outcome set.

Pure functions: an `OutcomeSet`, a decision vector (prompt id -> chosen
endpoint) and a pool in, numbers out. No controller, no I/O, no
randomness. All figures use the scored set S of `routing_set` and are
in-sample on it. Every `as_json` returns plain Python values, with None
(null) for a figure that does not exist and never NaN.

- per-endpoint and routing score, dollars per request, total dollars;
- best single endpoint: highest score, ties to lower cost, then name;
- cost-matched mix with a paired interval: `routing_mix`;
- oracle: per prompt the highest score in the pool, ties to lower cost,
  then name; gaps to the routing;
- cost saved at the best single endpoint's score, over operating points
  given as data (the shipped point first, then any sweep);
- overpay, opportunity and quality errors against the acceptable set
  `{e : s[p, e] >= max_e s[p, e] - tolerance}`;
- the sweep: operating points that carry a threshold, each flagged when it
  is on the frontier (no other point scores at least as much for at most
  the cost, with one of the two strictly better);
- gamma figures: `routing_gamma`.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from routellm.evals.outcomes import OutcomeSet
from routellm.evals.routing_gamma import Gamma, difficulty_gamma, length_gamma
from routellm.evals.routing_mix import Mix, cost_matched_mix
from routellm.evals.routing_set import REASONS, ScoredSet, build_scored_set, mean

__all__ = [
    "REASONS",
    "CostSaved",
    "EndpointStat",
    "OperatingPoint",
    "Oracle",
    "Overpay",
    "RoutingReport",
    "RoutingStat",
    "SweepPoint",
    "best_single",
    "build_scored_set",
    "cost_saved",
    "endpoint_stats",
    "evaluate_routing",
    "frontier_flags",
    "oracle_choices",
    "oracle_gaps",
    "overpay",
    "routing_stat",
    "sweep_points",
]


@dataclass(frozen=True)
class RoutingStat:
    score: float
    cost_per_req: float
    cost_total: float

    def as_json(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "cost_per_req": self.cost_per_req,
            "cost_total": self.cost_total,
        }


@dataclass(frozen=True)
class EndpointStat(RoutingStat):
    id: str

    def as_json(self) -> dict[str, Any]:
        return {"id": self.id, **super().as_json()}


def _stat(score: np.ndarray, cost: np.ndarray) -> tuple[float, float, float]:
    per_request = mean(cost)
    return mean(score), per_request, per_request * len(cost)


def endpoint_stats(s: ScoredSet) -> list[EndpointStat]:
    """Each pool endpoint's mean score, mean cost and total cost on S."""
    return [
        EndpointStat(*_stat(s.score[:, j], s.cost[:, j]), id=endpoint)
        for j, endpoint in enumerate(s.pool)
    ]


def routing_stat(s: ScoredSet) -> RoutingStat:
    """The routing's mean score, mean cost and total cost on S."""
    return RoutingStat(*_stat(s.routing_score, s.routing_cost))


def best_single(stats: Sequence[EndpointStat]) -> EndpointStat:
    """Highest score; ties go to the lower cost per request, then the name."""
    return min(stats, key=lambda e: (-e.score, e.cost_per_req, e.id))


def oracle_choices(s: ScoredSet) -> list[str]:
    """Per prompt the oracle's endpoint: highest score, then lower cost, then name."""
    rank = np.argsort(np.argsort(np.array(s.pool)))  # alphabetical rank per column
    order = np.lexsort((np.broadcast_to(rank, s.score.shape), s.cost, -s.score), axis=1)
    return [s.pool[j] for j in order[:, 0]]


@dataclass(frozen=True)
class Oracle:
    score: float
    cost_per_req: float
    cost_total: float
    acc_gap: float  # oracle score - routing score
    cost_gap: float  # routing $/request - oracle $/request
    rel_gap: float | None  # 1 - routing / oracle score; None when the oracle scores 0

    def as_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def oracle_gaps(s: ScoredSet) -> Oracle:
    """The oracle's score and cost, and how far the routing is from both."""
    picked = np.array([s.pool.index(e) for e in oracle_choices(s)])
    rows = np.arange(s.n)
    score, per_request, total = _stat(s.score[rows, picked], s.cost[rows, picked])
    routing = routing_stat(s)
    return Oracle(
        score=score,
        cost_per_req=per_request,
        cost_total=total,
        acc_gap=score - routing.score,
        cost_gap=routing.cost_per_req - per_request,
        rel_gap=1 - routing.score / score if score else None,
    )


@dataclass(frozen=True)
class OperatingPoint:
    """One replayed configuration's score and cost per request on the same S."""

    label: str
    score: float
    cost_per_req: float
    threshold: float | None = None  # the uniform threshold of a sweep point


@dataclass(frozen=True)
class SweepPoint:
    """A sweep point as the report lists it."""

    t: float
    score: float
    cost: float
    frontier: bool

    def as_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def frontier_flags(points: Sequence[tuple[float, float]]) -> list[bool]:
    """Per `(score, cost)` point: True when no other point dominates it.

    A point dominates another when its score is at least as high and its
    cost at most as high, with one of the two strictly better. Identical
    points do not dominate each other, so both stay on the frontier.
    """

    def dominates(other: tuple[float, float], point: tuple[float, float]) -> bool:
        no_worse = other[0] >= point[0] and other[1] <= point[1]
        return no_worse and (other[0] > point[0] or other[1] < point[1])

    return [
        not any(dominates(other, point) for j, other in enumerate(points) if j != i)
        for i, point in enumerate(points)
    ]


def sweep_points(points: Sequence[OperatingPoint]) -> list[SweepPoint]:
    """The operating points that have a threshold, flagged against each other."""
    swept = [p for p in points if p.threshold is not None]
    flags = frontier_flags([(p.score, p.cost_per_req) for p in swept])
    return [
        SweepPoint(p.threshold, p.score, p.cost_per_req, on)
        for p, on in zip(swept, flags, strict=True)
    ]


@dataclass(frozen=True)
class CostSaved:
    """Saving of the cheapest operating point that reaches the best single score."""

    point: str | None  # None: no point reached it
    saved_per_req: float | None
    saved_total: float | None
    saved_frac: float | None  # None when the best single costs 0

    def as_json(self) -> dict[str, Any] | str:
        if self.point is None:
            return "not_reached"
        return {
            "point": self.point,
            "saved_per_req": self.saved_per_req,
            "saved_total": self.saved_total,
            "saved_frac": self.saved_frac,
        }


def cost_saved(
    best: EndpointStat,
    points: Sequence[OperatingPoint],
    n: int,
    tolerance: float = 0.0,
) -> CostSaved:
    """Cheapest point with `score >= best.score - tolerance`; equality counts.

    Equal-cost points keep the first one given. `n` is the size of S, for
    the total.
    """
    reached = [p for p in points if p.score >= best.score - tolerance]
    if not reached:
        return CostSaved(None, None, None, None)
    cheapest = min(reached, key=lambda p: p.cost_per_req)
    saved = best.cost_per_req - cheapest.cost_per_req
    frac = 1 - cheapest.cost_per_req / best.cost_per_req if best.cost_per_req else None
    return CostSaved(cheapest.label, saved, saved * n, frac)


@dataclass(frozen=True)
class Overpay:
    overpay_rate: float
    opportunity_rate: float
    conditional: float | None  # overpay / opportunity; None without opportunity
    overpaid_per_req: float
    quality_error_rate: float
    n_overpay: int
    n_opportunity: int
    n_quality_errors: int
    n_all_fail: int  # prompts every pool endpoint scores below the pass threshold on

    def as_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def overpay(s: ScoredSet, tolerance: float = 0.0, pass_threshold: float = 0.5) -> Overpay:
    """Overpay, opportunity and quality errors of the routing on S.

    A prompt is an opportunity when its acceptable endpoints differ in cost,
    an overpay when the routing chose an acceptable endpoint dearer than the
    cheapest acceptable one, a quality error when it chose an unacceptable one.
    An all-fail prompt (every endpoint below `pass_threshold`) is counted apart;
    it is also an opportunity, and an overpay when the dearer endpoint was chosen.
    """
    acceptable = s.score >= s.score.max(axis=1, keepdims=True) - tolerance
    cheapest = np.where(acceptable, s.cost, np.inf).min(axis=1)
    dearest = np.where(acceptable, s.cost, -np.inf).max(axis=1)
    chosen_ok = acceptable[np.arange(s.n), s.choice_index]
    opportunity = dearest > cheapest
    over = chosen_ok & (s.routing_cost > cheapest)
    n_over, n_opp = int(over.sum()), int(opportunity.sum())
    return Overpay(
        overpay_rate=n_over / s.n,
        opportunity_rate=n_opp / s.n,
        conditional=n_over / n_opp if n_opp else None,
        overpaid_per_req=mean(np.where(over, s.routing_cost - cheapest, 0.0)),
        quality_error_rate=int((~chosen_ok).sum()) / s.n,
        n_overpay=n_over,
        n_opportunity=n_opp,
        n_quality_errors=int((~chosen_ok).sum()),
        n_all_fail=int((s.score < pass_threshold).all(axis=1).sum()),
    )


@dataclass(frozen=True)
class RoutingReport:
    """Every figure of this module for one decision vector."""

    scored: ScoredSet
    endpoints: list[EndpointStat]
    routing: RoutingStat
    best_single: EndpointStat
    mix: Mix
    oracle: Oracle
    cost_saved: CostSaved
    overpay: Overpay
    gamma_difficulty: Gamma
    gamma_length: Gamma
    sweep: tuple[SweepPoint, ...] = ()

    def as_json(self) -> dict[str, Any]:
        return {
            "coverage": self.scored.coverage_json(),
            "endpoints": [e.as_json() for e in self.endpoints],
            "routing": self.routing.as_json(),
            "best_single": self.best_single.as_json(),
            "mix": self.mix.as_json(),
            "oracle": self.oracle.as_json(),
            "cost_saved": self.cost_saved.as_json(),
            "overpay": self.overpay.as_json(),
            "gamma": {
                "difficulty_ability": self.gamma_difficulty.as_json(),
                "length_cost": self.gamma_length.as_json(),
            },
            "sweep": [p.as_json() for p in self.sweep],
        }


def evaluate_routing(
    outcomes: OutcomeSet,
    decisions: Mapping[str, str],
    pool: Sequence[str],
    *,
    tolerance: float = 0.0,
    pass_threshold: float = 0.5,
    ability: Mapping[str, float] | None = None,
    ability_source: str = "supplied",
    mix_pair: Sequence[str] | None = None,
    operating_points: Sequence[OperatingPoint] = (),
    saved_tolerance: float = 0.0,
    pre_excluded: Collection[str] | None = None,
) -> RoutingReport:
    """Return every figure for `decisions` over `pool` on the scored set.

    `operating_points` are added after the shipped point (the routing
    itself, labelled "shipped") for the cost-saved figure. `pre_excluded`
    names prompts with no decision (see `build_scored_set`).
    """
    s = build_scored_set(outcomes, decisions, pool, pre_excluded)
    if s.n == 0:
        raise ValueError("no prompt has a complete outcome row: nothing to report")
    stats, routing = endpoint_stats(s), routing_stat(s)
    best = best_single(stats)
    shipped = OperatingPoint("shipped", routing.score, routing.cost_per_req)
    return RoutingReport(
        scored=s,
        endpoints=stats,
        routing=routing,
        best_single=best,
        mix=cost_matched_mix(s.pool, s.score, s.cost, s.routing_score, s.routing_cost, mix_pair),
        oracle=oracle_gaps(s),
        cost_saved=cost_saved(best, [shipped, *operating_points], s.n, saved_tolerance),
        overpay=overpay(s, tolerance, pass_threshold),
        gamma_difficulty=difficulty_gamma(s, pass_threshold, ability, ability_source),
        gamma_length=length_gamma(s),
        sweep=tuple(sweep_points(operating_points)),
    )
