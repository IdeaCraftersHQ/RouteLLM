"""Per-tier figures and per-leaf pick counts of a replayed routing.

A tier node is one level of the config's tree. Its figures are computed over
`R_t`, the scored prompts whose decision path includes the tier, against the
leaves under the tier: how many reached it, the share it sent to its strong
side, the routing's score and dollars per request on `R_t`, the best single
endpoint and the oracle among the leaves under it, and the overpay rate with
those leaves as the pool. A flat pair is one node. A tier no scored prompt
reached has no figures and is left out.

Pure functions over a `ScoredSet`, the replay's paths and the tree.
"""

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from routellm.class_tiers import reachable_leaves
from routellm.evals.routing_report import (
    best_single,
    endpoint_stats,
    oracle_gaps,
    overpay,
    routing_stat,
)
from routellm.evals.routing_set import ScoredSet

__all__ = ["LeafPick", "TierNode", "TierStat", "leaf_picks", "tier_nodes", "tier_stats"]


@dataclass(frozen=True)
class TierNode:
    """One tier of the tree: its strong side as the path names it, and the leaves under it."""

    name: str
    strong: str
    leaves: tuple[str, ...]


def tier_nodes(registry, entry: str) -> tuple[TierNode, ...]:
    """The tier nodes under `entry` (itself first), depth first, each once."""
    nodes: dict[str, TierNode] = {}

    def visit(name: str) -> None:
        if name in nodes:
            return
        tier = registry.get_tier(name)
        nodes[name] = TierNode(name, str(tier.strong), tuple(reachable_leaves(registry, name)))
        for side in (tier.strong, tier.weak):
            if isinstance(side, str) and registry.has_tier(side):
                visit(side)

    visit(entry)
    return tuple(nodes.values())


@dataclass(frozen=True)
class TierStat:
    tier: str
    n: int
    strong: str
    strong_share: float
    leaves: tuple[str, ...]
    routing_score: float
    routing_cost_per_req: float
    best_single: str
    best_single_score: float
    best_single_cost_per_req: float
    oracle_score: float
    oracle_cost_per_req: float
    overpay_rate: float

    def as_json(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "n": self.n,
            "strong": self.strong,
            "strong_share": self.strong_share,
            "leaves": list(self.leaves),
            "routing": {"score": self.routing_score, "cost_per_req": self.routing_cost_per_req},
            "best_single": {
                "id": self.best_single,
                "score": self.best_single_score,
                "cost_per_req": self.best_single_cost_per_req,
            },
            "oracle": {"score": self.oracle_score, "cost_per_req": self.oracle_cost_per_req},
            "overpay_rate": self.overpay_rate,
        }


def _restrict(s: ScoredSet, rows: list[int], leaves: tuple[str, ...]) -> ScoredSet:
    """`s` over the prompts at `rows` and the endpoints `leaves`, in pool order."""
    cols = [s.pool.index(e) for e in leaves]
    column = {e: i for i, e in enumerate(leaves)}
    stray = sorted({s.choices[i] for i in rows} - set(leaves))
    if stray:
        raise ValueError(f"a decision path through a tier ends at {stray}, outside its leaves")
    pick = np.ix_(rows, cols)
    return dataclasses.replace(
        s,
        pool=leaves,
        prompt_ids=tuple(s.prompt_ids[i] for i in rows),
        choices=tuple(s.choices[i] for i in rows),
        choice_index=np.array([column[s.choices[i]] for i in rows], dtype=int),
        score=s.score[pick],
        cost=s.cost[pick],
        answer_len=s.answer_len[pick],
    )


def tier_stats(
    s: ScoredSet,
    paths: Mapping[str, Sequence[Mapping[str, Any]]],
    nodes: Sequence[TierNode],
    tolerance: float = 0.0,
) -> list[TierStat]:
    """Figures for each node of `nodes` that a scored prompt's path includes.

    `paths` maps a prompt id to its decision path (one entry per level, each
    naming its `tier` and what it `picked`).
    """
    stats: list[TierStat] = []
    for node in nodes:
        rows, strong = [], 0
        for i, prompt_id in enumerate(s.prompt_ids):
            entries = [e for e in paths[prompt_id] if e["tier"] == node.name]
            if entries:
                rows.append(i)
                strong += entries[0]["picked"] == node.strong
        leaves = tuple(e for e in s.pool if e in node.leaves)
        if not rows or not leaves:
            continue
        sub = _restrict(s, rows, leaves)
        routing, oracle = routing_stat(sub), oracle_gaps(sub)
        best = best_single(endpoint_stats(sub))
        stats.append(
            TierStat(
                tier=node.name,
                n=len(rows),
                strong=node.strong,
                strong_share=strong / len(rows),
                leaves=leaves,
                routing_score=routing.score,
                routing_cost_per_req=routing.cost_per_req,
                best_single=best.id,
                best_single_score=best.score,
                best_single_cost_per_req=best.cost_per_req,
                oracle_score=oracle.score,
                oracle_cost_per_req=oracle.cost_per_req,
                overpay_rate=overpay(sub, tolerance).overpay_rate,
            )
        )
    return stats


@dataclass(frozen=True)
class LeafPick:
    id: str
    picks: int
    share: float

    def as_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def leaf_picks(s: ScoredSet) -> list[LeafPick]:
    """How many scored prompts the routing sent to each pool endpoint, and the share."""
    counts = np.bincount(s.choice_index, minlength=len(s.pool))
    return [LeafPick(e, int(counts[j]), int(counts[j]) / s.n) for j, e in enumerate(s.pool)]
