"""Group figures: does choosing an endpoint per group pay over one endpoint for all.

Groups come from the `group` label of an outcome set or from a file of
`prompt_id<TAB>group` lines that overrides it; how the groups were built is
not this module's business. A prompt without a label forms the group `(none)`.

Per group: prompts, the routing's score and cost, the best single endpoint
and the oracle, all on that group's part of the scored set S. Then the line
"best single endpoint per group", pooled over groups, two ways:

- in-sample: each group's endpoint is chosen on the same prompts it is scored
  on (optimistic);
- cross-fitted: two folds by position in S (index mod 2); the endpoint of each
  group is chosen on the other fold and scored on this one. A group with no
  prompt in the training fold uses the best single of that whole fold, and of
  S itself when the fold is empty (one scored prompt).

Both lines carry the paired difference against the global best single, with
the same Wald interval as the cost-matched mix. The cross-fitted line is also
compared with the cost-matched random mix of two endpoints at its own cost
(`routing_mix`, the line's per-prompt scores and costs standing in for the
routing). The verdict: per-group quality pays only when the cross-fitted line
beats the global best single AND that mix, each with an interval above 0, or
ties the best single on score at lower dollars. The tie clause has no mix test:
a line that ties the best single does not claim a gain in score, only in
dollars.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from routellm.evals.outcomes import OutcomeSet
from routellm.evals.routing_mix import Mix, cost_matched_mix, paired_wald
from routellm.evals.routing_report import (
    EndpointStat,
    Oracle,
    RoutingStat,
    best_single,
    endpoint_stats,
    oracle_gaps,
    routing_stat,
)
from routellm.evals.routing_set import ScoredSet, mean

__all__ = [
    "FOLDS",
    "NO_GROUP",
    "GroupLine",
    "GroupRow",
    "Groups",
    "Verdict",
    "decide",
    "group_figures",
    "group_labels",
    "read_groups",
]

FOLDS = 2
NO_GROUP = "(none)"
#: Scores that differ by less than this tie.
TIE = 1e-12


def read_groups(path: str | Path) -> dict[str, str]:
    """Read `prompt_id<TAB>group` lines; blank lines are skipped."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read the groups file {path}: {exc}") from exc
    found: dict[str, str] = {}
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        prompt_id, tab, group = line.partition("\t")
        prompt_id, group = prompt_id.strip(), group.strip()
        if not tab or not prompt_id or not group:
            raise ValueError(f"groups file {path} line {line_no}: want prompt_id<TAB>group")
        if prompt_id in found:
            raise ValueError(f"groups file {path} line {line_no}: duplicate prompt {prompt_id!r}")
        found[prompt_id] = group
    return found


def group_labels(
    outcomes: OutcomeSet, override: Mapping[str, str] | None = None
) -> dict[str, str | None]:
    """Prompt id -> group: the set's labels, replaced by `override` where it names a prompt."""
    labels = {p.prompt_id: p.group for p in outcomes.prompts}
    unknown = sorted(set(override or ()) - set(labels))
    if unknown:
        raise ValueError(f"groups name {len(unknown)} unknown prompt(s), first: {unknown[0]!r}")
    labels.update(override or {})
    return labels


@dataclass(frozen=True)
class GroupRow:
    group: str
    n: int
    routing: RoutingStat
    best_single: EndpointStat
    oracle: Oracle

    def as_json(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "n": self.n,
            "routing": self.routing.as_json(),
            "best_single": self.best_single.as_json(),
            "oracle": self.oracle.as_json(),
        }


@dataclass(frozen=True)
class GroupLine:
    """A pooled per-group line and its difference to the global best single."""

    score: float
    cost_per_req: float
    cost_total: float
    delta: float  # score minus the global best single's, paired per prompt
    sd: float | None
    ci: tuple[float, float] | None
    saved_per_req: float  # global best single $/request minus this line's
    picks: dict[str, str] | None = None  # group -> endpoint, for the in-sample line

    def as_json(self) -> dict[str, Any]:
        blob: dict[str, Any] = {
            "score": self.score,
            "cost_per_req": self.cost_per_req,
            "cost_total": self.cost_total,
            "delta": self.delta,
            "sd": self.sd,
            "ci": list(self.ci) if self.ci else None,
            "saved_per_req": self.saved_per_req,
        }
        if self.picks is not None:
            blob["picks"] = self.picks
        return blob


@dataclass(frozen=True)
class Verdict:
    pays: bool
    # beats_best_single_and_mix | beats_best_single_not_mix | ties_at_lower_cost | no_gain
    reason: str
    beats_mix: bool | None = None  # interval above 0 against the mix; None: no interval

    def as_json(self) -> dict[str, Any]:
        return {"pays": self.pays, "reason": self.reason, "beats_mix": self.beats_mix}


@dataclass(frozen=True)
class Groups:
    rows: list[GroupRow]
    best_single: EndpointStat
    in_sample: GroupLine
    cross_fitted: GroupLine
    mix: Mix  # cost-matched mix at the cross-fitted line's cost
    fold_picks: list[dict[str, str]]  # per fold: endpoint per group, for prompts of that fold
    verdict: Verdict

    def as_json(self) -> dict[str, Any]:
        return {
            "rows": [r.as_json() for r in self.rows],
            "best_single": self.best_single.id,
            "folds": FOLDS,
            "group_best_single": self.in_sample.as_json(),
            "cross_fitted": {
                **self.cross_fitted.as_json(),
                "mix": self.mix.as_json(),
                "fold_picks": self.fold_picks,
            },
            "verdict": self.verdict.as_json(),
        }


def _pick(s: ScoredSet, rows: np.ndarray) -> str:
    """The best single endpoint (highest score, then cheaper, then name) on `rows` of S."""
    return best_single(endpoint_stats(s.take(rows))).id


def _line(s: ScoredSet, picks: np.ndarray, best: EndpointStat) -> GroupLine:
    """Pool one endpoint per prompt (`picks`, a column each) against the best single."""
    rows = np.arange(s.n)
    score, cost = s.score[rows, picks], s.cost[rows, picks]
    delta, sd, ci = paired_wald(score - s.score[:, s.pool.index(best.id)])
    per_request = mean(cost)
    return GroupLine(
        mean(score), per_request, per_request * s.n, delta, sd, ci, best.cost_per_req - per_request
    )


def decide(line: GroupLine, best: EndpointStat, mix: Mix) -> Verdict:
    """The verdict for the cross-fitted `line` against the best single and its mix."""
    beats_mix = None if mix.ci is None else mix.ci[0] > 0
    if line.ci is not None and line.ci[0] > 0:
        if beats_mix:
            return Verdict(True, "beats_best_single_and_mix", beats_mix)
        return Verdict(False, "beats_best_single_not_mix", beats_mix)
    tied = math.isclose(line.delta, 0.0, abs_tol=TIE)
    if tied and line.cost_per_req < best.cost_per_req and line.saved_per_req > TIE:
        return Verdict(True, "ties_at_lower_cost", beats_mix)
    return Verdict(False, "no_gain", beats_mix)


def group_figures(s: ScoredSet, labels: Mapping[str, str | None]) -> Groups | None:
    """The group block for S, or None when no prompt of the set carries a label."""
    if all(labels.get(p) is None for p in s.prompt_ids):
        return None
    group = np.array([labels.get(p) or NO_GROUP for p in s.prompt_ids])
    names = sorted(set(group.tolist()))
    index = np.arange(s.n)
    rows = []
    for name in names:
        part = s.take(index[group == name])
        rows.append(
            GroupRow(
                name,
                part.n,
                routing_stat(part),
                best_single(endpoint_stats(part)),
                oracle_gaps(part),
            )
        )
    best = best_single(endpoint_stats(s))
    column = {e: j for j, e in enumerate(s.pool)}

    in_picks = {name: _pick(s, index[group == name]) for name in names}
    in_sample = _line(s, np.array([column[in_picks[g]] for g in group]), best)
    in_sample = GroupLine(**{**in_sample.__dict__, "picks": in_picks})

    fitted = np.zeros(s.n, dtype=int)
    fold_picks: list[dict[str, str]] = []
    for fold in range(FOLDS):
        scored = index[index % FOLDS == fold]
        train = index[index % FOLDS != fold]
        fallback = _pick(s, train if len(train) else index)
        picks = {}
        for name in sorted(set(group[scored].tolist())):
            on_train = train[group[train] == name]
            picks[name] = _pick(s, on_train) if len(on_train) else fallback
        fitted[scored] = [column[picks[g]] for g in group[scored]]
        fold_picks.append(picks)
    cross_fitted = _line(s, fitted, best)
    mix = cost_matched_mix(s.pool, s.score, s.cost, s.score[index, fitted], s.cost[index, fitted])
    return Groups(
        rows, best, in_sample, cross_fitted, mix, fold_picks, decide(cross_fitted, best, mix)
    )
