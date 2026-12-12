"""Replay the shipped routing decision per prompt from recorded router scores.

No model is called and nothing is fetched. A `Controller` is built from the
config with nothing the replay does not carry (no middleware, decision step,
access routing, session affinity, cache, comparison, quota or payment), every
router the tier tree names is built from a class that answers with the
prompt's recorded score (given to that controller alone), and
`Controller.route_prompt` runs per prompt in outcome-file order. The comparison
against the threshold is the shipped one: the replay router is a `Router` that
only supplies the score.

`replay` gives per prompt the chosen endpoint (after group expansion), the
decision path, and an exclusion reason when the walk needed a score that was
not recorded. `replay_inputs` turns that into what `evaluate_routing` takes,
including one operating point per uniform threshold in `ReplayOptions.sweep`.
The `determinism` record says what the run read: the same config bytes,
outcome bytes, seed, catalog snapshot and quality sidecar give the same
decisions.
"""

import dataclasses
import random
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

from routellm.caching import CacheConfig
from routellm.class_tiers import reachable_leaves
from routellm.controller import Controller, RoutingError
from routellm.endpoints import EndpointRegistry
from routellm.evals.outcomes import OutcomeSet, Prompt
from routellm.evals.routing_replay_state import (
    ReplayConfig,
    ReplayError,
    UnscorableRouter,
    config_from_loaded,
    config_from_mapping,
    frozen_sources,
    model_calling,
    not_replayed,
    router_levels,
    with_threshold,
)
from routellm.evals.routing_report import OperatingPoint
from routellm.evals.routing_set import build_scored_set, mean
from routellm.evals.routing_tiers import TierNode, tier_nodes
from routellm.pairing import CatalogUnavailable
from routellm.requirements import derive, prompt_text
from routellm.routers.base import Router
from routellm.traffic_config import build_traffic_manager

__all__ = [
    "EvaluatorInputs",
    "Replay",
    "ReplayConfig",
    "ReplayError",
    "ReplayOptions",
    "ReplayedPrompt",
    "ScoreFeed",
    "UnscorableRouter",
    "config_from_loaded",
    "config_from_mapping",
    "replay",
    "replay_inputs",
]

NO_ROUTER_SCORE = "no_router_score"
SCORE_SOURCE = "outcome set scores"


@dataclass(frozen=True)
class ReplayOptions:
    """How to replay.

    `tier` is the entry tier and `seed` seeds the one random generator that
    draws group members for the whole run. `allow_partial` excludes the
    prompts that reach a router with no recorded score instead of refusing
    the run; `ignore_unreplayed` lets a config that enables a model-calling
    middleware run with it left out. `threshold` replaces every tier's
    threshold for this run; `sweep` lists the thresholds `replay_inputs`
    turns into operating points. `default_router` and `default_threshold`
    are what a level naming neither inherits at the root. `all_endpoints`
    makes the pool every endpoint with an outcome column instead of the
    ones the tier tree reaches.
    """

    tier: str = "default"
    seed: int = 0
    allow_partial: bool = False
    ignore_unreplayed: bool = False
    threshold: float | None = None
    sweep: tuple[float, ...] = ()
    default_router: str | None = None
    default_threshold: float = 0.5
    all_endpoints: bool = False


@dataclass(frozen=True)
class ReplayedPrompt:
    """One prompt's decision; `choice` and `path` are None when it is excluded."""

    prompt_id: str
    choice: str | None
    path: list[dict[str, Any]] | None
    exclusion: str | None = None


@dataclass(frozen=True)
class Replay:
    """A replay over every prompt, in outcome-file order."""

    prompts: tuple[ReplayedPrompt, ...]
    pool: tuple[str, ...]
    determinism: dict[str, Any]
    not_replayed: tuple[str, ...]
    catalog_age_seconds: float | None = None
    tiers: tuple[TierNode, ...] = ()

    @property
    def decisions(self) -> dict[str, str]:
        """Prompt id to chosen endpoint, for the prompts that have one."""
        return {p.prompt_id: p.choice for p in self.prompts if p.choice is not None}

    @property
    def pre_excluded(self) -> tuple[str, ...]:
        """Ids of the prompts with no decision, in file order."""
        return tuple(p.prompt_id for p in self.prompts if p.choice is None)


@dataclass(frozen=True)
class EvaluatorInputs:
    """What `evaluate_routing` takes: `decisions`, `pool`, `pre_excluded`, `operating_points`."""

    decisions: dict[str, str]
    pool: tuple[str, ...]
    pre_excluded: tuple[str, ...]
    operating_points: tuple[OperatingPoint, ...]
    replay: Replay = field(compare=False)


class _MissingScore(Exception):
    """The walk reached a router with no recorded score for this prompt."""


class ScoreFeed:
    """The scores of the prompt being replayed, read by every replay router."""

    def __init__(self) -> None:
        self.scores: Mapping[str, float] = {}


def _replay_class(name: str, feed: ScoreFeed) -> type[Router]:
    class ReplayRouter(Router):
        def calculate_strong_win_rate(self, prompt):
            try:
                return feed.scores[name]
            except KeyError:
                raise _MissingScore(name) from None

    ReplayRouter.__qualname__ = f"ReplayRouter[{name}]"
    return ReplayRouter


def _replay_classes(names: Collection[str], feed: ScoreFeed) -> dict[str, type[Router]]:
    """Return a score-replaying router class for each of `names`."""
    return {name: _replay_class(name, feed) for name in names}


def _decide(controller: Controller, feed: ScoreFeed, prompt: Prompt, entry: str) -> ReplayedPrompt:
    feed.scores = prompt.scores
    messages = prompt.messages
    kwargs = {"messages": messages} if messages else {}
    reqs = None
    if messages:
        reqs = derive(messages, kwargs, entry, controller.endpoints.audio_tokens_per_second)
    try:
        choice, path, _ = controller.route_prompt(
            prompt_text(messages) if messages else "", kwargs=kwargs, tier=entry, reqs=reqs
        )
    except _MissingScore:
        return ReplayedPrompt(prompt.prompt_id, None, None, NO_ROUTER_SCORE)
    except RoutingError as exc:
        raise ReplayError(f"prompt {prompt.prompt_id!r}: {exc}") from exc
    return ReplayedPrompt(prompt.prompt_id, choice, path)


def _check_options(data: Mapping[str, Any], options: ReplayOptions) -> tuple[str, ...]:
    listed = not_replayed(data)
    calling = model_calling(data)
    if calling and not options.ignore_unreplayed:
        raise ReplayError(
            f"the config enables {', '.join(calling)}, which calls a model before the walk and "
            "is not replayed; pass the ignore flag to replay without it"
        )
    return listed


def replay(
    config: ReplayConfig,
    outcomes: OutcomeSet,
    options: ReplayOptions = ReplayOptions(),  # noqa: B008
    *,
    outcomes_sha256: str | None = None,
) -> Replay:
    """Replay the shipped decision for every prompt of `outcomes`.

    Raises
    ------
    UnscorableRouter
        A router the tree reaches has no recorded score on any prompt and
        `allow_partial` is off.
    ReplayError
        The config cannot be replayed: a model-calling middleware, traffic
        rules with no prompt text, a catalog snapshot that is missing, an
        unknown entry tier, or a request no side can serve.
    """
    data = config.data
    default_threshold = options.default_threshold
    if options.threshold is not None:
        data, default_threshold = with_threshold(data, options.threshold), options.threshold
    listed = _check_options(data, options)
    registry = EndpointRegistry.from_config(
        data, config_path=config.path, resolve_path=config.resolve_path
    )
    levels = router_levels(registry, options.tier, options.default_router, default_threshold)

    counts = {r: sum(1 for p in outcomes.prompts if r in p.scores) for r in levels}
    unscorable = {r: tiers for r, tiers in levels.items() if counts[r] == 0}
    if unscorable and not options.allow_partial:
        raise UnscorableRouter(unscorable)

    traffic = build_traffic_manager(data, registry)
    if traffic is not None and traffic.rules and any(not p.messages for p in outcomes.prompts):
        raise ReplayError("traffic rules are configured but some prompts have no text to match")

    # Every tier's router is built by the controller, reachable or not.
    names = {t.router for t in registry.tiers.values() if t.router} | set(levels)
    if options.default_router:
        names.add(options.default_router)
    sidecar, snapshot, age = frozen_sources(data, config.path, config.resolve_path)

    feed = ScoreFeed()
    try:
        controller = Controller(
            routers=[],
            config={},
            endpoints=registry,
            default_router=options.default_router,
            default_threshold=default_threshold,
            cache_config=CacheConfig(enabled=False),
            traffic_manager=traffic,
            router_classes=_replay_classes(sorted(names), feed),
            catalog_offline=True,
        )
    except CatalogUnavailable as exc:
        raise ReplayError(
            f"a selector needs the models.dev snapshot and it is missing or unreadable; "
            f"a replay never fetches it ({exc})"
        ) from exc
    controller.pick_random = random.Random(options.seed).random
    rows = tuple(_decide(controller, feed, p, options.tier) for p in outcomes.prompts)
    reachable = reachable_leaves(controller.endpoints, options.tier)
    nodes = tier_nodes(controller.endpoints, options.tier)

    determinism = {
        "config_sha256": config.sha256,
        "outcomes_sha256": outcomes_sha256,
        "seed": options.seed,
        "tier": options.tier,
        "threshold_override": options.threshold,
        "allow_partial": options.allow_partial,
        "catalog_snapshot": snapshot,
        "quality_sidecar": sidecar,
        "score_source": {
            r: {"source": SCORE_SOURCE, "prompts": counts[r], "of": len(outcomes.prompts)}
            for r in sorted(levels)
        },
        "not_replayed": list(listed),
    }
    if options.all_endpoints:
        pool = outcomes.endpoints
    else:
        pool = tuple(sorted(set(reachable) & set(outcomes.endpoints)))
    return Replay(rows, pool, determinism, listed, age, nodes)


def _operating_point(s, at: Replay, threshold: float) -> OperatingPoint:
    chosen = at.decisions
    column = {endpoint: j for j, endpoint in enumerate(s.pool)}
    missing = [i for i in s.prompt_ids if i not in chosen]
    if missing:
        raise ReplayError(
            f"threshold {threshold!r}: {len(missing)} scored prompt(s) reach a level with no "
            "recorded score, so the point cannot be computed on the same set"
        )
    picked = [column[chosen[i]] for i in s.prompt_ids]
    rows = range(s.n)
    return OperatingPoint(
        f"threshold={threshold:g}",
        mean([s.score[i, j] for i, j in zip(rows, picked, strict=True)]),
        mean([s.cost[i, j] for i, j in zip(rows, picked, strict=True)]),
        threshold,
    )


def replay_inputs(
    config: ReplayConfig,
    outcomes: OutcomeSet,
    options: ReplayOptions = ReplayOptions(),  # noqa: B008
    *,
    outcomes_sha256: str | None = None,
) -> EvaluatorInputs:
    """Replay `config`, and return what `evaluate_routing` needs from it.

    The operating points are the shipped config's replay at each uniform
    threshold of `options.sweep`, all measured on the scored set of the
    shipped replay (a point whose replay loses a prompt of that set to a
    missing score is an error, never a different set).
    """
    shipped = replay(config, outcomes, options, outcomes_sha256=outcomes_sha256)
    decisions, pre_excluded = shipped.decisions, shipped.pre_excluded
    s = build_scored_set(outcomes, decisions, shipped.pool, pre_excluded)
    points: list[OperatingPoint] = []
    if s.n:
        for t in options.sweep:
            swept = dataclasses.replace(options, threshold=t, sweep=())
            at = replay(config, outcomes, swept, outcomes_sha256=outcomes_sha256)
            points.append(_operating_point(s, at, t))
    return EvaluatorInputs(decisions, shipped.pool, pre_excluded, tuple(points), shipped)
