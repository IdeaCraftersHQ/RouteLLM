"""Fill an outcome set's `scores` column by running the config's real routers.

    python -m routellm.evals.routing score-routers --config c.yaml \\
        --outcomes o.jsonl --out scored.jsonl

`report` never scores: it replays from the `scores` recorded in the set. This
step records them. It builds the routers the config's tier tree names through
the same `Controller` a server builds, and writes each prompt's strong win rate
(`Controller.batch_calculate_win_rate`) under the router's name.

It is the one step of the evaluator that may leave the machine, and only for
what a router itself needs: the embedding endpoint of an embedding router
(`mf`, `sw_ranking`), the `upstream` of a hosted router, and whatever a router
downloads when it loads (checkpoints, datasets). It says so on stderr before
it builds anything, and it never calls an answer model.

Prompts need text: a prompt without `messages` cannot be scored and is left as
it is. A prompt that already has a score for a router keeps it unless
`overwrite` is set, so a re-run only pays for what is missing.
"""

import argparse
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import routellm.controller as _controller
from routellm.caching import CacheConfig
from routellm.controller import Controller, RoutingError
from routellm.endpoints import EndpointRegistry
from routellm.evals.outcomes import OutcomeSet, Prompt, write_outcomes
from routellm.evals.routing_replay_state import (
    ReplayConfig,
    router_levels,
)
from routellm.pairing import CatalogUnavailable
from routellm.requirements import prompt_text
from routellm.routers.embeddings import EMBEDDING_ENDPOINT

__all__ = ["ScoreError", "ScoreOptions", "ScoreResult", "score_routers"]


class ScoreError(ValueError):
    """Scoring that cannot run, or a router that failed while scoring."""


@dataclass(frozen=True)
class ScoreOptions:
    """What to score.

    `tier` is the entry tier whose tree names the routers; `routers`
    restricts the run to some of them (empty: all of them). `overwrite`
    rescores a prompt that already has a score for the router. `workers`
    caps the scoring threads (None: the controller's default; 1: serial).
    """

    tier: str = "default"
    routers: tuple[str, ...] = ()
    overwrite: bool = False
    workers: int | None = None


@dataclass(frozen=True)
class RouterCount:
    """What happened to one router's column."""

    router: str
    scored: int
    kept: int
    no_text: int


@dataclass(frozen=True)
class ScoreResult:
    """The routers scored, in tree order, and the count per router."""

    counts: tuple[RouterCount, ...]


def _router_classes(names: list[str], extra: Mapping[str, type] | None) -> dict[str, type]:
    own = extra or {}
    registered = _controller.ROUTER_CLS
    return {n: own[n] if n in own else registered[n] for n in names if n in own or n in registered}


def notice(
    config: ReplayConfig,
    names: list[str],
    classes: Mapping[str, type],
    prompts: int,
) -> str:
    """What this run may reach out to, written before any router is built."""
    data = config.data
    parts = []
    embedders = [n for n in names if getattr(classes.get(n), "requires_embedding", False)]
    if embedders:
        wanted = (data.get("embeddings") or {}).get("endpoint") or EMBEDDING_ENDPOINT
        parts.append(
            f"the embedding endpoint {wanted!r} (one call per prompt, for {', '.join(embedders)})"
        )
    for name in names:
        if getattr(classes.get(name), "requires_upstream", False):
            upstream = (data.get(name) or {}).get("upstream") or "<unset>"
            parts.append(f"the upstream endpoint {upstream!r} of hosted router {name!r}")
    parts.append("whatever the routers download when they load (checkpoints, datasets)")
    return (
        f"score-routers: scoring up to {prompts} prompt(s) with router(s) {', '.join(names)}. "
        f"This step may call {'; '.join(parts)}. It never calls an answer model.\n"
    )


def _series(prompts: list[Prompt]):
    import pandas as pd

    return pd.Series(
        [prompt_text(p.messages) for p in prompts],
        index=[p.prompt_id for p in prompts],
        dtype=object,
    )


def _finite(router: str, prompt_id: str, value: Any) -> float:
    ok = isinstance(value, int | float) and not isinstance(value, bool)
    if not ok or not math.isfinite(float(value)):
        raise ScoreError(f"router {router!r} gave prompt {prompt_id!r} a non-finite score")
    return float(value)


def _names(registry: EndpointRegistry, options: ScoreOptions) -> list[str]:
    from routellm.evals.routing_replay import ReplayOptions

    defaults = ReplayOptions(tier=options.tier)
    levels = router_levels(
        registry, options.tier, defaults.default_router, defaults.default_threshold
    )
    names = list(levels)
    if options.routers:
        unknown = [r for r in options.routers if r not in levels]
        if unknown:
            raise ScoreError(
                f"router(s) not reached from tier {options.tier!r}: {', '.join(unknown)}. "
                f"It reaches: {', '.join(names)}"
            )
        names = [n for n in names if n in options.routers]
    return names


def score_routers(
    config: ReplayConfig,
    outcomes: OutcomeSet,
    options: ScoreOptions = ScoreOptions(),  # noqa: B008
    *,
    router_classes: Mapping[str, type] | None = None,
    announce=None,
) -> ScoreResult:
    """Write each router's win rate into `outcomes[*].scores`, in place.

    `announce`, when given, receives the notice text before any router is
    built. `router_classes` is the controller's per-instance seam, for a
    router class that is not registered.

    Raises
    ------
    ScoreError
        No router to score, a router that is not reached or unknown, a
        controller that cannot be built, or a router that failed.
    """
    data = config.data
    registry = EndpointRegistry.from_config(
        data, config_path=config.path, resolve_path=config.resolve_path
    )
    names = _names(registry, options)
    classes = _router_classes(names, router_classes)

    todo: dict[str, list[Prompt]] = {}
    no_text: dict[str, int] = {}
    for name in names:
        wanted = [p for p in outcomes.prompts if options.overwrite or name not in p.scores]
        todo[name] = [p for p in wanted if p.messages]
        no_text[name] = len(wanted) - len(todo[name])
    pending = max((len(v) for v in todo.values()), default=0)
    if announce is not None and pending:
        announce(notice(config, names, classes, pending))

    if not pending:
        return ScoreResult(
            tuple(RouterCount(n, 0, len(outcomes.prompts) - no_text[n], no_text[n]) for n in names)
        )

    from routellm.openai_server import build_router_config
    from routellm.server_config import build_embedding_endpoint

    try:
        controller = Controller(
            routers=[],
            config=build_router_config(data),
            endpoints=registry,
            cache_config=CacheConfig(enabled=False),
            embedding_endpoint=build_embedding_endpoint(data),
            router_classes=router_classes,
            catalog_offline=True,
        )
    except CatalogUnavailable as exc:
        raise ScoreError(
            f"a selector needs the models.dev snapshot and it is missing or unreadable; "
            f"scoring never fetches it ({exc})"
        ) from exc

    counts = []
    for name in names:
        prompts = todo[name]
        if prompts:
            try:
                values = controller.batch_calculate_win_rate(
                    _series(prompts), name, max_workers=options.workers
                )
            except RoutingError as exc:
                raise ScoreError(str(exc)) from exc
            except Exception as exc:
                raise ScoreError(f"router {name!r} failed: {type(exc).__name__}: {exc}") from exc
            for prompt, value in zip(prompts, values, strict=True):
                prompt.scores[name] = _finite(name, prompt.prompt_id, value)
        counts.append(
            RouterCount(
                name,
                len(prompts),
                len(outcomes.prompts) - len(prompts) - no_text[name],
                no_text[name],
            )
        )
    return ScoreResult(tuple(counts))


def add_parser(sub) -> argparse.ArgumentParser:
    """Register the `score-routers` subcommand on `sub`."""
    p = sub.add_parser(
        "score-routers",
        help="write each router's win rate per prompt into the outcome set's scores column",
        description=(
            "Run the config's routers over the prompts and record their scores. "
            "May call an embedding endpoint or a router upstream; never an answer model."
        ),
    )
    p.add_argument("--config", default=None, help="explicit config file, merged last")
    p.add_argument("--outcomes", required=True, help="outcome set to score (jsonl)")
    p.add_argument("--out", required=True, help="where to write the scored set (jsonl)")
    p.add_argument("--tier", default="default", help="entry tier (default: default)")
    p.add_argument(
        "--router",
        action="append",
        default=[],
        help="score only this router (repeatable); default every router the tier tree reaches",
    )
    p.add_argument(
        "--overwrite", action="store_true", help="rescore prompts that already have a score"
    )
    p.add_argument("--workers", type=int, default=None, help="scoring threads (1: serial)")
    return p


def run(args: argparse.Namespace, outcomes: OutcomeSet, config: ReplayConfig) -> int:
    """Score `outcomes` as `args` asks and write it; return the exit code."""
    options = ScoreOptions(
        tier=args.tier,
        routers=tuple(args.router),
        overwrite=args.overwrite,
        workers=args.workers,
    )
    if options.workers is not None and options.workers < 1:
        raise ScoreError("--workers must be 1 or more")

    def say(text: str) -> None:
        sys.stderr.write(text)
        sys.stderr.flush()

    result = score_routers(config, outcomes, options, announce=say)
    write_outcomes(args.out, outcomes)
    for c in result.counts:
        sys.stdout.write(
            f"router {c.router}: scored {c.scored}, kept {c.kept} recorded, no text {c.no_text}\n"
        )
    sys.stdout.write(f"wrote {args.out}\n")
    return 0
