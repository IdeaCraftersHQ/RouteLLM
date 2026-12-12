"""Offline routing evaluator: replay a routing config over recorded outcomes.

    python -m routellm.evals.routing report --config c.yaml --outcomes o.jsonl

`report` replays the shipped routing decision for every prompt of a matched
outcome set (one score and cost per prompt and endpoint, see
`routellm.evals.outcomes`) from the router scores recorded in it, and prints
what the routing earns against the best single endpoint, a cost-matched random
mix of two endpoints and the per-prompt oracle. No model is called and nothing
is fetched. The config is the one the repo's loader resolves, as
`routellm.compare` does, so the replayed config is what a server would run;
resolved values are hashed, never printed.

Exit codes: 0 report produced, 2 a usage, config or outcome problem, a router
with no recorded score, an empty scored set, or any excluded prompt under
`--strict`, 1 only with `--gate beats-mix` when the upper bound of the interval
on the routing's score minus the cost-matched mix's lies below 0. Errors are
one line on stderr, `error: ...`.
"""

import argparse
import hashlib
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from routellm.config import ConfigError, load_config
from routellm.evals import routing_scores
from routellm.evals.outcomes import OutcomeError, OutcomeSet, parse_outcomes
from routellm.evals.routing_groups import group_figures, group_labels, read_groups
from routellm.evals.routing_import import add_import_parser, run_import
from routellm.evals.routing_render import dump_json, render_text
from routellm.evals.routing_replay import (
    ReplayConfig,
    ReplayError,
    ReplayOptions,
    config_from_loaded,
    replay_inputs,
)
from routellm.evals.routing_report import RoutingReport, evaluate_routing
from routellm.evals.routing_tiers import leaf_picks, tier_stats

SCHEMA = 1


class _Refused(Exception):
    """A usage or data problem that ends the run with exit code 2."""


def _fraction(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of 0 or more")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m routellm.evals.routing",
        description="Replay an outcome set through a routing config and report, offline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="replay an outcome set through a config and report")
    rep.add_argument("--config", default=None, help="explicit config file, merged last")
    rep.add_argument("--outcomes", required=True, help="matched outcome set (jsonl)")
    rep.add_argument("--tier", default="default", help="entry tier (default: default)")
    rep.add_argument(
        "--pool",
        choices=("config", "all"),
        default="config",
        help="endpoints the config reaches (default) or every endpoint in the outcome set",
    )
    rep.add_argument("--sweep", default=None, help="comma-separated uniform thresholds to replay")
    rep.add_argument(
        "--acc-tol", type=_fraction, default=0.0, help="score slack for cost saved (default 0)"
    )
    rep.add_argument(
        "--tolerance", type=_fraction, default=0.0, help="score slack for overpay (default 0)"
    )
    rep.add_argument(
        "--pass-threshold", type=float, default=0.5, help="score below which a reply fails"
    )
    rep.add_argument(
        "--ability",
        default="measured",
        help="chosen-endpoint ability for gamma: measured, config (quality:), or a FILE",
    )
    rep.add_argument("--mix-pair", default=None, help="force the mix pair: costlier,cheaper")
    rep.add_argument("--seed", type=int, default=0, help="seed for weighted group draws")
    rep.add_argument(
        "--groups", default=None, help="prompt_id<TAB>group file; replaces the set's group labels"
    )
    rep.add_argument("--format", choices=("text", "json"), default="text")
    rep.add_argument("--out", default=None, help="also write the JSON report to this file")
    rep.add_argument("--per-prompt", action="store_true", help="list every scored prompt")
    rep.add_argument("--strict", action="store_true", help="exit 2 if any prompt is excluded")
    rep.add_argument(
        "--allow-partial",
        action="store_true",
        help="exclude prompts that reach a router with no recorded score instead of refusing",
    )
    rep.add_argument(
        "--ignore-unreplayed",
        action="store_true",
        help="replay a config whose enabled middleware calls a model, leaving it out",
    )
    rep.add_argument("--gate", choices=("beats-mix",), default=None, help="exit 1 if it does not")
    rep.add_argument("--stamp", action="store_true", help="add a timestamp to the report")
    add_import_parser(sub)
    routing_scores.add_parser(sub)
    return parser


def _sweep(text: str | None) -> tuple[float, ...]:
    if text is None:
        return ()
    try:
        values = tuple(float(part) for part in text.split(","))
    except ValueError:
        raise _Refused(f"--sweep wants comma-separated numbers, got {text!r}") from None
    if not all(0 <= t <= 1 for t in values):
        raise _Refused(f"--sweep thresholds must lie in [0, 1], got {text!r}")
    return values


def _mix_pair(text: str | None) -> tuple[str, ...] | None:
    if text is None:
        return None
    pair = tuple(part.strip() for part in text.split(","))
    if len(pair) != 2 or "" in pair:
        raise _Refused(f"--mix-pair wants two endpoint names, a,b, got {text!r}")
    return pair


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _ability(spec: str, config: ReplayConfig, pool: tuple[str, ...]):
    """The ability mapping for gamma and the name of its source; None means measured."""
    if spec == "measured":
        return None, "measured"
    if spec == "config":
        endpoints = config.data.get("endpoints") or {}
        quality = {e: (endpoints.get(e) or {}).get("quality") for e in pool}
        missing = [e for e, q in quality.items() if not _number(q)]
        if missing:
            raise _Refused(
                f"--ability config needs a numeric `quality:` on every pool endpoint, "
                f"missing on: {', '.join(missing)}"
            )
        return {e: float(q) for e, q in quality.items()}, "config"
    try:
        loaded = yaml.safe_load(Path(spec).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise _Refused(f"cannot read the ability file {spec}: {exc}") from exc
    if not isinstance(loaded, dict) or not all(_number(v) for v in loaded.values()):
        raise _Refused(f"the ability file {spec} must map endpoint names to numbers")
    return {str(k): float(v) for k, v in loaded.items()}, "file"


def _read_outcomes(path: str) -> tuple[OutcomeSet, str]:
    try:
        raw = Path(path).read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise OutcomeError(f"cannot read {path}: {exc}") from exc
    return parse_outcomes(text), hashlib.sha256(raw).hexdigest()


def _per_prompt(figures: RoutingReport, paths: dict[str, Any]) -> list[dict[str, Any]]:
    s = figures.scored
    return [
        {
            "id": prompt_id,
            "choice": s.choices[i],
            "path": paths[prompt_id],
            "score": float(s.routing_score[i]),
            "cost": float(s.routing_cost[i]),
        }
        for i, prompt_id in enumerate(s.prompt_ids)
    ]


def _run(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    sweep, pair = _sweep(args.sweep), _mix_pair(args.mix_pair)
    outcomes, outcomes_sha = _read_outcomes(args.outcomes)
    config = config_from_loaded(load_config(explicit=args.config))
    options = ReplayOptions(
        tier=args.tier,
        seed=args.seed,
        allow_partial=args.allow_partial,
        ignore_unreplayed=args.ignore_unreplayed,
        sweep=sweep,
        all_endpoints=args.pool == "all",
    )
    inputs = replay_inputs(config, outcomes, options, outcomes_sha256=outcomes_sha)
    ability, source = _ability(args.ability, config, inputs.pool)
    figures = evaluate_routing(
        outcomes,
        inputs.decisions,
        inputs.pool,
        tolerance=args.tolerance,
        pass_threshold=args.pass_threshold,
        ability=ability,
        ability_source=source,
        mix_pair=pair,
        operating_points=inputs.operating_points,
        saved_tolerance=args.acc_tol,
        pre_excluded=inputs.pre_excluded,
    )
    left = {k: v for k, v in figures.scored.excluded.items() if v}
    if args.strict and left:
        detail = ", ".join(f"{k}: {v}" for k, v in left.items())
        raise _Refused(f"--strict: {sum(left.values())} prompt(s) excluded ({detail})")
    mix = figures.mix
    if args.gate and mix.ci is None:
        why = f"unmatched: {mix.unmatched}" if mix.unmatched else "fewer than two scored prompts"
        raise _Refused(f"--gate beats-mix: no interval to test ({why})")

    paths = {p.prompt_id: p.path for p in inputs.replay.prompts if p.path is not None}
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "config": {"path": args.config, "sha256": config.sha256, "sources": list(config.sources)},
        "entry_tier": args.tier,
        "outcomes": {"path": args.outcomes, "sha256": outcomes_sha, "source": outcomes.meta.source},
        "determinism": inputs.replay.determinism,
        **figures.as_json(),
        "tiers": [
            t.as_json()
            for t in tier_stats(figures.scored, paths, inputs.replay.tiers, args.tolerance)
        ],
        "picks": [p.as_json() for p in leaf_picks(figures.scored)],
    }
    groups = group_figures(
        figures.scored, group_labels(outcomes, read_groups(args.groups) if args.groups else None)
    )
    if groups:
        report["groups"] = groups.as_json()
    if args.per_prompt:
        report["per_prompt"] = _per_prompt(figures, paths)
    if args.stamp:
        report["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    failed = bool(args.gate and mix.ci[1] < 0)
    return report, 1 if failed else 0


def _report(args: argparse.Namespace) -> int:
    report, code = _run(args)
    text = dump_json(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    sys.stdout.write(text if args.format == "json" else render_text(report))
    if code:
        upper = report["mix"]["ci"][1]
        print(
            f"error: --gate beats-mix: the interval's upper bound is {upper:+.4f}, below 0",
            file=sys.stderr,
        )
    return code


def _one_line(exc: Exception) -> str:
    """The message on one line, without pydantic's echo of the rejected input value."""
    return " ".join(re.sub(r"\s*\[type=.*", "", str(exc), flags=re.DOTALL).split())


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return its exit code."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "import":
            return run_import(args)
        if args.command == "score-routers":
            outcomes, _ = _read_outcomes(args.outcomes)
            config = config_from_loaded(load_config(explicit=args.config))
            return routing_scores.run(args, outcomes, config)
        return _report(args)
    except (_Refused, ConfigError, OutcomeError, ReplayError, ValueError, OSError) as exc:
        print(f"error: {_one_line(exc)}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
