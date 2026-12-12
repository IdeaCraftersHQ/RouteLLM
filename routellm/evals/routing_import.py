"""The `import` command of the routing evaluator: write an outcome set from recorded data.

    python -m routellm.evals.routing import traces --traces DIR [--scores F] --out o.jsonl
    python -m routellm.evals.routing import bench --path TARBALL_OR_DIR \\
        [--models a,b] [--datasets x,y] --out o.jsonl

The report on what was kept and left out goes to stderr; exit codes follow
`routellm.evals.routing`.
"""

import argparse
import sys

from routellm.evals.outcomes import write_outcomes
from routellm.evals.routing_import_bench import import_bench
from routellm.evals.routing_import_traces import import_traces

__all__ = ["add_import_parser", "run_import"]


def add_import_parser(sub: argparse._SubParsersAction) -> None:
    """Register `import traces` and `import bench` on the routing CLI."""
    imp = sub.add_parser("import", help="write an outcome set from traces or a local benchmark")
    kinds = imp.add_subparsers(dest="source", required=True)
    traces = kinds.add_parser("traces", help="compare-replay or shadow-comparison trace directory")
    traces.add_argument("--traces", required=True, help="trace directory")
    traces.add_argument("--scores", default=None, help="scores file from quality_scores score")
    bench = kinds.add_parser("bench", help="LLMRouterBench release, a local tarball or directory")
    bench.add_argument("--path", required=True, help="local .tar.gz or extracted directory")
    bench.add_argument("--models", default=None, help="comma-separated model_name values")
    bench.add_argument("--datasets", default=None, help="comma-separated dataset names")
    for p in (traces, bench):
        p.add_argument("--out", required=True, help="outcome set to write (jsonl)")


def run_import(args: argparse.Namespace) -> int:
    """Run an `import` command and return its exit code."""
    if args.source == "traces":
        outcomes, report = import_traces(args.traces, scores_path=args.scores)
    else:
        outcomes, report = import_bench(args.path, models=args.models, datasets=args.datasets)
    write_outcomes(args.out, outcomes)
    for line in report.lines():
        print(line, file=sys.stderr)
    print(f"wrote {report.prompts} prompts to {args.out}", file=sys.stderr)
    return 0
