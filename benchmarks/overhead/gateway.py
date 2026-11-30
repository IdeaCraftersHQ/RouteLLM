"""Run the RouteLLM server for the benchmark, built through `create_app`.

The config is read from the usual discovery chain; the harness points
`ROUTELLM_SYSTEM_CONFIG` at the file it generated and turns the user
layer off. Before the app is built this registers `bench_constant`, a
router that always scores 1.0, through the public `register_router`
API, so a scenario can route with a router that costs nothing.

uvicorn runs with its defaults, as `python -m routellm.openai_server`
does: one worker, access log on.
"""

import argparse

from benchmarks.overhead.scenarios import CONSTANT_ROUTER
from benchmarks.overhead.serve import serve_on_free_port
from routellm.openai_server import ServerSettings, create_app
from routellm.routers.base import Router
from routellm.routers.registry import register_router


class ConstantRouter(Router):
    """Scores every prompt 1.0: the strong side whenever the threshold is <= 1."""

    def calculate_strong_win_rate(self, prompt):
        return 1.0


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port-file", required=True)
    parser.add_argument("--routers", nargs="+", default=["random"])
    args = parser.parse_args(argv)
    register_router(CONSTANT_ROUTER, ConstantRouter, replace=True)
    app = create_app(ServerSettings(no_user_config=True, routers=args.routers))
    serve_on_free_port(app, args.port_file, access_log=True)


if __name__ == "__main__":
    main()
