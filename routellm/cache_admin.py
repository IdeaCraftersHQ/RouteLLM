"""Operate on the response cache database: `stats` and `invalidate`.

    python -m routellm.cache_admin stats
    python -m routellm.cache_admin invalidate --principal alice --class internal
    python -m routellm.cache_admin --db ./cache.db invalidate --unscoped

The database is the one the config's `cache.db_path` names, found
through the same config chain as the server (`--config`,
`--no-user-config`), or the file `--db` names (then no config is read
unless `--config` is given too). A missing file is an error and is
never created. The caps in a config apply when the file is opened, as
they would at server start.

A namespace is one principal and one data class, the pair the server
keys every entry on: `--principal` and `--class` name it (either may be
left out when the server runs without auth or without classes), and
`--unscoped` names the namespace of requests with neither.
"""

import argparse
import json
import os
import sys

from routellm.caching import Cache, CacheConfig, cache_namespace
from routellm.config import NO_USER_FLAG, ConfigError, load_config


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    # SUPPRESS so the flag reads the same before or after the subcommand
    # (see `routellm.config.main`).
    common.add_argument("--config", default=argparse.SUPPRESS, help="Explicit config file.")
    common.add_argument(
        NO_USER_FLAG,
        action="store_true",
        default=argparse.SUPPRESS,
        help="Skip the user (XDG) config layer.",
    )
    common.add_argument(
        "--db", default=argparse.SUPPRESS, help="Cache database path; overrides the config."
    )
    parser = argparse.ArgumentParser(
        prog="python -m routellm.cache_admin",
        description="Inspect or invalidate the RouteLLM response cache.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("stats", parents=[common], help="Print entries and payload bytes as JSON.")
    inv = sub.add_parser(
        "invalidate", parents=[common], help="Delete every entry of one namespace."
    )
    inv.add_argument("--principal", help="Authenticated caller name.")
    inv.add_argument("--class", dest="data_class", help="Effective data class.")
    inv.add_argument(
        "--unscoped",
        action="store_true",
        help="The namespace of requests with no principal and no class.",
    )
    return parser


def _config(args: argparse.Namespace) -> CacheConfig:
    from routellm.server_config import build_cache_config

    if getattr(args, "db", None) and getattr(args, "config", None) is None:
        # A named file with no named config: nothing to look up.
        return CacheConfig(db_path=args.db)
    loaded = load_config(
        explicit=getattr(args, "config", None),
        skip_user=True if getattr(args, "no_user_config", False) else None,
    )
    origin = str(loaded.layers[-1].path) if loaded.layers else None
    config = build_cache_config(loaded.data, origin, loaded.resolve_path)
    if getattr(args, "db", None):
        config = CacheConfig(**{**config.model_dump(), "db_path": args.db})
    return config


def main(argv: list[str] | None = None) -> int:
    """Run the command; 0 on success, 1 when the database or config is unusable."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "invalidate":
        named = args.principal is not None or args.data_class is not None
        if named == args.unscoped:
            parser.error("invalidate needs --principal and/or --class, or --unscoped alone")
    try:
        config = _config(args)
    except (FileNotFoundError, ConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not os.path.exists(config.db_path):
        print(f"no cache database at {config.db_path}", file=sys.stderr)
        return 1
    cache = Cache(CacheConfig(**{**config.model_dump(), "enabled": True}))
    if args.command == "stats":
        print(json.dumps(cache.stats()))
        return 0
    removed = cache.invalidate_namespace(cache_namespace(args.principal, args.data_class))
    print(f"removed {removed} entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
