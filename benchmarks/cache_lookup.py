"""Semantic cache lookup time against the number of stored entries.

Fills a fresh cache database with N entries that all share one lookup
scope (same namespace, model and context), the worst case for the
semantic lookup, then times `Cache.get` for prompts that match nothing,
so every candidate is considered. No embedding endpoint is called: the
prompt vectors are random unit vectors.

    python -m benchmarks.cache_lookup --sizes 1000 10000 100000

Prints one line per size: the first lookup (which, with the vector
index, loads the scope's vectors) and the median of the following ones.
"""

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from routellm.caching import Cache, CacheConfig, cache_namespace

MODEL = "m"
PARAMS = {"_context": "ctx"}


def _fill(cache: Cache, path: Path, n: int, dim: int, rng: np.random.Generator) -> None:
    """Insert `n` rows in one scope straight into the table, in chunks."""
    import sqlite3

    ns = cache_namespace("bench", "public")
    scope = cache._get_scope(PARAMS)
    now = int(time.time())
    response = json.dumps({"choices": [{"message": {"content": "x" * 200}}]})
    conn = sqlite3.connect(path)
    for start in range(0, n, 5000):
        count = min(5000, n - start)
        vecs = rng.standard_normal((count, dim)).astype(np.float32)
        rows = [
            (
                hashlib.sha256(f"k{start + i}".encode()).hexdigest(),
                f"prompt {start + i}",
                MODEL,
                response,
                vecs[i].tobytes(),
                now,
                scope,
                ns,
            )
            for i in range(count)
        ]
        conn.executemany(
            "INSERT INTO completion_cache "
            "(key, prompt, model, response, embedding, created_at, scope, ns) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    conn.close()


def _measure(n: int, dim: int, lookups: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.db"
        cache = Cache(
            CacheConfig(
                enabled=True,
                db_path=str(path),
                semantic_enabled=True,
                semantic_threshold=0.99,
            )
        )
        _fill(cache, path, n, dim, rng)
        queries = rng.standard_normal((lookups + 1, dim)).astype(np.float32)
        ns = cache_namespace("bench", "public")
        timings = []
        for i in range(lookups + 1):
            cache._get_embedding = lambda _text, v=queries[i]: v
            start = time.perf_counter()
            hit = cache.get(f"query {i}", MODEL, PARAMS, ns)
            timings.append(time.perf_counter() - start)
            if hit is not None:
                raise SystemExit("unexpected hit: random vectors should never match")
        return timings[0], statistics.median(timings[1:])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.cache_lookup")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--dim", type=int, default=384, help="embedding dimension")
    parser.add_argument("--lookups", type=int, default=20, help="timed lookups per size")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    print(f"dim={args.dim} lookups={args.lookups} (all misses, one shared scope)")
    print(f"{'entries':>8}  {'first ms':>9}  {'median ms':>9}")
    for n in args.sizes:
        first, median = _measure(n, args.dim, args.lookups, args.seed)
        print(f"{n:>8}  {first * 1000:>9.2f}  {median * 1000:>9.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
