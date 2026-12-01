"""Latency and refusal rate of the `sqlite` state backend under multi-worker load.

Starts N worker processes that share one state file through the gateway's
own store (`build_state_store`: the kit adapter behind its timeout and
breaker). Each worker serves simulated requests at a fixed arrival rate
(the total rate split evenly between workers, phases staggered), not flat
out, each request as its own task, as a server would. One request is:

- `get` of a per-session key (the class floor a fail-closed holder reads);
- bounded `incr` of one counter every worker shares (a budget);
- one time in ten, a `cas` on a per-session key;
- one time in ten, a `put` with a TTL (a cooldown).

Per operation it reports p50, p99 and p999 of the calls that reached the
store, the fraction that failed as unavailable, split by cause (the
store's own lock wait, the guard's timeout, the breaker skipping the
store), the fraction of requests with any failed call, and how long the
breaker was open. The load average is recorded with every run, since a
shared host's other load moves the tail.

    python -m benchmarks.state_sqlite run --dir /var/tmp/state-bench \\
        --procs 2 4 8 --rates 50 200 1000 --timeouts 50 100 250 \\
        --duration 40 --repeats 3 --out state.jsonl
    python -m benchmarks.state_sqlite report state.jsonl

`--dir` must be on a local filesystem. Cells run in a shuffled order per
repeat, so a burst of other load on the host does not land on one cell.

`--variants` compares disk-sync settings. `kit` is the product path.
`own-full` and `own-normal` run the same adapter and guard over the same
statements on a connection the benchmark opens itself, with `PRAGMA
synchronous` FULL (what kit's connection has: SQLite's default) or
NORMAL; `own-full` against `kit` checks that the copy is faithful.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import random
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OPS = ("get", "incr", "cas", "put")
CAUSES = ("lock", "timeout", "skipped", "other")
VARIANTS = ("kit", "own-full", "own-normal")
SESSIONS, ENDPOINTS = 1000, 50
CEILING = 2**62


# -- the benchmark's own connection, for the disk-sync comparison ---------------


class OwnKv:
    """kit's statements for the calls the mix makes, on a connection opened here.

    Same table, same SQL, same autocommit and `BEGIN IMMEDIATE`, so the
    only difference from kit's store is `PRAGMA synchronous`.
    """

    def __init__(self, path: Path, busy_timeout_ms: int, synchronous: str):
        from hop_top_kit import kv

        self._kv = kv
        self._conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        # Under sqlite3's own wait (5 s), as kit sets up; then the short one.
        self._conn.execute(f"PRAGMA synchronous={synchronous}")
        self._conn.execute("SELECT count(*) FROM kv").fetchone()
        self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")

    def _now_ms(self) -> int:
        return time.time_ns() // 1_000_000

    def _sql(self, sql: str, params: tuple) -> sqlite3.Cursor:
        try:
            return self._conn.execute(sql, params)
        except sqlite3.Error as err:
            raise self._kv.KvError(f"sqlite kv: {err}") from err

    def get(self, key: str) -> bytes | None:
        row = self._sql(
            "SELECT value FROM kv WHERE key = CAST(? AS TEXT) "
            "AND (expires_at IS NULL OR expires_at > ?)",
            (key.encode(), self._now_ms()),
        ).fetchone()
        return None if row is None else bytes(row[0])

    def put_with_ttl(self, key: str, value: bytes, ttl: float) -> None:
        self._sql(
            "INSERT OR REPLACE INTO kv (key, value, expires_at) VALUES (CAST(? AS TEXT), ?, ?)",
            (key.encode(), value, self._now_ms() + int(ttl * 1000)),
        )

    def compare_and_swap(self, key: str, expected, value: bytes, ttl) -> bool:
        k, now = key.encode(), self._now_ms()
        if expected is None:
            cur = self._sql(
                "INSERT INTO kv (key, value, expires_at) VALUES (CAST(? AS TEXT), ?, NULL) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "expires_at = excluded.expires_at "
                "WHERE kv.expires_at IS NOT NULL AND kv.expires_at <= ?",
                (k, value, now),
            )
        else:
            cur = self._sql(
                "UPDATE kv SET value = ?, expires_at = NULL WHERE key = CAST(? AS TEXT) "
                "AND value = ? AND (expires_at IS NULL OR expires_at > ?)",
                (value, k, expected, now),
            )
        return cur.rowcount > 0

    def increment(self, key: str, delta: int, ceiling: int, ttl) -> tuple[int, bool]:
        k = key.encode()
        self._sql("BEGIN IMMEDIATE", ())
        try:
            row = self._sql(
                "SELECT CAST(value AS BLOB), expires_at FROM kv WHERE key = CAST(? AS TEXT) "
                "AND (expires_at IS NULL OR expires_at > ?)",
                (k, self._now_ms()),
            ).fetchone()
            current, exp = (0, None) if row is None else (int(bytes(row[0])), row[1])
            result = current + delta
            applied = delta <= 0 or result <= ceiling
            if applied:
                self._sql(
                    "INSERT OR REPLACE INTO kv (key, value, expires_at) "
                    "VALUES (CAST(? AS TEXT), ?, ?)",
                    (k, str(result).encode(), exp),
                )
                self._sql("COMMIT", ())
            return (result if applied else current), applied
        finally:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")

    def close(self) -> None:
        self._conn.close()


# -- one worker process -----------------------------------------------------------


def _open_store(args: dict):
    from routellm.state import StateConfig, build_state_store

    config = StateConfig(backend="sqlite", path=args["path"], timeout_ms=args["timeout_ms"])
    store = build_state_store(config)
    if not args["breaker"]:
        store.failure_threshold = 2**62
    if args["variant"] != "kit":
        from routellm.state.kit import busy_timeout_ms

        # Benchmark only: swap kit's connection for one whose sync level we set.
        inner = store.inner
        inner._store.close()
        sync = "FULL" if args["variant"] == "own-full" else "NORMAL"
        inner._store = OwnKv(Path(args["path"]), busy_timeout_ms(args["timeout_ms"]), sync)
    return store


def _cause(exc: Exception) -> str:
    text = str(exc)
    if "skipped" in text:
        return "skipped"
    if "timed out" in text:
        return "timeout"
    if "locked" in text or "busy" in text:
        return "lock"
    return "other"


async def _serve(args: dict) -> dict:
    from routellm.state import StateUnavailable

    store = _open_store(args)
    rng = random.Random(args["seed"])
    lat = {op: [] for op in OPS}
    calls = dict.fromkeys(OPS, 0)
    failed = {op: dict.fromkeys(CAUSES, 0) for op in OPS}
    requests = {"n": 0, "failed": 0}
    late: list[float] = []
    seen: dict[str, bytes | None] = {}

    async def call(op: str, make) -> object:
        calls[op] += 1
        started = time.perf_counter()
        try:
            result = await make()
        except StateUnavailable as exc:
            cause = _cause(exc)
            failed[op][cause] += 1
            if cause != "skipped":
                lat[op].append((time.perf_counter() - started) * 1000)
            raise
        lat[op].append((time.perf_counter() - started) * 1000)
        return result

    async def request() -> None:
        session = f"s{rng.randrange(SESSIONS)}"
        steps = [
            ("get", lambda: store.get("floor/" + session)),
            ("incr", lambda: store.incr("budget", 1, ceiling=CEILING)),
        ]
        if rng.random() < 0.1:
            key, token = "session/" + session, os.urandom(8)
            steps.append(("cas", lambda: store.cas(key, seen.get(key), token)))
        if rng.random() < 0.1:
            cooldown = f"cooldown/e{rng.randrange(ENDPOINTS)}"
            steps.append(("put", lambda: store.put(cooldown, b"1", ttl_s=30)))
        requests["n"] += 1
        bad = False
        for op, make in steps:
            try:
                result = await call(op, make)
            except StateUnavailable:
                bad = True
                continue
            if op == "cas":
                key = "session/" + session
                seen[key] = token if result else await _quiet(store.get(key))
        requests["failed"] += bad

    open_s = 0.0

    async def sample_breaker() -> None:
        # Benchmark only: the guard's breaker state, sampled.
        nonlocal open_s
        step = 0.005
        while True:
            await asyncio.sleep(step)
            if store._failures >= store.failure_threshold and store._clock() < store._open_until:
                open_s += step

    # Warm up, uncounted: the store's thread and connection are live
    # before the first measured request.
    for _ in range(3):
        await _quiet(store.get("floor/s0"))
        await _quiet(store.incr("warmup", 1))
    loop = asyncio.get_running_loop()
    interval = args["procs"] / args["rate"]
    begin = loop.time() + (args["start"] - time.time())
    begin += interval * args["index"] / args["procs"]
    sampler = asyncio.create_task(sample_breaker())
    tasks: set[asyncio.Task] = set()
    for i in range(int(args["duration"] / interval)):
        at = begin + i * interval
        delay = at - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        late.append(max(0.0, loop.time() - at) * 1000)
        task = asyncio.create_task(request())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
    while tasks:
        await asyncio.gather(*list(tasks))
    sampler.cancel()
    await store.close()
    return {
        "lat": {op: [round(v, 3) for v in lat[op]] for op in OPS},
        "calls": calls,
        "failed": failed,
        "requests": requests,
        "breaker_open_s": round(open_s, 3),
        "late_ms": [round(v, 3) for v in late],
    }


async def _quiet(coro):
    try:
        return await coro
    except Exception:
        return None


def worker(spec: str) -> int:
    args = json.loads(spec)
    out = asyncio.run(_serve(args))
    Path(args["result"]).write_text(json.dumps(out))
    return 0


# -- the orchestrator -------------------------------------------------------------


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _prepare(path: Path) -> None:
    """Create the file, its table and log, and the shared counter: setup is not measured."""
    from routellm.state import StateConfig, build_state_store

    async def setup() -> None:
        store = build_state_store(StateConfig(backend="sqlite", path=str(path), timeout_ms=5000))
        await store.incr("budget", 1)
        await store.close()

    asyncio.run(setup())


def run_cell(
    base: Path, variant: str, procs: int, rate: int, timeout_ms: int, duration: float, breaker: bool
):
    work = base / f"{variant}-{procs}-{rate}-{timeout_ms}-{os.getpid()}-{time.time_ns()}"
    work.mkdir(mode=0o700, parents=True)
    path = work / "state.db"
    _prepare(path)
    start = time.time() + 2.0 + 0.4 * procs
    load_before = os.getloadavg()
    children = []
    for index in range(procs):
        spec = {
            "variant": variant,
            "path": str(path),
            "timeout_ms": timeout_ms,
            "procs": procs,
            "rate": rate,
            "index": index,
            "start": start,
            "duration": duration,
            "breaker": breaker,
            "seed": time.time_ns() + index,
            "result": str(work / f"w{index}.json"),
        }
        children.append(
            subprocess.Popen(
                [sys.executable, "-m", "benchmarks.state_sqlite", "worker", json.dumps(spec)],
                cwd=REPO_ROOT,
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            )
        )
    for child in children:
        if child.wait() != 0:
            raise RuntimeError(f"worker exited {child.returncode}")
    outs = [json.loads((work / f"w{i}.json").read_text()) for i in range(procs)]
    load_after = os.getloadavg()
    shutil.rmtree(work)
    row = {
        "variant": variant,
        "procs": procs,
        "rate": rate,
        "timeout_ms": timeout_ms,
        "duration": duration,
        "breaker": breaker,
        "load_before": [round(x, 2) for x in load_before],
        "load_after": [round(x, 2) for x in load_after],
        "requests": sum(o["requests"]["n"] for o in outs),
        "requests_failed": sum(o["requests"]["failed"] for o in outs),
        "breaker_open_s": round(sum(o["breaker_open_s"] for o in outs), 3),
        "late_p99_ms": _pct([v for o in outs for v in o["late_ms"]], 0.99),
        "ops": {},
    }
    for op in OPS:
        lat = [v for o in outs for v in o["lat"][op]]
        row["ops"][op] = {
            "calls": sum(o["calls"][op] for o in outs),
            "failed": {c: sum(o["failed"][op][c] for o in outs) for c in CAUSES},
            "p50": _pct(lat, 0.5),
            "p99": _pct(lat, 0.99),
            "p999": _pct(lat, 0.999),
            "max": max(lat) if lat else None,
        }
    return row


def run(argv: argparse.Namespace) -> int:
    cells = list(
        itertools.product(argv.variants, argv.procs, argv.rates, argv.timeouts),
    )
    base = Path(argv.dir)
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(argv.out, "a") as out:
        for repeat in range(argv.repeats):
            order = cells[:]
            random.Random(argv.seed + repeat).shuffle(order)
            for variant, procs, rate, timeout_ms in order:
                row = run_cell(
                    base, variant, procs, rate, timeout_ms, argv.duration, not argv.no_breaker
                )
                row["repeat"] = repeat
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(_summary(row), flush=True)
    return 0


def _summary(row: dict) -> str:
    incr = row["ops"]["incr"]
    return (
        f"{row['variant']} N={row['procs']} rate={row['rate']} t={row['timeout_ms']} "
        f"rep={row.get('repeat')} incr p99={incr['p99']} p999={incr['p999']} "
        f"req failed={row['requests_failed']}/{row['requests']} "
        f"breaker={row['breaker_open_s']}s load={row['load_before'][0]}"
    )


# -- the report -------------------------------------------------------------------


def _mr(values: list) -> str:
    """Median and range across repeats."""
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    med = statistics.median(values)
    lo, hi = min(values), max(values)
    fmt = (lambda v: f"{v:.2g}") if hi < 1 else (lambda v: f"{v:.1f}")
    return fmt(med) if lo == hi else f"{fmt(med)} [{fmt(lo)}, {fmt(hi)}]"


def _unavailable(op: dict) -> float:
    return sum(op["failed"].values()) / op["calls"] if op["calls"] else 0.0


def _causes(runs: list[dict]) -> str:
    """Failed calls of every operation, summed over the runs, by cause."""
    total = {c: sum(r["ops"][op]["failed"][c] for r in runs for op in OPS) for c in CAUSES}
    return "/".join(str(total[c]) for c in ("lock", "timeout", "skipped"))


def report(path: str) -> int:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        variant = row["variant"] + ("" if row.get("breaker", True) else " (no breaker)")
        key = (variant, row["procs"], row["rate"], row["timeout_ms"])
        groups.setdefault(key, []).append(row)
    print(
        "| variant | N | req/s | timeout ms | runs | load (1 min) | get p99 | incr p50 | "
        "incr p99 | incr p999 | cas p99 | put p99 | incr unavailable % | "
        "requests refused % | refused (sum) | failed calls lock/timeout/skipped | "
        "breaker open s |"
    )
    print("|" + "---|" * 17)
    for key in sorted(groups):
        runs = groups[key]

        def op(name: str, field: str, runs=runs) -> str:
            return _mr([r["ops"][name][field] for r in runs])

        refused = sum(r["requests_failed"] for r in runs)
        total = sum(r["requests"] for r in runs)
        print(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(runs)} | "
            f"{_mr([r['load_before'][0] for r in runs])} | {op('get', 'p99')} | "
            f"{op('incr', 'p50')} | {op('incr', 'p99')} | {op('incr', 'p999')} | "
            f"{op('cas', 'p99')} | {op('put', 'p99')} | "
            f"{_mr([100 * _unavailable(r['ops']['incr']) for r in runs])} | "
            f"{_mr([100 * r['requests_failed'] / r['requests'] for r in runs])} | "
            f"{refused}/{total} | {_causes(runs)} | {_mr([r['breaker_open_s'] for r in runs])} |"
        )
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.state_sqlite")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the grid, appending one JSON line per run")
    r.add_argument("--dir", required=True, help="where the state files go (local disk)")
    r.add_argument("--out", required=True)
    r.add_argument("--variants", nargs="+", default=["kit"], choices=VARIANTS)
    r.add_argument("--procs", nargs="+", type=int, default=[2, 4, 8])
    r.add_argument("--rates", nargs="+", type=int, default=[50, 200, 1000])
    r.add_argument("--timeouts", nargs="+", type=int, default=[50, 100, 250])
    r.add_argument("--duration", type=float, default=40.0, help="seconds per run")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument(
        "--no-breaker",
        action="store_true",
        help="never open the guard's breaker: the store's own failures only",
    )
    p = sub.add_parser("report", help="tables from a results file")
    p.add_argument("path")
    w = sub.add_parser("worker", help=argparse.SUPPRESS)
    w.add_argument("spec")
    args = parser.parse_args(argv)
    if args.cmd == "run":
        return run(args)
    if args.cmd == "report":
        return report(args.path)
    return worker(args.spec)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
