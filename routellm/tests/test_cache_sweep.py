"""Expired rows leave the disk on a timer, not only when read or written over.

The cache holds private prompt and response text; an entry past its
lifetime is never served, and the sweep makes sure it is not kept
either, in a store that is only read. A pass is bounded, a pass with
nothing to do takes no write lock, and several processes sweeping one
file lose nothing.
"""

import asyncio
import multiprocessing
import sqlite3
import sys
import time

import numpy as np
import pytest

from routellm import cache_store, cache_sweep
from routellm.caching import Cache, CacheConfig, cache_namespace

NS = cache_namespace("alice", "a")
TTL = 60


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def _cache(db, clock=None, **config):
    cache = Cache(CacheConfig(enabled=True, db_path=str(db), ttl_seconds=TTL, **config))
    if clock is not None:
        cache._now = clock
    return cache


def _count(db, where="1", args=()):
    conn = sqlite3.connect(db)
    try:
        return conn.execute(
            f"SELECT count(*) FROM completion_cache WHERE {where}", args
        ).fetchone()[0]
    finally:
        conn.close()


def _put(cache, prompt):
    cache.put(prompt, "m", {}, {"answer": prompt}, namespace=NS)


def _get(cache, prompt):
    return cache.get(prompt, "m", {}, namespace=NS)


# ---------------------------------------------------------------- Cache.sweep


def test_a_read_only_store_keeps_no_expired_row_after_a_sweep(tmp_path):
    db = tmp_path / "c.db"
    clock = Clock()
    cache = _cache(db, clock)
    for i in range(30):
        _put(cache, f"old{i}")
    clock.now += TTL // 2
    _put(cache, "live")
    clock.now += TTL // 2 + 1  # the old rows have expired, `live` has not
    before = _count(db, "prompt LIKE 'old%'")
    for _ in range(5):  # reads only, of live entries and of misses
        assert _get(cache, "live") == {"answer": "live"}
        assert _get(cache, "missing") is None
    assert _count(db, "prompt LIKE 'old%'") == before > 0

    assert cache.sweep() == before

    assert _count(db, "prompt LIKE 'old%'") == 0
    assert _get(cache, "live") == {"answer": "live"}
    assert cache.stats()["entries"] == 1 == _count(db)


def test_a_pass_is_bounded_and_deletes_in_small_transactions(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_store, "EXPIRE_BATCH", 10)
    monkeypatch.setattr(cache_store, "SWEEP_LIMIT", 25)
    db = tmp_path / "c.db"
    clock = Clock()
    cache = _cache(db, clock)
    for i in range(60):
        _put(cache, f"old{i}")
    clock.now += TTL + 1
    limits = []
    real = cache_store.sweep_batch

    def spy(conn, cutoff, limit):
        limits.append(limit)
        return real(conn, cutoff, limit)

    monkeypatch.setattr(cache_store, "sweep_batch", spy)

    assert cache.sweep() == 25
    assert _count(db) == 35
    assert limits and max(limits) <= 10
    assert [cache.sweep() for _ in range(3)] == [25, 10, 0]
    assert _count(db) == 0


def test_a_sweep_with_nothing_to_do_takes_no_write_lock(tmp_path):
    db = tmp_path / "c.db"
    cache = _cache(db)
    _put(cache, "live")
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        start = time.monotonic()
        assert cache.sweep() == 0
        assert time.monotonic() - start < 2  # the busy timeout is 10 s
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def test_unexpired_rows_are_never_swept(tmp_path):
    db = tmp_path / "c.db"
    clock = Clock()
    cache = _cache(db, clock)
    _put(cache, "old")
    clock.now += TTL // 2
    _put(cache, "young")
    clock.now += TTL // 2 + 1
    assert cache.sweep() == 1
    assert _get(cache, "young") == {"answer": "young"}


def test_a_disabled_cache_sweeps_nothing(tmp_path):
    cache = Cache(CacheConfig(enabled=False, db_path=str(tmp_path / "c.db")))
    assert cache.sweep() == 0
    assert not (tmp_path / "c.db").exists()


def test_the_index_drops_swept_entries_like_evicted_ones(tmp_path):
    db = tmp_path / "c.db"
    clock = Clock()
    cache = _cache(db, clock, semantic_enabled=True, semantic_threshold=0.99)
    cache._get_embedding = lambda text: np.eye(8, dtype=np.float32)[int(text[-1])]
    for i in range(4):
        cache.put(f"p{i}", "m", {"_context": "c"}, {"answer": i}, namespace=NS)
    assert cache.get("q0", "m", {"_context": "c"}, namespace=NS) == {"answer": 0}
    assert cache.index.held() == 4
    clock.now += TTL + 1

    assert cache.sweep() == 4

    assert cache.get("q1", "m", {"_context": "c"}, namespace=NS) is None
    assert cache.index.held() == 0
    assert cache.index.resets == 0


def _sweeper(db, rounds):
    cache = Cache(CacheConfig(enabled=True, db_path=db, ttl_seconds=TTL))
    for _ in range(rounds):
        cache.sweep()


def test_two_processes_sweeping_one_file_lose_nothing(tmp_path):
    db = tmp_path / "c.db"
    live = _cache(db)
    for i in range(50):
        _put(live, f"live{i}")
    # Written as if long ago; a write at that time expires nothing newer.
    writer = _cache(db, Clock(time.time() - 10 * TTL))
    for i in range(3000):
        _put(writer, f"old{i}")
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_sweeper, args=(str(db), 5)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    assert _count(db, "prompt LIKE 'old%'") == 0
    assert _count(db, "prompt LIKE 'live%'") == 50
    assert all(_get(live, f"live{i}") == {"answer": f"live{i}"} for i in range(50))
    assert live.stats()["entries"] == 50


# ---------------------------------------------------------------- the timer


def test_the_timer_sweeps_until_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_sweep, "SWEEP_INTERVAL", 0.01)
    db = tmp_path / "c.db"
    clock = Clock()
    cache = _cache(db, clock)
    calls = []
    real = cache.sweep

    def counted():
        calls.append(1)
        return real()

    cache.sweep = counted

    async def scenario():
        task = cache_sweep.start(cache)
        _put(cache, "old")
        clock.now += TTL + 1
        for _ in range(500):
            if _count(db) == 0:
                break
            await asyncio.sleep(0.01)
        await cache_sweep.stop(task)
        assert task.done()
        seen = len(calls)
        await asyncio.sleep(0.1)
        return seen

    seen = asyncio.run(scenario())
    assert _count(db) == 0
    assert len(calls) == seen


def test_a_failing_pass_does_not_stop_the_timer(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_sweep, "SWEEP_INTERVAL", 0.01)
    cache = _cache(tmp_path / "c.db")
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("disk I/O error")
        return 0

    cache.sweep = flaky

    async def scenario():
        task = cache_sweep.start(cache)
        for _ in range(500):
            if len(calls) >= 3:
                break
            await asyncio.sleep(0.01)
        await cache_sweep.stop(task)

    asyncio.run(scenario())
    assert len(calls) >= 3


def test_no_timer_for_a_disabled_cache(tmp_path):
    cache = Cache(CacheConfig(enabled=False, db_path=str(tmp_path / "c.db")))

    async def scenario():
        task = cache_sweep.start(cache)
        await cache_sweep.stop(task)
        return task

    assert asyncio.run(scenario()) is None


# ---------------------------------------------------------------- the server


@pytest.fixture(scope="module")
def server():
    argv = sys.argv
    sys.argv = ["routellm.openai_server"]
    try:
        import routellm.openai_server as module
    finally:
        sys.argv = argv
    return module


def _app(server, tmp_path, monkeypatch, enabled=True):
    monkeypatch.setenv("ROUTELLM_NO_USER_CONFIG", "1")
    monkeypatch.delenv("ROUTELLM_CONFIG", raising=False)
    config = tmp_path / "config.yaml"
    config.write_text(
        "endpoints:\n"
        "  big: {model: m_big}\n"
        "  small: {model: m_small}\n"
        "tiers:\n"
        "  default: {strong: big, weak: small}\n"
        f"cache: {{enabled: {str(enabled).lower()}, db_path: c.db, ttl_seconds: {TTL}}}\n"
    )
    args = server.parse_args(["--config", str(config), "--routers", "random"])
    return server.create_app(server.ServerSettings.from_args(args))


def test_the_server_sweeps_across_a_reload_and_stops_at_shutdown(server, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(cache_sweep, "SWEEP_INTERVAL", 0.02)
    app = _app(server, tmp_path, monkeypatch)
    with TestClient(app) as client:
        task = app.state.cache_sweeper
        cache = server.CONTROLLER.cache
        assert task is not None and not task.done()

        assert client.portal.call(server.reload_config, app) is True
        assert server.CONTROLLER.cache is cache
        assert app.state.cache_sweeper is task and not task.done()

        clock = Clock(time.time() - 10 * TTL)
        cache._now = clock
        _put(cache, "old")
        cache._now = time.time
        deadline = time.monotonic() + 10
        while _count(tmp_path / "c.db") and time.monotonic() < deadline:
            time.sleep(0.02)
        assert _count(tmp_path / "c.db") == 0
    assert task.done()
    assert app.state.cache_sweeper is None


def test_the_server_runs_no_sweeper_without_a_cache(server, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    app = _app(server, tmp_path, monkeypatch, enabled=False)
    with TestClient(app):
        assert app.state.cache_sweeper is None
