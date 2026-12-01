"""A cache hit never waits on the write lock; its use reaches the file later.

A hit only notes its key in memory. The uses are written in short
batches: on a timer, inside the process's next write (before it evicts),
early when many are pending, and at shutdown. The pending set is
bounded, coalesces repeated hits, survives a failed flush, and never
brings back an entry deleted in the meantime.
"""

import asyncio
import sqlite3
import sys
import threading
import time

import pytest

from routellm import cache_recency, cache_sweep
from routellm.caching import Cache, CacheConfig, cache_namespace

NS = cache_namespace("alice", "a")


def _cache(db, **config):
    return Cache(CacheConfig(enabled=True, db_path=str(db), **config))


def _put(cache, prompt, ns=NS):
    cache.put(prompt, "m", {}, {"answer": prompt}, namespace=ns)


def _get(cache, prompt, ns=NS):
    return cache.get(prompt, "m", {}, namespace=ns)


def _key(cache, prompt, ns=NS):
    return cache._get_key(prompt, "m", {}, ns)


def _used(db):
    """`prompt -> last_used`, read from the file by another connection."""
    conn = sqlite3.connect(db)
    try:
        return dict(conn.execute("SELECT prompt, last_used FROM completion_cache"))
    finally:
        conn.close()


def _clock(db):
    conn = sqlite3.connect(db)
    try:
        return conn.execute("SELECT clock FROM cache_meta").fetchone()[0]
    finally:
        conn.close()


def _meta(db):
    """Counters kept by the triggers, and the rows actually there."""
    conn = sqlite3.connect(db)
    try:
        entries, deleted = conn.execute("SELECT entries, deleted FROM cache_meta").fetchone()
        rows = conn.execute("SELECT count(*) FROM completion_cache").fetchone()[0]
        return entries, deleted, rows
    finally:
        conn.close()


class Locked:
    """Another process's write in progress: holds the write lock."""

    def __init__(self, db):
        self.conn = sqlite3.connect(db, isolation_level=None)

    def __enter__(self):
        self.conn.execute("BEGIN IMMEDIATE")
        return self

    def __exit__(self, *exc):
        self.conn.execute("ROLLBACK")
        self.conn.close()


# ---------------------------------------------------------------- the hit path


def test_a_hit_returns_while_another_process_holds_the_write_lock(tmp_path):
    db = tmp_path / "c.db"
    cache = _cache(db)
    _put(cache, "a")
    with Locked(db):
        start = time.monotonic()
        assert _get(cache, "a") == {"answer": "a"}
        assert time.monotonic() - start < 2  # the busy timeout is 10 s
    assert _key(cache, "a") in cache.recency


def test_a_hit_is_written_to_the_file_only_by_a_flush(tmp_path):
    db = tmp_path / "c.db"
    cache = _cache(db)
    _put(cache, "a")
    _put(cache, "b")
    before = _used(db)
    assert _get(cache, "a") == {"answer": "a"}
    assert _used(db) == before

    assert cache.flush_recency() == 1

    after = _used(db)
    assert after["a"] > before["b"] > before["a"]
    assert len(cache.recency) == 0


def test_repeated_hits_coalesce_to_the_latest(tmp_path):
    db = tmp_path / "c.db"
    cache = _cache(db)
    for p in ("a", "b", "c"):
        _put(cache, p)
    clock = _clock(db)
    for p in ("a", "b", "a", "a"):
        _get(cache, p)
    assert len(cache.recency) == 2

    assert cache.flush_recency() == 2

    used = _used(db)
    assert used["a"] > used["b"] > used["c"]
    assert _clock(db) == clock + 2


def test_a_flush_with_nothing_pending_takes_no_write_lock(tmp_path):
    db = tmp_path / "c.db"
    cache = _cache(db)
    _put(cache, "a")
    with Locked(db):
        start = time.monotonic()
        assert cache.flush_recency() == 0
        assert time.monotonic() - start < 2


def test_a_flush_writes_in_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_recency, "FLUSH_BATCH", 7)
    db = tmp_path / "c.db"
    cache = _cache(db)
    for i in range(20):
        _put(cache, f"p{i}")
    for i in range(20):
        _get(cache, f"p{i}")
    sizes = []
    real = cache_recency.apply

    def spy(conn, keys):
        sizes.append(len(keys))
        return real(conn, keys)

    monkeypatch.setattr(cache_recency, "apply", spy)
    assert cache.flush_recency() == 20
    assert sizes == [7, 7, 6]
    used = _used(db)
    assert [used[f"p{i}"] for i in range(20)] == sorted(used[f"p{i}"] for i in range(20))


# ---------------------------------------------------------------- eviction


def test_this_process_never_evicts_an_entry_it_served_but_has_not_flushed(tmp_path):
    db = tmp_path / "c.db"
    cache = _cache(db, max_entries=3)
    for p in ("a", "b", "c"):
        _put(cache, p)
    _get(cache, "a")  # pending only
    assert _key(cache, "a") in cache.recency

    _put(cache, "d")

    assert _get(cache, "b") is None
    assert all(_get(cache, p) for p in ("a", "c", "d"))


def test_eviction_order_across_a_flush_boundary(tmp_path):
    db = tmp_path / "c.db"
    cache = _cache(db, max_entries=3)
    for p in ("a", "b", "c"):
        _put(cache, p)
    _get(cache, "a")
    cache.flush_recency()
    _get(cache, "b")  # after the flush: still pending at the next write

    _put(cache, "d")  # c is the least recently used
    assert set(_used(db)) == {"a", "b", "d"}
    _put(cache, "e")  # then a: flushed before b was used
    assert set(_used(db)) == {"b", "d", "e"}


# ---------------------------------------------------------------- bounds and failures


def test_the_pending_set_is_bounded_and_a_hit_never_waits_for_room(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_recency, "MAX_PENDING", 8)
    db = tmp_path / "c.db"
    cache = _cache(db)
    for i in range(30):
        _put(cache, f"p{i}")
    with Locked(db):  # no flush can finish
        start = time.monotonic()
        for i in range(30):
            assert _get(cache, f"p{i}") == {"answer": f"p{i}"}
            assert len(cache.recency) <= 8
        assert time.monotonic() - start < 2
        # The newest uses are the ones kept.
        assert all(_key(cache, f"p{i}") in cache.recency for i in range(22, 30))
        assert cache.recency.dropped == 22


def test_a_half_full_pending_set_is_flushed_early_in_the_background(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_recency, "MAX_PENDING", 8)
    db = tmp_path / "c.db"
    cache = _cache(db)
    for i in range(4):
        _put(cache, f"p{i}")
    before = _used(db)
    for i in range(4):
        _get(cache, f"p{i}")
    deadline = time.monotonic() + 10
    while _used(db) == before and time.monotonic() < deadline:
        time.sleep(0.01)
    assert all(_used(db)[f"p{i}"] > before["p3"] for i in range(4))


def test_a_failed_flush_keeps_its_uses_for_the_next(tmp_path, monkeypatch):
    db = tmp_path / "c.db"
    cache = _cache(db)
    _put(cache, "a")
    _put(cache, "b")
    _get(cache, "a")
    real = cache_recency.apply
    calls = []

    def flaky(conn, keys):
        calls.append(list(keys))
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(conn, keys)

    monkeypatch.setattr(cache_recency, "apply", flaky)
    before = _used(db)
    with pytest.raises(sqlite3.OperationalError):
        cache.flush_recency()
    assert _used(db) == before
    _get(cache, "b")  # a newer use than the one given back

    assert cache.flush_recency() == 2
    used = _used(db)
    assert used["b"] > used["a"] > before["b"]


def test_a_failed_write_gives_its_pending_uses_back(tmp_path, monkeypatch):
    db = tmp_path / "c.db"
    cache = _cache(db)
    _put(cache, "a")
    _get(cache, "a")
    monkeypatch.setattr(cache, "_get_scope", lambda params: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _put(cache, "b")
    assert _key(cache, "a") in cache.recency


# ---------------------------------------------------------------- deleted entries


@pytest.mark.parametrize("how", ["invalidated", "expired", "evicted"])
def test_a_use_of_an_entry_deleted_since_is_dropped(tmp_path, how):
    db = tmp_path / "c.db"
    now = [1_000_000.0]
    cache = _cache(db, ttl_seconds=60, max_entries=2)
    cache._now = lambda: now[0]
    other = cache_namespace("bob", "a")
    _put(cache, "a")
    _put(cache, "z", other)
    _get(cache, "a")
    deleted_before = _meta(db)[1]
    if how == "invalidated":
        cache.invalidate_namespace(NS)
    elif how == "expired":
        now[0] += 61
        assert cache.sweep() == 2
    else:
        # Another worker writes two newer entries; `a` is evicted there.
        writer = _cache(db, max_entries=2)
        _put(writer, "x", other)
        _put(writer, "y", other)
    assert "a" not in _used(db)
    deleted = _meta(db)[1]

    cache.flush_recency()

    assert "a" not in _used(db)
    assert _get(cache, "a") is None
    entries, now_deleted, rows = _meta(db)
    assert entries == rows
    assert now_deleted == deleted > deleted_before


# ---------------------------------------------------------------- the timer


def test_the_timer_writes_hits_and_stop_writes_the_rest(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_recency, "FLUSH_INTERVAL", 0.01)
    db = tmp_path / "c.db"
    cache = _cache(db)
    _put(cache, "a")
    _put(cache, "b")
    before = _used(db)

    async def scenario():
        task = cache_sweep.start(cache)
        _get(cache, "a")
        for _ in range(500):
            if _used(db)["a"] != before["a"]:
                break
            await asyncio.sleep(0.01)
        assert _used(db)["a"] > before["b"]
        monkeypatch.setattr(cache_recency, "FLUSH_INTERVAL", 3600)
        await asyncio.sleep(0.05)  # the loop now sleeps for an hour
        _get(cache, "b")
        await cache_sweep.stop(task)

    asyncio.run(scenario())
    used = _used(db)
    assert used["b"] > used["a"]
    assert len(cache.recency) == 0


def test_a_failing_flush_does_not_stop_the_timer(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_recency, "FLUSH_INTERVAL", 0.01)
    cache = _cache(tmp_path / "c.db")
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return 0

    cache.flush_recency = flaky

    async def scenario():
        task = cache_sweep.start(cache)
        for _ in range(500):
            if len(calls) >= 3:
                break
            await asyncio.sleep(0.01)
        await cache_sweep.stop(task)

    asyncio.run(scenario())
    assert len(calls) >= 3


def test_a_disabled_cache_records_and_flushes_nothing(tmp_path):
    cache = Cache(CacheConfig(enabled=False, db_path=str(tmp_path / "c.db")))
    assert _get(cache, "a") is None
    assert cache.flush_recency() == 0
    assert len(cache.recency) == 0
    assert not (tmp_path / "c.db").exists()


def test_concurrent_hits_and_flushes_lose_no_distinct_key(tmp_path):
    db = tmp_path / "c.db"
    cache = _cache(db)
    for i in range(50):
        _put(cache, f"p{i}")
    before = _used(db)
    stop = threading.Event()

    def flusher():
        while not stop.is_set():
            cache.flush_recency()

    th = threading.Thread(target=flusher)
    th.start()
    try:
        for i in range(50):
            _get(cache, f"p{i}")
    finally:
        stop.set()
        th.join()
    cache.flush_recency()
    used = _used(db)
    assert all(used[f"p{i}"] > before["p49"] for i in range(50))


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


def test_the_server_keeps_pending_uses_across_a_reload_and_flushes_at_shutdown(
    server, tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(cache_recency, "FLUSH_INTERVAL", 3600)
    monkeypatch.setenv("ROUTELLM_NO_USER_CONFIG", "1")
    monkeypatch.delenv("ROUTELLM_CONFIG", raising=False)
    config = tmp_path / "config.yaml"
    config.write_text(
        "endpoints:\n"
        "  big: {model: m_big}\n"
        "  small: {model: m_small}\n"
        "tiers:\n"
        "  default: {strong: big, weak: small}\n"
        "cache: {enabled: true, db_path: c.db}\n"
    )
    args = server.parse_args(["--config", str(config), "--routers", "random"])
    app = server.create_app(server.ServerSettings.from_args(args))
    db = tmp_path / "c.db"
    with TestClient(app) as client:
        cache = server.CONTROLLER.cache
        _put(cache, "a")
        _put(cache, "b")
        before = _used(db)
        _get(cache, "a")
        assert client.portal.call(server.reload_config, app) is True
        assert server.CONTROLLER.cache is cache
        assert _key(cache, "a") in cache.recency
        assert _used(db) == before
    used = _used(db)
    assert used["a"] > used["b"]
    assert len(cache.recency) == 0
