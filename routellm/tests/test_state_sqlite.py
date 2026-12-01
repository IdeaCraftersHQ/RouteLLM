"""The state store contract on the `sqlite` backend, bare and behind its guard.

Needs the `state` extra (kit); skipped without it, failed when
`ROUTELLM_REQUIRE` lists `state`. The cross-process cases and the app
are in `test_state_sqlite_shared.py`.
"""

import asyncio
import sqlite3
import threading
import time

import pytest
import pytest_asyncio

from routellm.state import GuardedStore, StateConfig, StateUnavailable, build_state_store
from routellm.tests.state_contract import StateStoreContract

pytestmark = pytest.mark.needs("state")


def _open(path, **kwargs):
    from routellm.state.kit import SqliteStore

    return SqliteStore(path, **kwargs)


@pytest.fixture
def db(tmp_path):
    return tmp_path / "state.db"


class TestSqliteContract(StateStoreContract):
    @pytest_asyncio.fixture(params=["bare", "guarded"])
    async def store(self, request, db):
        inner = _open(db, busy_timeout_ms=1000)
        if request.param == "bare":
            store = inner
        else:
            store = GuardedStore(inner, backend="sqlite", prefix="gw/", timeout_ms=1000)
        yield store
        await store.close()


# -- kit's corners, held to the gateway's contract --------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl", [1e-12, 1e-6, 0.0004])
async def test_a_tiny_positive_ttl_still_expires(db, ttl):
    # kit reads a TTL that rounds to zero as "no expiry" in cas and incr.
    store = _open(db)
    assert await store.cas("c", None, b"x", ttl_s=ttl)
    assert await store.incr("n", 1, ttl_s=ttl) == (1, True)
    await store.put("p", b"x", ttl_s=ttl)
    await asyncio.sleep(0.01)
    assert await store.get_many(["c", "n", "p"]) == {}
    await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl", [0, -1, -0.5, float("nan")])
async def test_a_ttl_that_is_not_positive_is_refused_everywhere(db, ttl):
    store = _open(db)
    with pytest.raises(ValueError):
        await store.put("a", b"x", ttl_s=ttl)
    with pytest.raises(ValueError):
        await store.cas("a", None, b"x", ttl_s=ttl)
    with pytest.raises(ValueError):
        await store.incr("a", 1, ttl_s=ttl)
    assert await store.list("") == []
    await store.close()


@pytest.mark.asyncio
async def test_an_infinite_ttl_never_expires(db):
    store = _open(db)
    await store.put("a", b"x", ttl_s=float("inf"))
    assert await store.cas("b", None, b"y", ttl_s=float("inf"))
    assert await store.get_many(["a", "b"]) == {"a": b"x", "b": b"y"}
    await store.close()


@pytest.mark.asyncio
async def test_list_sorts_by_code_point(db):
    store = _open(db)
    for key in ("b", "a/b", "Z", "é", "a0", "a"):
        await store.put(key, b"")
    assert await store.list("") == ["Z", "a", "a/b", "a0", "b", "é"]
    assert await store.list("a") == ["a", "a/b", "a0"]
    await store.close()


@pytest.mark.asyncio
async def test_keys_are_str(db):
    store = _open(db)
    with pytest.raises(TypeError):
        await store.get(b"a")
    with pytest.raises(TypeError):
        await store.get_many([b"a"])
    await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ceiling", [2**70, -(2**70)])
async def test_a_ceiling_beyond_64_bits_bounds_like_memory(db, ceiling):
    from routellm.state import MemoryStore

    store, memory = _open(db), MemoryStore()
    for target in (store, memory):
        await target.incr("c", 5)
    assert await store.incr("c", 1, ceiling=ceiling) == await memory.incr("c", 1, ceiling=ceiling)
    assert await store.incr("c", -1, ceiling=ceiling) == await memory.incr("c", -1, ceiling=ceiling)
    await store.close()


@pytest.mark.asyncio
async def test_a_closed_store_is_unavailable(db):
    store = _open(db)
    await store.put("a", b"x")
    await store.close()
    await store.close()
    with pytest.raises(StateUnavailable):
        await store.get("a")


@pytest.mark.asyncio
async def test_the_file_keeps_state_across_opens(db):
    store = _open(db)
    await store.incr("c", 3)
    await store.close()
    store = _open(db)
    assert await store.incr("c", 1) == (4, True)
    await store.close()


class Ticker:
    """Counts event-loop turns while a call is awaited."""

    def __init__(self):
        self.ticks = 0

    async def __aenter__(self):
        async def tick():
            while True:
                await asyncio.sleep(0.005)
                self.ticks += 1

        self.task = asyncio.create_task(tick())
        return self

    async def __aexit__(self, *exc):
        self.task.cancel()


@pytest.fixture
def locked(db):
    """Another connection holding the file's write lock until the test releases it."""
    asyncio.run(_open(db).close())  # create the file and its schema
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    yield holder
    if holder.in_transaction:
        holder.execute("ROLLBACK")
    holder.close()


@pytest.mark.asyncio
async def test_a_locked_file_fails_within_the_busy_timeout_and_changes_nothing(db, locked):
    # The guard's timeout well above the busy timeout, so the store's own
    # failure is what the caller sees even on a loaded host.
    store = GuardedStore(_open(db, busy_timeout_ms=100), backend="sqlite", timeout_ms=2000)
    async with Ticker() as ticker:
        with pytest.raises(StateUnavailable, match="locked"):
            await store.incr("c", 1)
    # The loop kept running while the call waited for the lock.
    assert ticker.ticks >= 5
    locked.execute("ROLLBACK")
    assert await store.get("c") is None
    assert await store.incr("c", 1) == (1, True)
    await store.close()


@pytest.mark.asyncio
async def test_a_call_past_the_guard_timeout_fails_without_stalling_the_loop(db, locked):
    store = GuardedStore(_open(db, busy_timeout_ms=2000), backend="sqlite", timeout_ms=100)
    started = time.monotonic()
    async with Ticker() as ticker:
        with pytest.raises(StateUnavailable, match="timed out"):
            await store.incr("c", 1)
    assert time.monotonic() - started < 1.0
    assert ticker.ticks >= 5
    locked.execute("ROLLBACK")
    await store.close()


def test_the_busy_timeout_sits_inside_the_guard_timeout():
    from routellm.state.kit import busy_timeout_ms

    assert busy_timeout_ms(50) == 37
    assert busy_timeout_ms(1) == 1


def test_a_new_file_another_worker_is_setting_up_still_opens(tmp_path):
    # Workers starting together race to set up a new file; one that finds
    # it locked waits for kit's default, not the short busy timeout.
    db = tmp_path / "state.db"
    db.touch(mode=0o600)
    holder = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
    holder.execute("BEGIN IMMEDIATE")
    release = threading.Timer(0.3, lambda: holder.execute("ROLLBACK"))
    release.start()
    try:
        store = _open(db, busy_timeout_ms=5)
    finally:
        release.join()
        holder.close()
    assert asyncio.run(store.incr("c", 1)) == (1, True)
    asyncio.run(store.close())


def test_calls_from_several_threads_each_with_its_own_loop_land_exactly(db):
    store = _open(db, busy_timeout_ms=5000)

    def worker():
        async def run():
            for _ in range(100):
                await store.incr("c", 1)

        asyncio.run(run())

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert asyncio.run(store.get("c")) == b"600"
    asyncio.run(store.close())


# -- registry ------------------------------------------------------------------


def test_sqlite_declares_itself_atomic():
    from routellm.state.kit import SqliteStore

    assert SqliteStore.atomic is True


@pytest.mark.asyncio
async def test_the_registry_builds_a_guarded_sqlite_store(tmp_path):
    config = StateConfig(backend="sqlite", path=str(tmp_path / "s" / "state.db"), timeout_ms=40)
    store = build_state_store(config, holders=["payment_budget", "sticky_floor"])
    assert (store.backend, store.atomic, store.timeout_s) == ("sqlite", True, 0.04)
    await store.put("a", b"x")
    assert await store.inner.list("") == ["routellm/a"]
    await store.close()
