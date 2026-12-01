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
    # A TTL below kit's resolution must not read as "no expiry" in cas and incr.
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
        with pytest.raises(StateUnavailable, match="locked") as failure:
            await store.incr("c", 1)
    # The loop kept running while the call waited for the lock.
    assert ticker.ticks >= 5
    # The lock was never taken, so the caller may repeat the call as is.
    assert failure.value.unchanged is True
    locked.execute("ROLLBACK")
    assert await store.get("c") is None
    assert await store.incr("c", 1) == (1, True)
    await store.close()


@pytest.mark.asyncio
async def test_every_write_that_finds_the_file_locked_says_it_changed_nothing(db, locked):
    store = _open(db, busy_timeout_ms=20)
    writes = (
        lambda: store.put("a", b"x"),
        lambda: store.put("a", b"x", ttl_s=60),
        lambda: store.delete("a"),
        lambda: store.cas("a", None, b"x"),
        lambda: store.cas("a", b"x", b"y", ttl_s=60),
        lambda: store.incr("c", 1, ceiling=10),
    )
    for write in writes:
        with pytest.raises(StateUnavailable, match="locked") as failure:
            await write()
        assert failure.value.unchanged is True
    locked.execute("ROLLBACK")
    assert await store.list("") == []
    await store.close()


def _kit_error(sql):
    """kit's error for a statement that fails on a plain connection, cause attached."""
    from hop_top_kit import kv

    conn = sqlite3.connect(":memory:")
    try:
        try:
            conn.execute(sql)
        except sqlite3.Error as err:
            try:
                raise kv.KvError(f"sqlite kv: {err}") from err
            except kv.KvError as exc:
                return exc
    finally:
        conn.close()
    raise AssertionError("the statement did not fail")


def test_only_a_lock_failure_counts_as_changing_nothing(db, locked):
    from hop_top_kit import kv

    from routellm.state.kit import _never_took_the_lock

    # Any failure other than the lock may come after the write.
    assert _never_took_the_lock(_kit_error("SELECT * FROM missing")) is False
    assert _never_took_the_lock(kv.KvError("no cause")) is False
    # The lock, as kit raises it.
    busy = sqlite3.connect(db, timeout=0, isolation_level=None)
    try:
        with pytest.raises(sqlite3.OperationalError) as err:
            busy.execute("BEGIN IMMEDIATE")
    finally:
        busy.close()
    try:
        raise kv.KvError(str(err.value)) from err.value
    except kv.KvError as exc:
        assert _never_took_the_lock(exc) is True


@pytest.mark.asyncio
async def test_a_call_queued_when_the_guard_gives_up_never_runs(db, locked):
    # One call is running (waiting for the lock), a second is queued
    # behind it on the store's thread; the guard gives up on both.
    inner = _open(db, busy_timeout_ms=5000)
    store = GuardedStore(inner, backend="sqlite", timeout_ms=100)
    running = asyncio.create_task(store.incr("running", 1))
    await asyncio.sleep(0.02)
    queued = asyncio.create_task(store.incr("queued", 1))
    for task in (running, queued):
        with pytest.raises(StateUnavailable, match="timed out") as failure:
            await task
        # The guard cannot tell the two apart: both outcomes are unknown.
        assert failure.value.unchanged is False
    locked.execute("ROLLBACK")
    # The next call runs after whatever was left on the thread.
    assert await inner.get_many(["running", "queued"]) == {"running": b"1"}
    # The running call applied after its caller gave up; the queued one was dropped.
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
    # it locked waits for setup, not just the short busy timeout.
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
