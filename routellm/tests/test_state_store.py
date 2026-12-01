"""The state store contract on the memory backend, bare and behind its guard."""

import asyncio
import threading

import pytest
import pytest_asyncio

from routellm.state import GuardedStore, MemoryStore, StateUnavailable
from routellm.tests.state_contract import StateStoreContract


def _bare():
    return MemoryStore()


def _guarded():
    return GuardedStore(MemoryStore(), backend="memory", prefix="gw/", timeout_ms=1000)


class TestMemoryContract(StateStoreContract):
    @pytest_asyncio.fixture(params=[_bare, _guarded], ids=["bare", "guarded"])
    async def store(self, request):
        store = request.param()
        yield store
        await store.close()


@pytest.mark.asyncio
async def test_the_guard_namespaces_keys_under_its_prefix():
    inner = MemoryStore()
    store = GuardedStore(inner, backend="memory", prefix="gw/")
    await store.put("cool/a", b"x")
    assert await inner.list("") == ["gw/cool/a"]
    assert await store.list("cool/") == ["cool/a"]
    assert set(await store.get_many(["cool/a"])) == {"cool/a"}


@pytest.mark.asyncio
async def test_a_closed_memory_store_is_unavailable():
    store = MemoryStore()
    await store.put("a", b"x")
    await store.close()
    with pytest.raises(StateUnavailable):
        await store.get("a")


def test_increments_from_several_threads_land_exactly():
    store = MemoryStore()

    def worker():
        async def run():
            for _ in range(200):
                await store.incr("c", 1)

        asyncio.run(run())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert asyncio.run(store.get("c")) == b"1600"


def test_bounded_increments_from_several_threads_stop_at_the_ceiling():
    store = MemoryStore()
    applied = []

    def worker():
        async def run():
            for _ in range(50):
                _, ok = await store.incr("c", 1, ceiling=120)
                applied.append(ok)

        asyncio.run(run())

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert applied.count(True) == 120
    assert asyncio.run(store.get("c")) == b"120"


def test_memory_declares_itself_atomic():
    assert MemoryStore.atomic is True
