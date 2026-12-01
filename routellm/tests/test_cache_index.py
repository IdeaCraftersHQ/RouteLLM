"""The semantic lookup searches an in-memory index of one isolation scope.

Complexity is asserted structurally: how many vectors a lookup compares
and how many rows it reads from the store, never wall-clock time. A
second `Cache` on the same file has its own index and its own
connections, exactly as another worker process would, so the
cross-connection tests are the multi-worker claims.
"""

import numpy as np

from routellm import cache_store
from routellm.caching import Cache, CacheConfig, cache_namespace

ALICE_A = cache_namespace("alice", "a")
ALICE_B = cache_namespace("alice", "b")
CTX = {"_context": "c"}
DIM = 64


def _vec(i, near=False):
    v = np.zeros(DIM, dtype=np.float32)
    v[i % DIM] = 1.0
    v[(i // DIM) % DIM] += 0.5 if i >= DIM else 0.0
    if near:
        v[(i + 1) % DIM] += 0.05
    return v


def _embedder():
    """`text` is `"<n>"` or `"<n>~"`: vector n, or a close neighbour of it."""

    def embed(text):
        near = text.endswith("~")
        return _vec(int(text.rstrip("~")), near)

    return embed


def _cache(tmp_path, **config):
    config = {"semantic_threshold": 0.99, **config}
    cache = Cache(
        CacheConfig(enabled=True, db_path=str(tmp_path / "c.db"), semantic_enabled=True, **config)
    )
    cache._get_embedding = _embedder()
    return cache


def _put(cache, n, ns=ALICE_A, params=CTX, answer=None):
    cache.put(str(n), "m", params, {"answer": answer if answer is not None else n}, namespace=ns)


def _ask(cache, text, ns=ALICE_A, params=CTX):
    return cache.get(text, "m", params, namespace=ns)


# ---------------------------------------------------------------- complexity


def test_a_lookup_compares_only_the_vectors_of_its_own_scope(tmp_path):
    cache = _cache(tmp_path)
    for n in range(40):
        _put(cache, n)
    for n in range(40, 240):
        _put(cache, n, ns=ALICE_B)
        _put(cache, n, params={"_context": "other"})
        cache.put(str(n), "other-model", CTX, {"answer": n}, namespace=ALICE_A)

    assert _ask(cache, "3~") == {"answer": 3}
    assert cache.index.last_compared == 40
    assert _ask(cache, "100~") is None  # stored, but only under other scopes
    assert cache.index.last_compared == 40


def test_a_warm_lookup_reads_nothing_from_the_store_but_its_answer(tmp_path):
    cache = _cache(tmp_path)
    for n in range(300):
        _put(cache, n)

    assert _ask(cache, "999~") is None  # first lookup loads the scope
    loaded = cache.index.rows_loaded
    assert loaded == 300

    for _ in range(10):
        assert _ask(cache, "999~") is None
        assert cache.index.last_compared == 300
    assert _ask(cache, "7~") == {"answer": 7}
    assert cache.index.rows_loaded == loaded


def test_new_writes_are_read_once_not_per_lookup(tmp_path):
    cache = _cache(tmp_path)
    for n in range(50):
        _put(cache, n)
    _ask(cache, "999~")
    for n in range(50, 60):
        _put(cache, n)
    _ask(cache, "999~")
    _ask(cache, "999~")
    assert cache.index.rows_loaded == 60
    assert cache.index.last_compared == 60


def test_the_best_match_wins_not_the_first_stored(tmp_path):
    cache = _cache(tmp_path, semantic_threshold=0.1)
    first, best = _vec(1), _vec(2)
    query = best + 0.2 * first
    vectors = {"first": first, "best": best, "query": query}
    cache._get_embedding = lambda text: vectors[text]
    cache.put("first", "m", CTX, {"answer": "first"}, namespace=ALICE_A)
    cache.put("best", "m", CTX, {"answer": "best"}, namespace=ALICE_A)
    assert cache.get("query", "m", CTX, namespace=ALICE_A) == {"answer": "best"}


def test_vectors_of_another_dimension_are_never_compared(tmp_path):
    cache = _cache(tmp_path)
    _put(cache, 1)
    cache._get_embedding = lambda text: np.ones(8, dtype=np.float32)
    assert _ask(cache, "1") is not None  # exact hit still served
    assert _ask(cache, "anything") is None
    assert cache.index.last_compared == 0


# ---------------------------------------------------------------- other connections


def test_an_entry_written_by_another_worker_is_found(tmp_path):
    a, b = _cache(tmp_path), _cache(tmp_path)
    _put(a, 1)
    assert _ask(a, "2~") is None  # a's index holds the scope now
    _put(b, 2)
    assert _ask(a, "2~") == {"answer": 2}


def test_an_entry_another_worker_evicts_is_never_served(tmp_path):
    a = _cache(tmp_path)
    b = _cache(tmp_path, max_entries=2)
    _put(a, 1)
    _put(a, 2)
    assert _ask(a, "1~") == {"answer": 1}
    assert _ask(a, "2~") == {"answer": 2}  # 1 is now least recently used
    _put(b, 3)

    assert _ask(a, "1~") is None
    assert _ask(a, "2~") == {"answer": 2}
    assert a.index.held() == 2  # 1 is gone from memory too


def test_a_namespace_another_worker_invalidates_is_never_served(tmp_path):
    a, b = _cache(tmp_path), _cache(tmp_path)
    _put(a, 1)
    _put(a, 1, ns=ALICE_B)
    assert _ask(a, "1~") == {"answer": 1}

    assert b.invalidate_namespace(ALICE_A) == 1

    assert _ask(a, "1~") is None
    assert _ask(a, "1~", ns=ALICE_B) == {"answer": 1}
    assert a.index.held() == 1


def test_a_rewritten_entry_serves_its_new_answer(tmp_path):
    a, b = _cache(tmp_path), _cache(tmp_path)
    _put(a, 1, answer="old")
    assert _ask(a, "1~") == {"answer": "old"}
    _put(b, 1, answer="new")
    assert _ask(a, "1~") == {"answer": "new"}
    assert a.index.held() == 1


def test_an_index_that_missed_too_many_deletions_starts_over(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_store, "DELETE_LOG_KEEP", 3)
    a, b = _cache(tmp_path), _cache(tmp_path)
    for n in range(10):
        _put(a, n)
    assert _ask(a, "0~") == {"answer": 0}
    assert b.invalidate_namespace(ALICE_A) == 10  # the log keeps only the last 3
    _put(b, 5)

    assert _ask(a, "0~") is None
    assert a.index.resets == 1
    assert _ask(a, "5~") == {"answer": 5}
    assert a.index.held() == 1


def test_an_expired_entry_is_never_served_semantically_and_is_removed(tmp_path):
    clock = [1_000_000.0]
    cache = _cache(tmp_path, ttl_seconds=60)
    cache._now = lambda: clock[0]
    _put(cache, 1)
    assert _ask(cache, "1~") == {"answer": 1}
    clock[0] += 61
    assert _ask(cache, "1~") is None
    other = _cache(tmp_path, ttl_seconds=10**9)
    assert _ask(other, "1") is None  # the row itself is gone


def test_the_index_never_holds_more_than_the_store(tmp_path):
    cache = _cache(tmp_path, max_entries=20)
    for n in range(200):
        _put(cache, n)
        _ask(cache, f"{n}~")
        assert cache.index.held() <= 20
    assert cache.index.allocated() <= 2 * 20 + cache_store.COMPACT_SLACK
