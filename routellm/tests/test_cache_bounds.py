"""The response cache stays inside its caps, sheds expired rows, and can be emptied per namespace.

Eviction is least recently used first: a hit counts as a use. Every
statement that runs on a request's write path is checked to use an
index, so a write never scans the table.
"""

import json
import multiprocessing
import os
import sqlite3
import stat

import numpy as np
import pytest

from routellm import cache_admin, cache_store
from routellm.caching import Cache, CacheConfig, cache_namespace
from routellm.config import ConfigError
from routellm.server_config import build_cache_config

ALICE_A = cache_namespace("alice", "a")
ALICE_B = cache_namespace("alice", "b")
BOB_A = cache_namespace("bob", "a")


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def _cache(tmp_path, clock=None, **config):
    cache = Cache(CacheConfig(enabled=True, db_path=str(tmp_path / "c.db"), **config))
    if clock is not None:
        cache._now = clock
    return cache


def _count(tmp_path, where="1", args=()):
    conn = sqlite3.connect(tmp_path / "c.db")
    try:
        return conn.execute(
            f"SELECT count(*) FROM completion_cache WHERE {where}", args
        ).fetchone()[0]
    finally:
        conn.close()


def _put(cache, prompt, ns=ALICE_A, answer=None):
    cache.put(prompt, "m", {}, {"answer": answer or prompt}, namespace=ns)


def _get(cache, prompt, ns=ALICE_A):
    return cache.get(prompt, "m", {}, namespace=ns)


# ---------------------------------------------------------------- config


@pytest.mark.parametrize("key", ["max_entries", "max_bytes"])
@pytest.mark.parametrize("bad", [0, -1, "10", True, 1.5, "1MB"])
def test_caps_are_validated_strictly(key, bad):
    with pytest.raises(ConfigError, match=key):
        build_cache_config({"cache": {"enabled": True, key: bad}}, None)


def test_caps_default_to_unbounded_and_accept_whole_numbers():
    assert build_cache_config({"cache": {}}, None).max_entries is None
    built = build_cache_config({"cache": {"max_entries": 10, "max_bytes": 4096}}, None)
    assert (built.max_entries, built.max_bytes) == (10, 4096)


# ---------------------------------------------------------------- eviction


def test_entry_cap_evicts_the_least_recently_used(tmp_path):
    cache = _cache(tmp_path, max_entries=3)
    for p in ("a", "b", "c"):
        _put(cache, p)
    assert _get(cache, "a") == {"answer": "a"}  # a is now the most recent use

    _put(cache, "d")

    assert _get(cache, "b") is None
    assert [_get(cache, p) for p in ("a", "c", "d")] == [{"answer": p} for p in ("a", "c", "d")]
    assert cache.stats()["entries"] == 3 == _count(tmp_path)


def test_byte_cap_evicts_the_least_recently_used(tmp_path):
    probe = _cache(tmp_path / "probe")
    _put(probe, "a")
    size = probe.stats()["bytes"]
    assert size == len("a") + len(json.dumps({"answer": "a"}))

    cache = _cache(tmp_path, max_bytes=3 * size)
    for p in ("a", "b", "c"):
        _put(cache, p)
    _get(cache, "a")
    _put(cache, "d")

    assert _get(cache, "b") is None
    assert all(_get(cache, p) for p in ("a", "c", "d"))
    assert cache.stats()["bytes"] == 3 * size


def test_byte_cap_counts_the_stored_embedding(tmp_path):
    cache = _cache(tmp_path, semantic_enabled=True)
    cache._get_embedding = lambda text: np.ones(16, dtype=np.float32)
    cache.put("a", "m", {"_context": "c"}, {"answer": "a"}, namespace=ALICE_A)
    assert cache.stats()["bytes"] == len("a") + len(json.dumps({"answer": "a"})) + 16 * 4


def test_an_entry_larger_than_the_byte_cap_is_not_stored(tmp_path):
    cache = _cache(tmp_path, max_bytes=64)
    _put(cache, "small")
    _put(cache, "big", answer="x" * 100)
    assert _get(cache, "big") is None
    assert _get(cache, "small") == {"answer": "small"}


def test_lowering_a_cap_trims_the_store_when_it_is_opened(tmp_path):
    cache = _cache(tmp_path)
    for i in range(20):
        _put(cache, f"p{i}")
    reopened = _cache(tmp_path, max_entries=5)
    assert reopened.stats()["entries"] == 5 == _count(tmp_path)
    assert _get(reopened, "p19") is not None and _get(reopened, "p0") is None


def test_write_path_statements_use_an_index(tmp_path):
    _cache(tmp_path)
    conn = sqlite3.connect(tmp_path / "c.db")
    for sql in cache_store.WRITE_PATH_SQL:
        args = (1,) * sql.count("?")
        plan = [row[-1] for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}", args)]
        touching = [line for line in plan if "completion_cache" in line]
        assert touching, sql
        assert all("INDEX" in line or "PRIMARY KEY" in line for line in touching), (sql, plan)
    conn.close()


def test_stats_follow_rows_written_by_any_connection(tmp_path):
    cache = _cache(tmp_path)
    _put(cache, "a")
    conn = sqlite3.connect(tmp_path / "c.db")
    conn.execute(
        "INSERT INTO completion_cache (key, prompt, model, response, created_at) "
        "VALUES ('k', 'pp', 'm', 'rrr', 1)"
    )
    conn.commit()
    conn.execute("DELETE FROM completion_cache WHERE key = 'k'")
    conn.execute("UPDATE completion_cache SET response = response || 'xx'")
    conn.commit()
    conn.close()
    stats = cache.stats()
    assert stats["entries"] == 1
    assert stats["bytes"] == len("a") + len(json.dumps({"answer": "a"})) + 2


# ---------------------------------------------------------------- expiry


def test_an_expired_exact_entry_is_deleted_when_read(tmp_path):
    clock = Clock()
    cache = _cache(tmp_path, clock, ttl_seconds=60)
    _put(cache, "a")
    clock.now += 61
    assert _get(cache, "a") is None
    assert _count(tmp_path) == 0


def test_expired_rows_are_removed_in_bounded_batches_on_write(tmp_path):
    clock = Clock()
    cache = _cache(tmp_path, clock, ttl_seconds=60)
    batch = cache_store.EXPIRE_BATCH
    stale = batch * 2 + batch // 2
    for i in range(stale):
        _put(cache, f"old{i}")
    clock.now += 61

    _put(cache, "new0")
    assert _count(tmp_path) == stale - batch + 1  # one batch gone, never all at once
    _put(cache, "new1")
    _put(cache, "new2")
    assert _count(tmp_path) == 3
    assert _count(tmp_path, "prompt LIKE 'old%'") == 0


def test_unexpired_rows_survive_the_cleanup(tmp_path):
    clock = Clock()
    cache = _cache(tmp_path, clock, ttl_seconds=60)
    _put(cache, "old")
    clock.now += 30
    _put(cache, "young")
    clock.now += 31
    _put(cache, "newest")
    assert _get(cache, "old") is None
    assert _get(cache, "young") == {"answer": "young"}


# ---------------------------------------------------------------- invalidation


def test_invalidating_a_namespace_removes_only_that_namespace(tmp_path):
    cache = _cache(tmp_path)
    for ns in (ALICE_A, ALICE_B, BOB_A, ""):
        _put(cache, "p", ns)
        _put(cache, "q", ns)

    assert cache.invalidate_namespace(ALICE_A) == 2

    assert _get(cache, "p", ALICE_A) is None and _get(cache, "q", ALICE_A) is None
    for ns in (ALICE_B, BOB_A, ""):
        assert _get(cache, "p", ns) == {"answer": "p"}
    assert cache.stats()["entries"] == 6 == _count(tmp_path)


def test_invalidating_a_large_namespace_deletes_in_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_store, "INVALIDATE_BATCH", 7)
    cache = _cache(tmp_path)
    for i in range(30):
        _put(cache, f"p{i}")
    _put(cache, "keep", BOB_A)
    statements = []
    real = cache_store.invalidate_batch

    def spy(conn, namespace, limit):
        statements.append(limit)
        return real(conn, namespace, limit)

    monkeypatch.setattr(cache_store, "invalidate_batch", spy)
    assert cache.invalidate_namespace(ALICE_A) == 30
    assert statements and set(statements) == {7}
    assert _count(tmp_path) == 1


def test_cli_invalidates_one_principal_and_class(tmp_path, capsys):
    cache = _cache(tmp_path)
    _put(cache, "p", ALICE_A)
    _put(cache, "p", ALICE_B)
    db = str(tmp_path / "c.db")

    code = cache_admin.main(["--db", db, "invalidate", "--principal", "alice", "--class", "a"])

    assert code == 0
    assert "1" in capsys.readouterr().out
    assert _get(cache, "p", ALICE_A) is None
    assert _get(cache, "p", ALICE_B) == {"answer": "p"}


def test_cli_unscoped_targets_the_anonymous_unclassified_namespace(tmp_path):
    cache = _cache(tmp_path)
    _put(cache, "p", "")
    _put(cache, "p", cache_namespace(None, "a"))
    assert cache_admin.main(["--db", str(tmp_path / "c.db"), "invalidate", "--unscoped"]) == 0
    assert _get(cache, "p", "") is None
    assert _get(cache, "p", cache_namespace(None, "a")) is not None


def test_cli_refuses_an_invalidation_naming_no_namespace(tmp_path, capsys):
    _cache(tmp_path)
    with pytest.raises(SystemExit) as exc:
        cache_admin.main(["--db", str(tmp_path / "c.db"), "invalidate"])
    assert exc.value.code == 2
    assert "--unscoped" in capsys.readouterr().err


def test_cli_reports_a_missing_database_without_creating_it(tmp_path, capsys):
    db = tmp_path / "nope.db"
    assert cache_admin.main(["--db", str(db), "stats"]) == 1
    assert not db.exists()
    assert str(db) in capsys.readouterr().err


def test_cli_reads_the_database_path_from_the_config(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ROUTELLM_NO_USER_CONFIG", "1")
    cache = _cache(tmp_path)
    _put(cache, "p")
    config = tmp_path / "routellm.yaml"
    config.write_text("cache:\n  enabled: true\n  db_path: c.db\n")
    assert cache_admin.main(["--config", str(config), "stats"]) == 0
    assert json.loads(capsys.readouterr().out)["entries"] == 1


# ---------------------------------------------------------------- migration


def _old_shape(path):
    """The table and indexes as the previous release created them."""
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE completion_cache (key TEXT PRIMARY KEY, prompt TEXT, model TEXT, "
        "response TEXT, embedding BLOB, created_at INTEGER, scope TEXT, ns TEXT)"
    )
    conn.execute("CREATE INDEX idx_model ON completion_cache(model)")
    conn.execute("CREATE INDEX idx_model_scope ON completion_cache(model, scope)")
    return conn


def test_a_cache_file_in_the_previous_shape_is_migrated_in_place(tmp_path):
    path = tmp_path / "c.db"
    old = Cache(CacheConfig(enabled=False))
    conn = _old_shape(path)
    vec = np.zeros(8, dtype=np.float32)
    vec[0] = 1.0
    now = 1_000_000
    for prompt, emb in (("exact", None), ("fuzzy", vec.tobytes())):
        conn.execute(
            "INSERT INTO completion_cache VALUES (?,?,?,?,?,?,?,?)",
            (
                old._get_key(prompt, "m", {"_context": "c"}, ALICE_A),
                prompt,
                "m",
                json.dumps({"answer": prompt}),
                emb,
                now,
                Cache._get_scope({"_context": "c"}),
                ALICE_A,
            ),
        )
    conn.commit()
    conn.close()
    os.chmod(path, 0o644)

    cache = _cache(tmp_path, Clock(now + 1), semantic_enabled=True, max_entries=3)
    cache._get_embedding = lambda text: vec

    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert cache.get("exact", "m", {"_context": "c"}, namespace=ALICE_A) == {"answer": "exact"}
    assert cache.get("fuzzy?", "m", {"_context": "c"}, namespace=ALICE_A) == {"answer": "fuzzy"}
    assert cache.stats()["entries"] == 2
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == cache_store.SCHEMA_VERSION
    indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    conn.close()
    assert {"idx_model", "idx_model_scope"}.isdisjoint(indexes)

    # Migrated rows take part in eviction: `exact` was used before
    # `fuzzy`, so it is the one to go.
    _put(cache, "n1")
    _put(cache, "n2")
    assert cache.get("exact", "m", {"_context": "c"}, namespace=ALICE_A, semantic=False) is None
    assert cache.get("fuzzy", "m", {"_context": "c"}, namespace=ALICE_A, semantic=False)
    assert cache.stats()["entries"] == 3


def test_opening_a_migrated_file_again_changes_nothing(tmp_path):
    cache = _cache(tmp_path)
    _put(cache, "a")
    before = cache.stats()
    again = _cache(tmp_path)
    assert again.stats() == before
    assert _get(again, "a") == {"answer": "a"}


def test_journal_sidecar_files_are_owner_only(tmp_path):
    cache = _cache(tmp_path)
    _put(cache, "a")
    reader = sqlite3.connect(tmp_path / "c.db")
    reader.execute("SELECT count(*) FROM completion_cache").fetchone()
    for suffix in ("-wal", "-shm"):
        side = tmp_path / f"c.db{suffix}"
        if side.exists():
            assert stat.S_IMODE(os.stat(side).st_mode) == 0o600, suffix
    reader.close()


# ---------------------------------------------------------------- processes


def _writer(db, tag, count, cap):
    cache = Cache(CacheConfig(enabled=True, db_path=db, max_entries=cap))
    for i in range(count):
        cache.put(f"{tag}{i}", "m", {}, {"answer": i}, namespace=ALICE_A)


def test_the_entry_cap_holds_with_several_writing_processes(tmp_path):
    db = str(tmp_path / "c.db")
    Cache(CacheConfig(enabled=True, db_path=db))
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_writer, args=(db, tag, 150, 40)) for tag in "xyz"]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    cache = Cache(CacheConfig(enabled=True, db_path=db))
    assert cache.stats()["entries"] == 40 == _count(tmp_path)
    conn = sqlite3.connect(db)
    actual = conn.execute(
        "SELECT sum(length(CAST(prompt AS BLOB)) + length(CAST(response AS BLOB))) "
        "FROM completion_cache"
    ).fetchone()[0]
    conn.close()
    assert cache.stats()["bytes"] == actual
