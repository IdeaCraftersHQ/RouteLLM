"""SQLite schema and bounded maintenance for the response cache.

The table holds one row per cached completion. Triggers keep a one-row
`cache_meta` table in step with it whoever writes, any connection or
process: the entry count, the payload bytes (prompt, response and
embedding), a logical `clock`, and a count of deletions. Every insert
takes the next clock value as its `seq` and its `last_used`; a hit
takes the next one as its `last_used`. Every deletion is appended to
`cache_deleted`, a short log the in-memory vector index of each process
reads to drop what another process evicted, expired or invalidated.

Eviction is least recently used first, by `last_used` (rows from before
the clock existed count as never used). Every statement on a request's
write path reads through an index and touches a bounded number of rows:
caps, expiry and invalidation all delete in batches. A sweep removes
expired rows from a store nobody writes to, in the same batches.
"""

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger(__name__)

#: `PRAGMA user_version` of a database in the current shape.
SCHEMA_VERSION = 1
#: Expired rows removed per write, and per transaction of a sweep.
EXPIRE_BATCH = 100
#: Expired rows one sweep removes at most; a larger backlog takes several.
SWEEP_LIMIT = 1000
#: Rows a single write may evict to get back under a cap.
EVICT_BATCH = 256
#: Rows per transaction when a namespace is invalidated.
INVALIDATE_BATCH = 500
#: Deletions kept in `cache_deleted`; an index further behind reloads.
DELETE_LOG_KEEP = 4096
#: Dead slots a vector group tolerates beyond its live count before compacting.
COMPACT_SLACK = 32


def _size(row: str) -> str:
    return (
        f"(length(CAST(coalesce({row}.prompt, '') AS BLOB))"
        f" + length(CAST(coalesce({row}.response, '') AS BLOB))"
        f" + coalesce(length({row}.embedding), 0))"
    )


_ROW_SIZE = _size("completion_cache")

_TABLE = """
    CREATE TABLE IF NOT EXISTS completion_cache (
        key TEXT PRIMARY KEY,
        prompt TEXT,
        model TEXT,
        response TEXT,
        embedding BLOB,
        created_at INTEGER,
        scope TEXT,
        ns TEXT,
        seq INTEGER,
        last_used INTEGER
    )
"""

_TRIGGERS = (
    f"""
    CREATE TRIGGER IF NOT EXISTS completion_cache_ai AFTER INSERT ON completion_cache
    BEGIN
        UPDATE cache_meta SET entries = entries + 1, bytes = bytes + {_size("NEW")},
            clock = clock + 1 WHERE id = 1;
        UPDATE completion_cache SET seq = (SELECT clock FROM cache_meta WHERE id = 1),
            last_used = (SELECT clock FROM cache_meta WHERE id = 1)
            WHERE rowid = NEW.rowid;
    END
    """,
    f"""
    CREATE TRIGGER IF NOT EXISTS completion_cache_ad AFTER DELETE ON completion_cache
    BEGIN
        UPDATE cache_meta SET entries = entries - 1, bytes = bytes - {_size("OLD")},
            deleted = deleted + 1 WHERE id = 1;
        INSERT INTO cache_deleted (seq, key)
            VALUES ((SELECT deleted FROM cache_meta WHERE id = 1), OLD.key);
    END
    """,
    f"""
    CREATE TRIGGER IF NOT EXISTS completion_cache_au
    AFTER UPDATE OF prompt, response, embedding ON completion_cache
    BEGIN
        UPDATE cache_meta SET bytes = bytes - {_size("OLD")} + {_size("NEW")} WHERE id = 1;
    END
    """,
)

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_cache_scope ON completion_cache(ns, model, scope)",
    "CREATE INDEX IF NOT EXISTS idx_cache_lru ON completion_cache(last_used)",
    "CREATE INDEX IF NOT EXISTS idx_cache_created ON completion_cache(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_cache_seq ON completion_cache(seq)",
)

EXPIRE_SQL = (
    "DELETE FROM completion_cache WHERE rowid IN (SELECT rowid FROM completion_cache "
    "WHERE created_at < ? ORDER BY created_at LIMIT ?)"
)
EVICT_COUNT_SQL = (
    "DELETE FROM completion_cache WHERE rowid IN (SELECT rowid FROM completion_cache "
    "ORDER BY last_used, rowid LIMIT ?)"
)
OLDEST_SQL = f"SELECT rowid, {_ROW_SIZE} FROM completion_cache ORDER BY last_used, rowid LIMIT ?"
DELETE_ROWID_SQL = "DELETE FROM completion_cache WHERE rowid = ?"
DELETE_KEY_SQL = "DELETE FROM completion_cache WHERE key = ?"
INVALIDATE_SQL = (
    "DELETE FROM completion_cache WHERE rowid IN (SELECT rowid FROM completion_cache "
    "WHERE ns = ? LIMIT ?)"
)
TOUCH_SQL = (
    "UPDATE completion_cache SET last_used = (SELECT clock FROM cache_meta WHERE id = 1) "
    "WHERE key = ?"
)
LOOKUP_SQL = "SELECT response, created_at FROM completion_cache WHERE key = ?"
ANY_EXPIRED_SQL = "SELECT 1 FROM completion_cache WHERE created_at < ? LIMIT 1"

#: Statements a request may run against the table; each must use an index.
WRITE_PATH_SQL = (
    EXPIRE_SQL,
    EVICT_COUNT_SQL,
    OLDEST_SQL,
    DELETE_ROWID_SQL,
    DELETE_KEY_SQL,
    INVALIDATE_SQL,
    TOUCH_SQL,
    LOOKUP_SQL,
    ANY_EXPIRED_SQL,
)


def connect(path: str) -> sqlite3.Connection:
    """Open the database in autocommit mode; transactions are explicit."""
    conn = sqlite3.connect(path, timeout=10.0, isolation_level=None)
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


@contextmanager
def write(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """`BEGIN IMMEDIATE` ... `COMMIT`, rolled back on any error."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def migrate(conn: sqlite3.Connection) -> None:
    """Bring the database to `SCHEMA_VERSION`, in place and once.

    A file made by an earlier release keeps its rows: the new columns
    are added, the counters are computed from what is there, and the
    old rows get `last_used` 0, so they are the first evicted. Two
    processes opening the same file at once serialize on the write lock
    and the second finds nothing to do.
    """
    if conn.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
        return
    try:
        # WAL lets readers proceed during a write and, with
        # synchronous=NORMAL, makes a commit cheap. Persistent in the
        # file; the -wal and -shm files take the database's mode.
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.OperationalError as exc:  # another process holds a lock
        logger.debug("cache: journal mode unchanged: %s", exc)
    with write(conn):
        if conn.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
            return
        conn.execute(_TABLE)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(completion_cache)")}
        # A row without `scope` matches no semantic lookup, one without
        # `ns` is never served: older rows stay inert, as before.
        for column, kind in (("scope", "TEXT"), ("ns", "TEXT"), ("seq", "INTEGER")):
            if column not in columns:
                conn.execute(f"ALTER TABLE completion_cache ADD COLUMN {column} {kind}")
        if "last_used" not in columns:
            conn.execute("ALTER TABLE completion_cache ADD COLUMN last_used INTEGER")
        conn.execute("UPDATE completion_cache SET seq = 0, last_used = 0 WHERE seq IS NULL")
        conn.execute("DROP INDEX IF EXISTS idx_model")
        conn.execute("DROP INDEX IF EXISTS idx_model_scope")
        for statement in _INDEXES:
            conn.execute(statement)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS cache_meta (id INTEGER PRIMARY KEY CHECK (id = 1), "
            "entries INTEGER NOT NULL, bytes INTEGER NOT NULL, clock INTEGER NOT NULL, "
            "deleted INTEGER NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS cache_deleted (seq INTEGER PRIMARY KEY, key TEXT NOT NULL)"
        )
        entries, total = conn.execute(
            f"SELECT count(*), coalesce(sum({_ROW_SIZE}), 0) FROM completion_cache"
        ).fetchone()
        conn.execute(
            "INSERT OR IGNORE INTO cache_meta (id, entries, bytes, clock, deleted) "
            "VALUES (1, ?, ?, 0, 0)",
            (entries, total),
        )
        for statement in _TRIGGERS:
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def stats(conn: sqlite3.Connection) -> dict[str, int]:
    """Entries and payload bytes, from the counters (no table scan)."""
    entries, total = conn.execute("SELECT entries, bytes FROM cache_meta WHERE id = 1").fetchone()
    return {"entries": entries, "bytes": total}


def expire_batch(conn: sqlite3.Connection, cutoff: float, limit: int) -> int:
    """Delete up to `limit` rows created before `cutoff`, oldest first."""
    return conn.execute(EXPIRE_SQL, (cutoff, limit)).rowcount


def any_expired(conn: sqlite3.Connection, cutoff: float) -> bool:
    """Whether any row was created before `cutoff`; a read, no write lock."""
    return conn.execute(ANY_EXPIRED_SQL, (cutoff,)).fetchone() is not None


def sweep_batch(conn: sqlite3.Connection, cutoff: float, limit: int) -> int:
    """Delete up to `limit` rows created before `cutoff`, in its own transaction."""
    with write(conn):
        removed = expire_batch(conn, cutoff, limit)
        prune_log(conn)
    return removed


def evict(
    conn: sqlite3.Connection,
    max_entries: int | None,
    max_bytes: int | None,
    limit: int,
) -> int:
    """Delete least recently used rows until under both caps, at most `limit`."""
    removed = 0
    if max_entries is not None:
        entries = stats(conn)["entries"]
        if entries > max_entries:
            removed += conn.execute(EVICT_COUNT_SQL, (min(entries - max_entries, limit),)).rowcount
    if max_bytes is not None:
        while removed < limit:
            excess = stats(conn)["bytes"] - max_bytes
            if excess <= 0:
                break
            batch = conn.execute(OLDEST_SQL, (min(32, limit - removed),)).fetchall()
            if not batch:
                break
            for rowid, size in batch:
                conn.execute(DELETE_ROWID_SQL, (rowid,))
                removed += 1
                excess -= size
                if excess <= 0:
                    break
    return removed


def prune_log(conn: sqlite3.Connection) -> None:
    """Keep only the last `DELETE_LOG_KEEP` deletions."""
    conn.execute(
        "DELETE FROM cache_deleted WHERE seq <= (SELECT deleted FROM cache_meta WHERE id = 1) - ?",
        (DELETE_LOG_KEEP,),
    )


def invalidate_batch(conn: sqlite3.Connection, namespace: str, limit: int) -> int:
    """Delete up to `limit` rows of one namespace, in its own transaction."""
    with write(conn):
        removed = conn.execute(INVALIDATE_SQL, (namespace, limit)).rowcount
        prune_log(conn)
    return removed


def touch(conn: sqlite3.Connection, key: str) -> None:
    """Record a hit: the row takes the next clock value as its last use."""
    try:
        with write(conn):
            conn.execute("UPDATE cache_meta SET clock = clock + 1 WHERE id = 1")
            conn.execute(TOUCH_SQL, (key,))
    except sqlite3.OperationalError as exc:
        # A hit is still a hit; only its place in the eviction order is lost.
        logger.debug("cache: hit not recorded for eviction: %s", exc)
