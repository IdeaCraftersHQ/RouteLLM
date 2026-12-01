"""Caching layer for LLM completions with exact and semantic matching.

Supports both synchronous and asynchronous cache operations with optional
semantic similarity matching using embeddings. The settings
(`CacheConfig`) and the key digests (`cache_namespace`, `conversation_key`,
`context_key`) live in `cache_config` and `cache_keys` and are re-exported
here.
"""

import asyncio
import contextvars
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any

import numpy as np

from routellm import cache_recency, cache_store
from routellm.cache_config import CacheConfig
from routellm.cache_index import VectorIndex
from routellm.cache_keys import cache_namespace, context_key, conversation_key

__all__ = ["Cache", "CacheConfig", "cache_namespace", "context_key", "conversation_key"]

logger = logging.getLogger(__name__)


class Cache:
    """Persistent cache for completions, supporting exact and semantic matching.

    Stores prompt-response pairs with optional embeddings for semantic
    similarity lookup. Implements both sync and async interfaces. The
    store is bounded by `max_entries` and `max_bytes` (least recently
    used first), sheds expired rows in batches on writes and in `sweep`,
    and finds semantic matches through a per-process `VectorIndex`. A
    hit's use is kept in memory and written later (`flush_recency`).
    """

    def __init__(self, config: CacheConfig = None):
        """Initialize cache with configuration.

        Parameters
        ----------
        config : CacheConfig, optional
            Cache configuration. If None, uses defaults.
        """
        self.config = config or CacheConfig()
        self.index = VectorIndex()
        self._index_lock = threading.Lock()
        self._now = time.time
        self._local = threading.local()
        self.recency = cache_recency.Pending()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        """This thread's connection, opened once and kept.

        Opening a WAL database and closing its last connection (which
        checkpoints) cost several times a lookup, so connections live as
        long as the thread. A forked child opens its own.
        """
        conn = getattr(self._local, "conn", None)
        if conn is None or self._local.pid != os.getpid():
            conn = cache_store.connect(self.config.db_path)
            self._local.conn, self._local.pid = conn, os.getpid()
        return conn

    def _init_db(self):
        """Create or migrate the database, then bring it within its caps.

        A disabled cache touches nothing on disk. The database is created
        owner-only (0600), and an existing one is brought to 0600: it holds
        prompts and completions in plaintext. A cap lowered since the last
        start is applied here, in batches, not on a request's write.
        """
        if not self.config.enabled:
            return
        parent = os.path.dirname(self.config.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        os.close(os.open(self.config.db_path, os.O_CREAT | os.O_RDWR, 0o600))
        # The mode above only applies to a file this call creates; one
        # that already exists (older version, other umask) is tightened.
        os.chmod(self.config.db_path, 0o600)
        conn = cache_store.connect(self.config.db_path)
        try:
            cache_store.migrate(conn)
            while True:
                with cache_store.write(conn):
                    removed = cache_store.evict(
                        conn,
                        self.config.max_entries,
                        self.config.max_bytes,
                        cache_store.EVICT_BATCH,
                    )
                    cache_store.prune_log(conn)
                if removed == 0:
                    break
        finally:
            conn.close()

    def stats(self) -> dict[str, int]:
        """Return `{"entries": n, "bytes": n}`: rows and payload bytes stored.

        Payload is prompt, response and embedding; the file is larger
        (keys, indexes, free pages).
        """
        if not self.config.enabled:
            return {"entries": 0, "bytes": 0}
        return cache_store.stats(self._connect())

    def invalidate_namespace(self, namespace: str) -> int:
        """Delete every entry stored under `namespace`; return how many.

        Deletes in batches of `cache_store.INVALIDATE_BATCH`, one
        transaction each, so request writers are never held for long.
        Other processes' indexes drop the rows on their next lookup.

        Parameters
        ----------
        namespace : str
            Digest from `cache_namespace`.
        """
        if not self.config.enabled:
            return 0
        total = 0
        conn = self._connect()
        while True:
            removed = cache_store.invalidate_batch(conn, namespace, cache_store.INVALIDATE_BATCH)
            total += removed
            if removed < cache_store.INVALIDATE_BATCH:
                return total

    def sweep(self) -> int:
        """Delete expired entries; return how many.

        Removes at most `cache_store.SWEEP_LIMIT` rows, in transactions of
        `cache_store.EXPIRE_BATCH`, oldest first, so a writer is never held
        for long and a backlog drains over several calls. When nothing
        has expired it only reads (no write lock), so several processes
        sweeping one file cost little. Writes already shed expired rows;
        this is for a store that is mostly read, where they would stay
        on disk. The server calls it on a timer (`cache_sweep`); without
        the server, call it yourself. Semantic indexes, this process's
        and others', drop the rows at their next lookup.
        """
        if not self.config.enabled:
            return 0
        conn = self._connect()
        cutoff = self._now() - self.config.ttl_seconds
        if not cache_store.any_expired(conn, cutoff):
            return 0
        total = 0
        while total < cache_store.SWEEP_LIMIT:
            batch = min(cache_store.EXPIRE_BATCH, cache_store.SWEEP_LIMIT - total)
            removed = cache_store.sweep_batch(conn, cutoff, batch)
            total += removed
            if removed < batch:
                break
        return total

    def flush_recency(self) -> int:
        """Write the uses of entries this process has served; return how many.

        A hit only notes its key in memory (`cache_recency`), so it never
        waits on the write lock. The server calls this every
        `cache_recency.FLUSH_INTERVAL` seconds and at shutdown; `put`
        writes pending uses too. Without the server, call it yourself
        before leaving if other processes share the file.
        """
        if not self.config.enabled or not len(self.recency):
            return 0
        return cache_recency.flush(self._connect(), self.recency)

    def _get_key(
        self, prompt: str, model: str, params: dict[str, Any], namespace: str | None = None
    ) -> str:
        """Generate cache key from prompt, model, parameters and namespace.

        Parameters
        ----------
        prompt : str
            User prompt.
        model : str
            Model name.
        params : dict
            Generation parameters (temperature, top_p, etc.).
        namespace : str, optional
            Digest from `cache_namespace`; "" when the caller has none.

        Returns
        -------
        str
            SHA256 hash as cache key.
        """
        data = {"prompt": prompt, "model": model, "params": params, "ns": namespace or ""}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _get_scope(params: dict[str, Any]) -> str:
        """Digest of what a semantic match must share with its entry.

        Callers put a digest of the whole conversation under
        `_conversation` (the exact key) and a digest of everything but
        the last turn's text under `_context`. The scope is every param
        except the first, so only the final turn's wording may differ.
        A caller that supplies no `_context` has no safe fuzzy scope, so
        `_conversation` stays in and semantic matching degrades to exact.

        Parameters
        ----------
        params : dict
            Generation parameters, as passed to `get` and `put`.

        Returns
        -------
        str
            SHA256 hex digest.
        """
        scoped = {k: v for k, v in params.items() if k != "_conversation"}
        if "_context" not in params and "_conversation" in params:
            scoped["_conversation"] = params["_conversation"]
        return hashlib.sha256(json.dumps(scoped, sort_keys=True, default=str).encode()).hexdigest()

    def get(
        self,
        prompt: str,
        model: str,
        params: dict[str, Any],
        namespace: str | None = None,
        semantic: bool = True,
    ) -> dict[str, Any] | None:
        """Retrieve cached completion via exact or semantic match.

        Attempts exact match first, then falls back to semantic matching
        if enabled. Returns None if no match found or cache disabled. A
        hit counts as a use for eviction; an expired entry met on the
        way is deleted.

        Parameters
        ----------
        prompt : str
            User prompt.
        model : str
            Model name.
        params : dict
            Generation parameters.
        namespace : str, optional
            Digest from `cache_namespace`. Only entries stored under the
            same one match, exactly or semantically.
        semantic : bool
            False restricts the lookup to exact matches whatever the
            config says; no embedding is requested.

        Returns
        -------
        dict or None
            Cached response dict, or None if cache miss.
        """
        if not self.config.enabled:
            return None

        namespace = namespace or ""
        key = self._get_key(prompt, model, params, namespace)
        logger.debug(f"Cache: Checking for model={model} key={key}")
        cutoff = self._now() - self.config.ttl_seconds
        conn = self._connect()
        # 1. Try exact match
        hit = self._serve(conn, key, cutoff)
        if hit is not None:
            logger.info(f"Cache hit (exact) for {model}")
            return hit

        # 2. Try semantic match if enabled
        if not (self.config.semantic_enabled and semantic):
            logger.debug("Cache: Semantic match disabled")
            return None
        logger.debug("Cache: Attempting semantic match")
        query = self._get_embedding(prompt)
        scope = (namespace, model, self._get_scope(params))
        with self._index_lock:
            # One read transaction: the catch-up and the search see the
            # same snapshot of the store.
            conn.execute("BEGIN")
            try:
                self.index.sync(conn)
                keys, expired = self.index.search(
                    conn, scope, query, self.config.semantic_threshold, cutoff
                )
            finally:
                conn.execute("COMMIT")
        self._delete(conn, expired[: cache_store.EXPIRE_BATCH])
        for candidate in keys:
            hit = self._serve(conn, candidate, cutoff)
            if hit is not None:
                logger.info(f"Cache hit (semantic) for {model}")
                return hit
        return None

    def _serve(self, conn: sqlite3.Connection, key: str, cutoff: float) -> dict | None:
        """The response stored under `key` if live, recording the use."""
        row = conn.execute(cache_store.LOOKUP_SQL, (key,)).fetchone()
        if row is None:
            with self._index_lock:
                self.index.discard(key)
            return None
        response_str, created_at = row
        if created_at is None or created_at < cutoff:
            logger.debug("Cache entry expired")
            self._delete(conn, [key])
            return None
        if self.recency.record(key):
            cache_recency.flush_soon(self)
        return json.loads(response_str)

    def _delete(self, conn: sqlite3.Connection, keys: list[str]) -> None:
        """Delete `keys` (expired entries met on a read) and forget them."""
        if not keys:
            return
        try:
            with cache_store.write(conn):
                for key in keys:
                    conn.execute(cache_store.DELETE_KEY_SQL, (key,))
        except sqlite3.OperationalError as exc:
            logger.debug("cache: expired entries left for a later write: %s", exc)
            return
        with self._index_lock:
            for key in keys:
                self.index.discard(key)

    async def aget(
        self,
        prompt: str,
        model: str,
        params: dict[str, Any],
        namespace: str | None = None,
        semantic: bool = True,
    ) -> dict[str, Any] | None:
        """Async wrapper for get().

        Parameters
        ----------
        prompt : str
            User prompt.
        model : str
            Model name.
        params : dict
            Generation parameters.
        namespace : str, optional
            See `get`.
        semantic : bool
            See `get`.

        Returns
        -------
        dict or None
            Cached response dict, or None if cache miss.
        """
        # The worker runs in this request's context: a semantic lookup
        # embeds through the config the request started on.
        context = contextvars.copy_context()
        return await asyncio.get_event_loop().run_in_executor(
            None, context.run, self.get, prompt, model, params, namespace, semantic
        )

    def put(
        self,
        prompt: str,
        model: str,
        params: dict[str, Any],
        response: dict[str, Any],
        namespace: str | None = None,
        semantic: bool = True,
    ):
        """Store completion in cache.

        In the same transaction: writes this process's pending hits
        (`flush_recency`), replaces any entry under the same key,
        removes up to `cache_store.EXPIRE_BATCH` expired rows, and evicts
        least recently used rows until the store is within its caps. An
        entry larger than `max_bytes` on its own is not stored.

        Parameters
        ----------
        prompt : str
            User prompt.
        model : str
            Model name.
        params : dict
            Generation parameters.
        response : dict
            Model response dict (typically ModelResponse.model_dump()).
        namespace : str, optional
            Digest from `cache_namespace`; the entry is visible only there.
        semantic : bool
            False stores no embedding, so the entry never serves a fuzzy hit.
        """
        if not self.config.enabled:
            return

        namespace = namespace or ""
        key = self._get_key(prompt, model, params, namespace)
        logger.debug(f"Cache: Putting entry for model={model} key={key}")
        embedding = None
        if self.config.semantic_enabled and semantic:
            try:
                embedding = self._get_embedding(prompt).astype(np.float32).tobytes()
                logger.debug(f"Cache: Generated embedding for model={model}")
            except Exception as e:
                logger.error(f"Failed to generate embedding for cache: {e!s}")

        body = json.dumps(response)
        size = len(prompt.encode()) + len(body.encode()) + len(embedding or b"")
        if self.config.max_bytes is not None and size > self.config.max_bytes:
            logger.info("Cache: entry of %d bytes exceeds max_bytes; not stored", size)
            return
        now = self._now()
        conn = self._connect()
        with cache_recency.write_with(conn, self.recency):
            conn.execute(cache_store.DELETE_KEY_SQL, (key,))
            conn.execute(
                "INSERT INTO completion_cache "
                "(key, prompt, model, response, embedding, created_at, scope, ns) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    prompt,
                    model,
                    body,
                    embedding,
                    int(now),
                    self._get_scope(params),
                    namespace,
                ),
            )
            cache_store.expire_batch(conn, now - self.config.ttl_seconds, cache_store.EXPIRE_BATCH)
            cache_store.evict(
                conn,
                self.config.max_entries,
                self.config.max_bytes,
                cache_store.EVICT_BATCH,
            )
            cache_store.prune_log(conn)

    async def aput(
        self,
        prompt: str,
        model: str,
        params: dict[str, Any],
        response: dict[str, Any],
        namespace: str | None = None,
        semantic: bool = True,
    ):
        """Async wrapper for put().

        Parameters
        ----------
        prompt : str
            User prompt.
        model : str
            Model name.
        params : dict
            Generation parameters.
        response : dict
            Model response dict.
        namespace : str, optional
            See `put`.
        semantic : bool
            See `put`.
        """
        context = contextvars.copy_context()
        return await asyncio.get_event_loop().run_in_executor(
            None, context.run, self.put, prompt, model, params, response, namespace, semantic
        )

    def _get_embedding(self, text: str) -> np.ndarray:
        """Generate embedding vector for text through the embedding endpoint.

        Parameters
        ----------
        text : str
            Text to embed.

        Returns
        -------
        np.ndarray
            Embedding vector (float32).
        """
        from routellm.routers.embeddings import embed

        return np.array(embed(text), dtype=np.float32)
