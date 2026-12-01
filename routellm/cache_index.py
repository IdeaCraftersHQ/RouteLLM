"""In-memory vector index for the semantic cache, one per process.

Vectors are grouped by lookup scope: namespace, model and context scope,
the same filter the semantic lookup has always applied, plus the vector
dimension. A lookup compares the query against one group's matrix in a
single matrix-vector product, so it never reads other scopes' vectors
and never decodes rows in Python. Response text stays on disk; the
index holds keys, unit vectors and creation times.

A group is loaded from the store the first time its scope is searched.
The index then follows the store through the counters `cache_store`
keeps: rows inserted since the last look (`seq` above the index's
clock) are appended to loaded groups, and deletions since the last look
(the `cache_deleted` log) are dropped, whichever process made them. An
index that fell further behind than the log reaches starts over and
reloads groups on demand. Every candidate is re-read by key before it
is served, so a row deleted a moment ago is never answered.
"""

import sqlite3

import numpy as np

from routellm import cache_store

Scope = tuple[str, str, str]


class _Group:
    """Unit vectors of one scope and dimension, with tombstones."""

    def __init__(self, dim: int):
        self.keys: list[str | None] = []
        self.vecs = np.zeros((8, dim), dtype=np.float32)
        self.created = np.zeros(8, dtype=np.float64)
        self.alive = np.zeros(8, dtype=bool)
        self.live = 0

    @property
    def used(self) -> int:
        return len(self.keys)

    def add(self, key: str, vec: np.ndarray, created: float) -> int:
        pos = self.used
        if pos == len(self.alive):
            grow = max(8, pos)
            self.vecs = np.vstack([self.vecs, np.zeros((grow, self.vecs.shape[1]), np.float32)])
            self.created = np.concatenate([self.created, np.zeros(grow)])
            self.alive = np.concatenate([self.alive, np.zeros(grow, dtype=bool)])
        norm = float(np.linalg.norm(vec))
        self.vecs[pos] = vec / norm if norm else 0.0
        self.created[pos] = created
        self.alive[pos] = True
        self.keys.append(key)
        self.live += 1
        return pos

    def drop(self, pos: int) -> None:
        if self.alive[pos]:
            self.alive[pos] = False
            self.keys[pos] = None
            self.live -= 1

    def compacted(self) -> "_Group | None":
        """A copy without tombstones, None when nothing is live."""
        if self.live == 0:
            return None
        fresh = _Group(self.vecs.shape[1])
        for pos in np.flatnonzero(self.alive[: self.used]):
            fresh.add(self.keys[pos], self.vecs[pos], self.created[pos])
        return fresh


class VectorIndex:
    """Per-process semantic index over the cache table.

    Attributes
    ----------
    rows_loaded : int
        Rows read from the store into the index, ever: group loads plus
        rows picked up from other writes. A warm lookup adds none.
    last_compared : int
        Vectors the last search compared against the query.
    resets : int
        Times the index started over because it missed deletions.
    """

    def __init__(self):
        self.rows_loaded = 0
        self.last_compared = 0
        self.resets = 0
        self._clear()
        self._clock: int | None = None
        self._deleted: int | None = None

    def _clear(self) -> None:
        self._groups: dict[tuple[str, str, str, int], _Group] = {}
        self._dims: dict[Scope, set[int]] = {}
        self._where: dict[str, tuple[tuple[str, str, str, int], int]] = {}

    def held(self) -> int:
        """Live vectors in memory."""
        return sum(g.live for g in self._groups.values())

    def allocated(self) -> int:
        """Vector slots in use, tombstones included."""
        return sum(g.used for g in self._groups.values())

    def sync(self, conn: sqlite3.Connection) -> None:
        """Catch up with every write made since the last call, by anyone.

        Call inside one read transaction together with `search`, so both
        see the same snapshot.
        """
        clock, deleted = conn.execute(
            "SELECT clock, deleted FROM cache_meta WHERE id = 1"
        ).fetchone()
        if self._clock is None or clock < self._clock or deleted < self._deleted:
            # First look, or the file was replaced underneath us.
            if self._clock is not None:
                self._restart()
            self._clock, self._deleted = clock, deleted
            return
        if deleted != self._deleted:
            oldest = conn.execute("SELECT min(seq) FROM cache_deleted").fetchone()[0]
            if oldest is None or oldest > self._deleted + 1:
                self._restart()
                self._clock, self._deleted = clock, deleted
                return
            for (key,) in conn.execute(
                "SELECT key FROM cache_deleted WHERE seq > ?", (self._deleted,)
            ):
                self._discard(key)
        if clock != self._clock and self._dims:
            for key, model, scope, ns, blob, created in conn.execute(
                "SELECT key, model, scope, ns, embedding, created_at FROM completion_cache "
                "WHERE seq > ? AND embedding IS NOT NULL",
                (self._clock,),
            ):
                self.rows_loaded += 1
                if (ns, model, scope) in self._dims:
                    self._add(ns, model, scope, key, blob, created)
        self._clock, self._deleted = clock, deleted

    def search(
        self,
        conn: sqlite3.Connection,
        scope: Scope,
        query: np.ndarray,
        threshold: float,
        cutoff: float,
    ) -> tuple[list[str], list[str]]:
        """Keys in `scope` at or above `threshold`, best first.

        Returns
        -------
        tuple of (list of str, list of str)
            Unexpired matches, best first; and expired matches, which
            the caller deletes.
        """
        if scope not in self._dims:
            self._load(conn, scope)
        group = self._groups.get((*scope, query.shape[0]))
        if group is None:
            self.last_compared = 0
            return [], []
        used = group.used
        self.last_compared = used
        norm = float(np.linalg.norm(query))
        q = query / norm if norm else query
        scores = group.vecs[:used] @ q
        hits = group.alive[:used] & (scores >= threshold)
        fresh = hits & (group.created[:used] >= cutoff)
        order = np.flatnonzero(fresh)
        order = order[np.argsort(-scores[order], kind="stable")]
        stale = np.flatnonzero(hits & ~fresh)
        return [group.keys[i] for i in order], [group.keys[i] for i in stale]

    def discard(self, key: str) -> None:
        """Forget `key` now (the caller deleted it or found it gone)."""
        self._discard(key)

    def _restart(self) -> None:
        self._clear()
        self.resets += 1

    def _load(self, conn: sqlite3.Connection, scope: Scope) -> None:
        ns, model, scope_digest = scope
        for key, blob, created in conn.execute(
            "SELECT key, embedding, created_at FROM completion_cache "
            "WHERE ns = ? AND model = ? AND scope = ? AND embedding IS NOT NULL",
            (ns, model, scope_digest),
        ):
            self.rows_loaded += 1
            self._add(ns, model, scope_digest, key, blob, created)

    def _add(self, ns, model, scope, key, blob, created) -> None:
        if key in self._where:
            self._discard(key)
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.size == 0:
            return
        gkey = (ns, model, scope, vec.shape[0])
        group = self._groups.get(gkey)
        if group is None:
            group = self._groups[gkey] = _Group(vec.shape[0])
            self._dims.setdefault((ns, model, scope), set()).add(vec.shape[0])
        self._where[key] = (gkey, group.add(key, vec, created or 0))

    def _discard(self, key: str) -> None:
        where = self._where.pop(key, None)
        if where is None:
            return
        gkey, pos = where
        group = self._groups[gkey]
        group.drop(pos)
        dead = group.used - group.live
        if dead > group.live + cache_store.COMPACT_SLACK or group.live == 0:
            self._replace(gkey, group.compacted())

    def _replace(self, gkey, group: "_Group | None") -> None:
        scope = gkey[:3]
        if group is None:
            # An empty scope is forgotten: it reloads (cheaply, by index)
            # when next searched, so memory never outgrows the store.
            del self._groups[gkey]
            dims = self._dims[scope]
            dims.discard(gkey[3])
            if not dims:
                del self._dims[scope]
            return
        self._groups[gkey] = group
        for pos, key in enumerate(group.keys):
            self._where[key] = (gkey, pos)
