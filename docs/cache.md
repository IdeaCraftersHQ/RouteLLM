# Response cache

The response cache answers a request from disk instead of calling the
model. It is off unless `cache.enabled` is true. Entries live in one
SQLite file, created owner-only (0600), holding prompts and completions
in plaintext. Who may read an entry is described under "Cache
isolation" in the README: every entry is stored under a namespace, a
digest of the authenticated principal and the request's effective data
class, and is only ever served inside it.

```yaml
cache:
  enabled: true
  db_path: .routellm_cache.db   # relative to the config file
  ttl_seconds: 86400
  max_entries: 100000           # optional; unset is no limit
  max_bytes: 1073741824         # optional; unset is no limit
  semantic_enabled: false
  semantic_threshold: 0.95
```

Every key is checked strictly when the config is read, and an error
names the key: `ttl_seconds` is a whole number of seconds, at least 1;
`semantic_threshold` a number from 0 to 1; `enabled` and
`semantic_enabled` are `true` or `false`; `db_path` a non-empty string.
A quoted number, a unit suffix (`1h`), a boolean where a number is
expected, or a number where a boolean is expected refuses to start
rather than being coerced.

## Size caps and eviction

`max_entries` caps the number of entries; `max_bytes` caps their payload,
the bytes of every prompt, response and stored embedding. Each is a
whole number of at least 1; anything else (a string, a float, `true`, a
unit suffix) refuses to start. Either, both or neither may be set.

When a write takes the store over a cap, the **least recently used**
entries are evicted until it is back under. A hit counts as a use. The
order is kept by a logical clock in the database, so it is the same for
every worker sharing the file. An entry larger than `max_bytes` on its
own is not stored. A cap lowered between restarts is applied when the
cache opens, in batches.

### Recording hits

A hit does not write. Writing its use at once would take SQLite's write
lock, and the hit would wait behind any other worker's write, up to the
10 s busy timeout. Each worker instead keeps the keys it has served in
memory, in hit order, and writes them later, in transactions of 100
keys:

- every second, from the same background task as the sweep, in a
  worker thread;
- inside the worker's next write, before that write evicts anything;
- early, in a background thread, once 2048 keys are pending;
- when the server stops.

A key hit several times between two flushes is written once, at its
latest place in the order. At most 4096 distinct keys are pending; a
hit past that drops the oldest pending use (that entry keeps its older
place in the order) and never waits. A flush that fails is logged and
retried at the next one, its keys kept. A flush only updates entries
that still exist: a use of an entry evicted, expired or invalidated in
the meantime is dropped, never brought back.

What this guarantees for eviction:

- A worker never evicts an entry it has served as if it were cold: its
  own pending uses are written in the same transaction, before it
  chooses what to evict.
- Another worker sees a hit once it is flushed, normally within about a
  second. Until then it may evict that entry as if it had not been hit.

Using `Cache` from Python without the server, pending uses are written
by the next `put`; call `cache.flush_recency()` to write them sooner,
for instance before the process exits when other processes share the
file. The interval and sizes are fixed; there is no config key for them.

Measured with 2 and 4 processes on one file, a 2000-entry cap, keys
drawn from 3000, 70% and 30% reads, 30 s per run, three runs of each
interleaved with the previous release on a busy 16-core host: before,
0.2–0.8% of hits took over 100 ms (p99.9 0.2–1.2 s, worst 1.7–7.5 s),
all of it waiting for the write lock to record the use; after, 0–0.02%
(p99.9 4–47 ms), the same as a run that records no use at all. A miss
that stores waits about as long as in that run (p99 40–140 ms against
50–90 ms with 4 processes, moving with the host's load): writes now
take all of the lock waiting that hits used to share, not more of it. Flushing every 0.1 s, 1 s and
5 s gave the same hit latency; one second keeps another worker's view
of the order at most about a second behind for about one short
transaction per second per worker.

Eviction reads the oldest entries through an index and deletes a
bounded number per write (`EVICT_BATCH`, 256); the counts it compares
against the caps are kept by triggers, so no write scans the table.
`max_bytes` counts payload, not the file: SQLite keys, indexes and free
pages add to it, and freed pages are reused rather than returned to the
filesystem.

## Expiry

An entry older than `ttl_seconds` is never served, and is not kept
either: the store holds prompt and response text, which should not
outlive its lifetime. Expired rows are removed in three ways:

- when a lookup meets one;
- on every write, which also deletes up to `EXPIRE_BATCH` (100) expired
  rows, oldest first;
- by a sweep, so a store that is only read sheds them too.

The server runs one sweeper per process, started and stopped with the
app. Every 60 seconds it calls `Cache.sweep()` in a worker thread, so
no request waits on it. A sweep deletes at most `SWEEP_LIMIT` (1000)
rows, in transactions of `EXPIRE_BATCH`; a larger backlog drains over
the following sweeps and writes. There is never a single unbounded
delete. When nothing has expired a sweep only reads, without the write
lock, so several workers sweeping one file cost next to nothing; when
they overlap, their deletes serialize on the lock and none removes a
live row. The cache, its sweeper and its pending hits carry over a config
reload. An
expired row therefore stays on disk at most about a minute past its
lifetime, plus the time to drain a backlog.

Interval and batch sizes are fixed; there is no config key for them.
Using `Cache` from Python without the server, call `cache.sweep()`
yourself, as often as you like; it returns the number of rows removed.

## Invalidating a namespace

```
python -m routellm.cache_admin invalidate --principal alice --class internal
python -m routellm.cache_admin invalidate --unscoped
python -m routellm.cache_admin stats
```

`invalidate` deletes every entry of one principal and one data class,
the pair the server keys entries on. Leave out `--principal` when the
server runs without auth, or `--class` when no class applies;
`--unscoped` names the namespace of requests with neither. The database
is found through the same config chain as the server (`--config`,
`--no-user-config`), or named with `--db`; a missing file is an error
and is never created. `stats` prints the entry count and payload bytes.
Deletion runs in batches of 500, one transaction each, so a running
server keeps answering. From Python: `Cache.invalidate_namespace(cache_namespace(principal, data_class))`.
There is no HTTP route for it.

## Semantic lookup

With `semantic_enabled`, a request that misses exactly is embedded and
compared with stored entries that share its whole scope: namespace,
model, and everything about the request except the final turn's text.
The best match at or above `semantic_threshold` is served.

Each worker process keeps an in-memory index: the unit vectors of each
scope it has searched, in one matrix per scope. A lookup is one
matrix-vector product over that scope's vectors and never reads other
scopes, other namespaces, or response text. The first lookup in a scope
loads its vectors from the database through an index; later lookups
read only what changed since. Memory is bounded by the store: an index
holds at most the vectors of entries that exist (with a small allowance
for deleted slots awaiting compaction), so the caps bound it too.

Measured on an Apple M4 Max (Python 3.12, SQLite 3.47) with
384-dimension vectors, every entry in one scope (the worst case) and
every lookup a miss, so every vector is compared:

| entries | before: each lookup | after: first lookup (loads the scope) | after: each later lookup |
|--------:|--------------------:|---------------------------------------:|-------------------------:|
| 1,000   | 3.2 ms              | 4.0 ms                                 | 0.03 ms                  |
| 10,000  | 32 ms               | 36 ms                                  | 0.10 ms                  |
| 100,000 | 330 ms              | 347 ms                                 | 0.97 ms                  |

Reproduce with `python -m benchmarks.cache_lookup --sizes 1000 10000 100000`.
An exact hit went from 0.09 ms to 0.04 ms and a write from 0.36 ms to
0.08 ms on the same machine: connections are now kept per thread and
the database runs in WAL mode.

The index is still a linear scan of one scope, done in native code. A
scope holds one model, one namespace and one conversation prefix, so in
practice it is far smaller than the store. A SQLite vector extension
(`sqlite-vec`, MIT/Apache-2.0) was evaluated and not adopted: its
stable releases are pre-1.0, its `vec0` table also scans linearly, and
it needs a Python built with extension loading, which the Python that
ships with macOS is not.

## Several workers on one file

Several server processes may share one cache file on one host. The
database is in WAL mode, so readers do not wait for a writer, and every
write is one transaction.

What holds across workers:

- The caps. Each write evicts against counters kept in the database by
  triggers, inside the same transaction as the insert, so the store is
  within its caps after every committed write whichever worker made it.
- The eviction order, up to the last second of hits. The recency clock
  lives in the database; each worker writes the hits it served about
  once a second (see "Recording hits").
- Correct answers from the semantic index. Each worker's index catches
  up at its next lookup with every insert, eviction, expiry, sweep and
  invalidation made by any worker, from a short deletion log in the
  database. A worker that missed more deletions than the log keeps
  (4096) drops its index and reloads scopes as they are searched.
  Whatever the index proposes is re-read by key before it is served, so
  an entry deleted a moment earlier is never answered.

What does not:

- The index's memory is per worker: each worker holds the vectors of
  the scopes it has searched, so N workers can hold up to N copies.
- A hit served by one worker and not yet flushed: another worker may
  evict that entry as if it were cold, for up to about a second.
- A hit is never delayed by another worker's write. A flush that cannot
  get the write lock leaves its uses pending for the next one.
- The file must be on a local filesystem. WAL needs shared memory
  between the processes, which network filesystems do not provide.

## Streams

A streamed response is never read from or stored in the cache. The
cache stores whole responses; the stream path never holds one; it hands
chunks to the client as they arrive. Caching streams would mean
buffering a copy of every chunk, rebuilding a response from them (tool
call deltas and the usage chunk included), and replaying a stored
response as a well-formed event stream, with the class rules (`none`,
`exact`, `both`, and no caching for a request a transform rewrites)
applied in a second place. That is a change of its own, not part of the
store.

---

**Next:** [prompt-caching.md](prompt-caching.md) for provider-side caches and cached-token
pricing; [sessions.md](sessions.md) to keep a conversation on one endpoint. ·
[Docs index](README.md)
