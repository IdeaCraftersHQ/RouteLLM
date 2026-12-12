# Runtime state store

Some of what the gateway learns while serving is state: an endpoint
cooling down after a 429, a tripped circuit breaker, money spent against
a budget, the endpoint a session is bound to, the strictest data class a
conversation has carried. The `state:` section names the store that kind
of state is kept in.

Two backends exist. `memory`, the default, keeps state in the memory of
each worker process, which is how the gateway has always behaved: with
no `state:` section, or with `backend: memory`, nothing changes.
`sqlite` keeps it in one file that every worker process on the host
shares. No state is read from or written to the store yet; each kind
moves onto it separately, so choosing `sqlite` today changes nothing a
request sees.

## The section

```yaml
state:
  backend: sqlite      # or memory, the default
  path: /var/lib/routellm/state.db   # sqlite only
  prefix: routellm/    # prepended to every key
  timeout_ms: 50       # longest one store call may take
  refresh_ms: 1000     # longest a local copy of shared state may be read
```

| Key | Default | Meaning |
|---|---|---|
| `backend` | `memory` | Which backend holds the state: `memory` or `sqlite`. An unknown name stops startup and lists the known ones. A backend whose package is not installed stops startup and names the extra to install. |
| `prefix` | `routellm/` | Namespace for every key, so several gateways can share one backend without seeing each other's state. |
| `timeout_ms` | `50` | A call that takes longer fails as if the store were down. Positive. For `sqlite`, three quarters of it is how long a call waits for another process's write lock; see [the limit for fail-closed state](#how-often-it-refuses-and-the-limit-for-fail-closed-state) before relying on it for money or privacy state. |
| `refresh_ms` | `1000` | How stale a local copy of shared state may get before it is read again. Positive. |
| `path` | none | The file of a file-backed backend (`sqlite`): required by such a backend and refused by any other, so it cannot look like persistence that is not there. A relative path resolves against the config file that sets it. The file is created `0600` in a `0700` directory; a symlink, or a directory or file that others can read, stops startup. |

Unknown keys stop startup, as in every other server section.

## What the memory backend shares

Nothing, between processes. Each worker, and each replica, has its own
store, and a restart empties it. Within one process it is exact: every
operation is atomic across tasks and threads.

With `--workers N` or several replicas, every limit held in memory is
per process (see "One process, one app" in [deploy.md](deploy.md)).
The response cache (`cache.db_path`) and quota counters (`quota.path`) are
not `state:` keys: each has its own SQLite file that every worker on the host
already shares ([cache.md](cache.md), [quotas.md](quotas.md)).

An endpoint's `max_concurrency` slots are not part of this design and
stay in each process whatever the backend: sharing them needs leases
that a crashed worker cannot leave held. See
[resilience.md](resilience.md#concurrency-limit).

## The sqlite backend

```sh
pip install 'routellm[state]'
```

```yaml
state:
  backend: sqlite
  path: /var/lib/routellm/state.db
```

`sqlite` keeps the state in one SQLite file, through the key-value store
of the `hop-top-kit` package (the `state` extra; imported only when this
backend is selected). Without the extra, startup stops and names it.

What it shares, and between whom:

- **The worker processes of one host.** Every process that opens the
  file (`--workers N`, or several servers given the same `path`) reads
  and writes the same state, and the state outlives a restart.
- **Not hosts.** Replicas on different machines each need their own
  file; they share nothing. A store several hosts can reach is a
  different backend.
- **Atomic.** `cas` is one statement and `incr` one transaction that
  takes the write lock before it reads, so both hold across every
  process on the file, and startup accepts money and privacy state on
  it.

The file:

- `path` is required. It is created `0600` in a `0700` directory, like
  every state file; the write-ahead log and its index beside it
  (`<path>-wal`, `<path>-shm`) take the same mode.
- It must be on a local filesystem. Write-ahead logging needs shared
  memory between the processes, which network filesystems do not
  provide.
- Expiry follows the wall clock, so processes agree on it; a TTL is kept
  to the millisecond.

Each call runs on a thread the store owns, so a call waiting for
another process's write lock never stalls the server's event loop. A
call stops waiting for the lock after three quarters of `timeout_ms`
and fails having changed nothing, and says so (below). One that runs
into `timeout_ms` itself (it was queued behind other calls, or got the
lock at the last moment) fails for its caller but may still apply
afterwards, as with any store behind a timeout. A call still queued
when its caller gives up is dropped without running, but the caller
cannot tell it from one that was running, so both count as unknown.

### How often it refuses, and the limit for fail-closed state

A write normally takes well under a millisecond. What refuses requests
is the rare write that does not: one process's slow write holds the
file's write lock, the other processes' writes wait for it, and since
each process runs its calls one at a time, every call queued behind a
slow one (reads included) misses `timeout_ms` with it. Three failures
in a row then open the breaker, and every call in that process is
refused for five seconds.

`benchmarks/state_sqlite.py` measures this: N worker processes share
one file through the real store and guard, serving simulated requests
(a `get`, a bounded `incr`, sometimes a `cas` and a `put`) at a fixed
rate. On a shared 16-core machine under heavy other load, with memory
under pressure, where a plain 4 KB file write without any sync took
over 100 ms several times a minute and up to a few seconds:

| Setting | Refused requests (median per cell, 3 runs each) |
|---|---|
| `timeout_ms: 50`, as shipped; 2 to 8 workers, 50 to 1000 req/s | 65 to 90 % |
| `timeout_ms: 250`, same loads | 35 to 85 % |
| without the breaker, `timeout_ms: 50`; 2 or 8 workers, 50 or 200 req/s | 25 to 36 % |
| without the breaker, `timeout_ms: 250`, same loads | 19 to 28 % |
| without the breaker, `timeout_ms: 1000`; 4 workers | 13 % at 50 req/s, 22 % at 200 req/s |

No setting came near one refusal in ten thousand, at any load: in a
separate run, a single worker at 10 requests a second, with no other
process on the file, refused more than a third of them at 50 ms. The
rate follows how often the disk stalls, not the request rate, so a
longer timeout buys little and makes every stall that long for each
waiting request. The default stays at 50 ms.

The disk-sync level explains part of it. kit's connection keeps
SQLite's default, `synchronous=FULL`, which syncs the log on every
commit; the same statements at `synchronous=NORMAL` (sync only when the
log is copied back into the database) refused roughly half as many
requests on the same machine (for example 36 % against 10 % at 8
workers, 200 req/s, 50 ms), but still far above the line, since writes
stalled without any sync at all.

So: the sqlite backend holds money or privacy state (fail closed) only
on a host whose small file writes finish well inside `timeout_ms` nearly
every time. Run the benchmark on the host first:

```sh
python -m benchmarks.state_sqlite run --dir /var/lib/routellm/bench \
    --procs 4 --rates 200 --timeouts 50 --duration 60 --repeats 3 --out state.jsonl
python -m benchmarks.state_sqlite report state.jsonl
```

If it refuses more than one request in ten thousand there, keep
fail-closed state off sqlite on that host and use a network backend.

## The interface

A backend stores bytes under string keys, each with an optional expiry.
An expired entry is absent to every operation. Beyond `get`, `get_many`,
`list` by prefix, `put` and `delete`, it provides two operations that
check and update in one step:

- `cas` writes only if the entry is still what the caller read: absent,
  or present with exactly the expected bytes. The new value takes the
  TTL passed with it; a refused swap changes nothing. Values are
  compared, not versions, so the same bytes written twice compare equal;
  state that must tell those writes apart carries a counter inside its
  value.
- `incr` adds a signed 64-bit step to a counter; a missing key counts as
  0. A positive step that would take the counter past a ceiling is
  refused, and a refusal changes nothing and creates nothing. A zero or
  negative step always applies, so a refund never fails. A result
  outside 64 bits is an error and changes nothing.

Counters are stored as plain decimal bytes (`42`, `-7`; no sign on
positive numbers, no leading zeros, no `-0`), so what `incr` wrote reads
back with `get` and can be the expectation of a `cas`. Incrementing any
other value is an error and changes nothing.

A TTL given to `incr` applies only when that call creates the counter. A
live counter keeps the expiry it was created with, so a counter with a
TTL counts within a fixed window: a per-minute rate counter created with
a 60-second TTL starts again from 0 once that minute's entry expires,
however many increments it took meanwhile.

A backend declares whether those two are atomic across every process
that shares it. Startup refuses a backend that is not atomic when the
configuration turns on money or privacy state (a payment budget, a
comparison budget, the decision step's sticky class floor): checking
then updating in two steps lets concurrent workers overspend, or lower
a conversation's class floor, without any error. The memory and sqlite
backends are atomic, so they never refuse.

## When the store is unreachable

A store call that fails or exceeds `timeout_ms` is a failure. After
three failures in a row the store is skipped for five seconds: calls
fail at once instead of each waiting out the timeout, then the next call
tries the store again.

What a failure means depends on the kind of state, and each kind keeps
to this rule once it is kept in the store:

| Kind | Examples | When the store fails |
|---|---|---|
| Quality | cooldowns, breaker trips, session bindings | **Fail open**: the process carries on with what it knows locally. Routing may be less well informed; no request is refused because of the store. |
| Money | payment budget, comparison budget | **Fail closed**: a payment is refused, a comparison call is skipped. Spending that cannot be counted is not allowed. |
| Privacy | the sticky class floor | **Fail closed**: the strictest class applies. A floor that cannot be read is not lowered. |

The memory backend does not fail while the process runs. The sqlite
backend fails when its file cannot be read or written, or when another
process holds the write lock for longer than three quarters of
`timeout_ms`.

## What a failed call did

A failed call raises `StateUnavailable`. Its `unchanged` attribute says
what the caller may assume:

- `unchanged` is true: the call changed nothing and may be repeated as
  it is. The store says this only when it is certain: the breaker
  skipped the call, the store was closed, or (sqlite) the file was
  locked by another process for the whole wait, so the lock was never
  taken.
- `unchanged` is false: the outcome is unknown. A call that timed out
  may already have been applied, or may still be applied after the
  caller gave up; any other failure may have come after the write.

Recovering from an unknown outcome depends on the operation:

| Operation | After an unknown outcome |
|---|---|
| `get`, `get_many`, `list` | Read only: repeat freely. |
| `put`, `delete` | May land late, over a newer write. Repeat only where the last write winning is acceptable; otherwise write with `cas`. |
| `incr` | Never repeat blindly: the first may have counted, and a repeat counts twice. A budget or quota treats the step as spent and does not refund it; refusing a little early is the safe side, and refunding a step that never landed would let the limit be exceeded. A count that must be exact is kept with `cas` instead. |
| `cas` | Read the entry again. If its value carries the caller's own token (a request or operation id inside the value), the swap applied. Otherwise it has not applied yet but still may while the entry holds the expected bytes: before acting on "not applied", move the entry off those bytes with a `cas` of your own (for a create, `cas(key, None, <void marker>)`), after which the first can no longer land. |

Money and privacy state fail closed on any failure, whatever its
`unchanged`: the request is refused, or the stricter class applies.
`unchanged` only tells the holder whether a retry, or a later request,
must first find out what the failed call did.

---

**Next:** [deploy.md](deploy.md#one-process-one-app) to size workers and replicas;
[adapters.md](adapters.md) to extend the gateway with a new client dialect. ·
[Docs index](README.md)
