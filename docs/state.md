# Runtime state store

Some of what the gateway learns while serving is state: an endpoint
cooling down after a 429, a tripped circuit breaker, money spent against
a budget, the endpoint a session is bound to, the strictest data class a
conversation has carried. The `state:` section names the store that kind
of state is kept in.

The only backend today is `memory`, the default. It keeps state in the
memory of each worker process, which is how the gateway has always
behaved: with no `state:` section, or with `backend: memory`, nothing
changes. The section exists so that a backend several processes can
share is a configuration change, not a code change, and so its shape is
settled now. No state is read from or written to the store yet; each
kind moves onto it separately.

## The section

```yaml
state:
  backend: memory      # the only backend for now
  prefix: routellm/    # prepended to every key
  timeout_ms: 50       # longest one store call may take
  refresh_ms: 1000     # longest a local copy of shared state may be read
  # path: /var/lib/routellm/state.db   # a file-backed backend's file
```

| Key | Default | Meaning |
|---|---|---|
| `backend` | `memory` | Which backend holds the state. An unknown name stops startup and lists the known ones. A backend whose package is not installed stops startup and names the extra to install. |
| `prefix` | `routellm/` | Namespace for every key, so several gateways can share one backend without seeing each other's state. |
| `timeout_ms` | `50` | A call that takes longer fails as if the store were down. Positive. |
| `refresh_ms` | `1000` | How stale a local copy of shared state may get before it is read again. Positive. |
| `path` | none | The file of a file-backed backend: required by such a backend and refused by any other, so it cannot look like persistence that is not there. A relative path resolves against the config file that sets it. The file is created `0600` in a `0700` directory; a symlink, or a directory or file that others can read, stops startup. |

Unknown keys stop startup, as in every other server section.

## What the memory backend shares

Nothing, between processes. Each worker, and each replica, has its own
store, and a restart empties it. Within one process it is exact: every
operation is atomic across tasks and threads.

With `--workers N` or several replicas, every limit held in memory is
per process (see "One process, one app" in [deploy.md](deploy.md)).

An endpoint's `max_concurrency` slots are not part of this design and
stay in each process whatever the backend: sharing them needs leases
that a crashed worker cannot leave held. See
[resilience.md](resilience.md#concurrency-limit).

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
a conversation's class floor, without any error. The memory backend is
atomic, so it never refuses.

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

The memory backend does not fail while the process runs.
