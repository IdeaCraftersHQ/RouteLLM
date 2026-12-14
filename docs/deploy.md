# Deploying the server

Three ways to run the OpenAI-compatible server: the container image, the
compose example (the server plus one local model), or your own ASGI
process built with the application factory.

## Docker

The `Dockerfile` at the repo root builds the server with the `serve`
extra. It runs as an unprivileged user and listens on port 6060.

```sh
docker build -t routellm .
docker run --rm -p 127.0.0.1:6060:6060 \
  -v "$PWD/config.yaml:/etc/routellm/config.yaml:ro" \
  routellm
curl -s http://127.0.0.1:6060/health
```

- **Config.** Mount it at `/etc/routellm/config.yaml`. That is the
  system layer of the config chain, the only layer whose governance keys
  (`policy:`, and endpoint governance while a policy is loaded) are
  honoured. Files it names (`auth.keys_file`, `auth.service_keys_db`,
  `policy:`, `audit.hmac_key_file`, `quality_from:`) resolve against its
  directory, so mount them under `/etc/routellm/` too. Writable stores
  (`quota.path`, `cache.db_path`, `audit.path`, `service_keys_db`) need a
  volume the `routellm` user (UID 10001) owns, mode `0700`. Credentials come
  from the environment (`api_key_env:` on each endpoint or credential): pass
  them with `-e` or `--env-file`.
- **Flags.** The entrypoint is
  `python -m routellm.openai_server --host 0.0.0.0 --port 6060`, and the
  command defaults to `--routers random`. Arguments after the image name
  replace that command, so `docker run ... routellm --routers random
  --strict-registry` keeps the host and port. The health check probes
  port 6060: do not move it with `--port`; remap it with `-p` instead.
- **Health.** `HEALTHCHECK` calls `GET /health`, which needs no key
  even when `auth:` is on (without one it answers liveness only; see
  [Reloading the config](#reloading-the-config)).

### Listening on 0.0.0.0

Outside a container the server binds `127.0.0.1` by default. In the
image it binds `0.0.0.0`, or the published port would reach nothing.
Without an `auth:` section in the config, the server logs a warning at
startup: anyone who can reach the port can use it, and spend on every
upstream it can call. Publish the port on loopback only
(`-p 127.0.0.1:6060:6060`), or configure `auth:` (see
`config.example.yaml`) before you publish it more widely.

### Models that run in process

The default image runs the `random` router, and threshold routing over
the tiers of the config. The `mf`, `bert`, `causal_llm` and `sw_ranking`
routers load a model and need the `ml` extra as well. Build that variant
with the CPU wheels of torch:

```sh
docker build -t routellm:ml \
  --build-arg EXTRAS=serve,ml \
  --build-arg PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu \
  .
docker run ... routellm:ml --routers mf
```

The model weights download on first use into the container's home
directory. Mount a volume at `/home/routellm/.cache` to keep them
between runs.

## Compose

`examples/compose/` runs the gateway in front of one local
OpenAI-compatible upstream, an Ollama server holding one small model:

```sh
docker compose -f examples/compose/compose.yaml up -d --build
curl -s http://127.0.0.1:6060/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "default", "messages": [{"role": "user", "content": "Hi"}]}'
docker compose -f examples/compose/compose.yaml down
```

The first start pulls the model into a named volume, then starts the
gateway. `examples/compose/config.yaml` declares one endpoint on the
upstream and a `default` tier over it. Add endpoints and tiers there; a
hosted endpoint takes its key from the environment of the `gateway`
service.

## The application factory

`routellm.openai_server.create_app` builds the FastAPI app from explicit
settings, so another process can serve it, mount it, or test it.
Importing the module reads no flags and builds nothing.

```python
from routellm.openai_server import ServerSettings, create_app

app = create_app(ServerSettings(config="config.yaml", routers=["random"]))
# or field by field:
app = create_app(config="config.yaml", strong_model="big", weak_model="small")
```

`ServerSettings` has one field per command-line flag (`config`,
`no_user_config`, `routers`, `strong_model`, `weak_model`,
`default_threshold`, `strict_registry`, the payment options, ...), with
the same names and defaults; `--port`, `--workers`,
`--timeout-worker-healthcheck` and `--verbose` concern the process and
are not settings. `host` binds nothing: it is
what the server is told it listens on, so set it to the address you bind
and the `auth:` warning above stays accurate.

Nothing is loaded when the app is built. The config, the endpoint
registry and the router models are loaded by the app's lifespan, at
startup, and configuration errors are raised there too. One is a config
with no `default` tier under `tiers:` and neither `strong_model` nor
`weak_model` set: nothing to route into (`config.example.yaml` shows a
`default` tier). Setting only one of the two is refused by `create_app`
itself. A runner that serves the app directly (uvicorn, hypercorn, or
`TestClient` in a test) runs the lifespan for you. An app mounted inside
another one does not get its own lifespan run; the parent has to enter
it:

```python
from contextlib import asynccontextmanager

from fastapi import FastAPI

from routellm.openai_server import create_app

gateway = create_app(config="config.yaml")


@asynccontextmanager
async def lifespan(_app):
    async with gateway.router.lifespan_context(gateway):
        yield


app = FastAPI(lifespan=lifespan)
app.mount("/llm", gateway)
```

### uvicorn --factory

`create_app_from_env` builds the app from the flags in
`ROUTELLM_SERVER_ARGS`, a shell-quoted string, or from the defaults
when it is unset. The config is discovered as usual (system, user,
project, `ROUTELLM_CONFIG`).

```sh
ROUTELLM_SERVER_ARGS="--routers random --host 0.0.0.0" \
  uvicorn --factory routellm.openai_server:create_app_from_env \
  --host 0.0.0.0 --port 6060
```

The runner binds, so `--port` and `--workers` in that string are
ignored; pass them to uvicorn. `python -m routellm.openai_server
--workers N` uses the same factory and passes its own flags this way.

## One process, one app

The server keeps its state in its process: the loaded controller, the
cooldowns of rate-limited upstreams, the response cache handle, the
`--payment-budget` ledger. Several
apps can be built in one process, but only one can be served at a time.

Run one server process per container and scale by adding containers.
`--workers N`, or several replicas, means N independent copies of that
state: each has its own budget and its own cooldowns, so a budget of
`$1.00` across four workers allows up to `$4.00`.

Two stores are shared by every worker on one host, because they live in
SQLite files on local disk: the response cache (`cache.db_path`) and quota
counters, budgets, rate windows and the spend ledger (`quota.path`). `access:`
budgets or rate limits under `--workers > 1` refuse to start without
`quota.path`. Replicas on different hosts share neither.

The `state:` section can name a store the worker processes of one host
share (`backend: sqlite`, see [state.md](state.md)), but no state uses it
yet: cooldowns, breakers, budgets and session bindings are still per
process whatever it names.

## A failed start

The config is loaded when the server starts, so a config that does not
validate stops the server before it serves. `python -m
routellm.openai_server` then exits with status 3, with or without
`--workers`, so a supervisor (systemd, a container runtime) sees the
failure. With `--workers N`, the first worker that fails stops the
others.

Run by `uvicorn --factory --workers N` directly, the server stops the
same way but uvicorn's parent process exits with status 0. Detect a
failed start there with a health check (`GET /health`) rather than the
exit status, or start it through `python -m routellm.openai_server`.

## Reloading the config

Send the server process `SIGHUP` to reload its config without a
restart:

```sh
kill -HUP <server pid>
```

Or, to run a preflight check first and signal only when it passes:

```sh
routellm-reload --pid <server pid> --lint "<your preflight command>"
```

See [Reloading with a preflight](#reloading-with-a-preflight) below.

The whole config is built again exactly as a start builds it: the
layers are discovered again, layer pinning applies, every section is
validated and the policy and reachability checks run. Files the config
names are read again too: the `auth.keys_file` keys, the `policy:`
file, `quality_from:`. Service keys in `service_keys_db` and OIDC signing
keys need no reload: the database is read per request and the JWKS is
refetched after `jwks_ttl_s`. Then:

- **Accepted**: the new config is swapped in at once. Requests that
  arrive afterwards run on it; a request already running, a stream
  still being sent included, finishes on the config it started with,
  priced at the old prices. A key the keys file no longer lists stops
  working for new requests; one it adds starts working.
- **Rejected**: the server keeps serving the old config, whole; nothing
  of the new one applies, and it is not a failed start: the server
  keeps running and its exit status is not affected. The log names the error a fresh start on that
  config would fail with:
  `config reload rejected, still serving the previous config: <error>`.

Every attempt is logged: `config reload: started`, then either the
rejection or `config reload applied; changed: <sections>`, naming the
top-level sections that changed (and `auth` or `policy` when only the
file they name did). Section names only, never values. Logged at INFO
and ERROR; run with `--verbose` to see INFO.

The outcome is also on `GET /health` and, with `metrics.enabled`, on
`/metrics`. `/health` always answers 200 with `status`; the `config`
block is added for every caller when `auth:` is off, and with `auth:`
on only for a caller whose key `/metrics` would accept. Any other
caller gets `{"status": "online"}` with a 200, whatever stopped the key
check: no key, a wrong one, a client the key does not list, an OIDC
token the resolver refuses:

```json
{
  "status": "online",
  "config": {
    "digest": "3f9a0c4e7b21d856",
    "reloads": {"applied": 2, "rejected": 1, "restart_required": 0},
    "last_reload": "2026-12-14T09:30:00Z"
  }
}
```

- `reloads` counts every reload since the process started, by result:
  `applied`; `rejected` (the old config kept serving); `restart_required`
  (applied, except for sections only a restart changes, below).
- `last_reload` is the UTC time of the last reload that applied (either
  of the two that apply); `null` until one has.
- `digest` identifies what is in force: the merged config, the files it
  names that a reload reads again, and the command-line settings that
  shape routing. Equal on every worker and replica serving the same,
  different when anything but a secret differs. It changes on a reload
  that applied something, and not on a rejected one, nor on one that
  changed only restart-only sections. Use it to check that a reload
  took, or that replicas agree.

The metrics are `routellm_config_reloads_total{result}`,
`routellm_config_last_reload_success_timestamp_seconds` (absent until a
reload applies) and `routellm_config_info{digest}` (always 1); see
[metrics.md](metrics.md).

With `--workers N` all of this is per worker, on `/health` as on
`/metrics`: each worker counts its own reloads and holds its own
digest, and a request reaches one of them. After signalling every
worker, ask a few times, or scrape each worker, to see them all.

**What the digest covers.** The first 16 hex characters of a SHA-256
over canonical JSON (keys sorted) of:

- the merged config, with the restart-only sections as the process
  runs them;
- the files the config names that a reload reads again. `policy:`,
  `quality_from:` and `auth.oidc.jwks_file` are parsed and masked like
  the config; `auth.keys_file`, a `usage_estimator` tokenizer and a
  `prompt_file` count only by a SHA-256 of their bytes, never their
  content. Key files (`audit.hmac_key_file`, `redact.store.key_file`)
  are secrets and are left out, as are the files the server writes
  (databases, logs, reports). Only a regular file is read; a FIFO or
  device counts as present, never read;
- the command-line settings, except where it listens, how many workers,
  `--verbose` and which config file (`--config`, `--no-user-config`;
  the config they lead to is covered above).

**Secrets are masked before hashing.** Each is replaced by a fixed mask:

- the value of a key, at any depth, that names one. Names are compared
  normalised (`X-Api-Key` and `apiKey` read as `x_api_key` and
  `api_key`): one ending in `api_key(s)`, `access_key`, `auth_key`,
  `private_key` or `secret_key`; one with a word `secret(s)`,
  `password(s)`, `passwd`, `pwd`, `pass`, `passphrase`, `token`,
  `apikey(s)`, `credential(s)`, `authorization`, `bearer`, `cookie` or
  `dsn`; or one that is, as a whole, `auth`, `keys` or `tokens` (as a
  word in a longer name they are too common: `author`, `max_tokens`).
  A name ending `_env`, `_file` or `_path` says where a secret is and
  is kept;
- every value under a key ending `headers` (a map, a list of
  `{name, value}`, a list of `Name: value` strings);
- within any string: a URL's whole userinfo, wherever the URL stands
  (`https://TOKEN@host`, `redis://:pw@host`); in a string that is a
  URL, the value of a query or fragment parameter so named or named
  `key`, `sig`, `signature` or `code`; a `NAME=value` pair whose name
  is so named (`password=`, `PWD=` in libpq and ODBC strings,
  `OPENAI_API_KEY=` in an environment line); the value of a flag so
  named, after a space or `=` (`tool --password x`); a `Bearer` or
  `Basic` credential;
- in a list: the item after a flag so named or after `-p`, or the
  part after its `=` (`["--password", x]`, `["-p", x]`,
  `["--api-key=x"]`);
- any string in which the credential finder, with the matchers set
  under `redact.secrets`, sees a secret (a provider key format, a
  private-key block, a bearer token).

A secret held in some other shape, under a name none of these rules
know, is hashed like any value: the digest then changes with it, and
someone who knew every other byte of the config could test a guess at
it. Keep secrets in `api_key_env` and the like, which the config only
names. The hash is deliberately unkeyed: a keyed one would need a key
shared by every process to stay comparable, itself a secret to manage.

The build runs beside the requests being served, so they are not held
up. A signal that arrives while a reload runs is not run alongside it:
any number of them fold into one more reload after it, which reads the
config as it is by then.

**What carries over.** Circuit-breaker and rate-limit cooldown state of
endpoints (and endpoint keys) that are still configured, with the new
thresholds; an endpoint that was removed loses its state. Session
bindings, except those to an endpoint that was removed, which are
dropped so the session is routed afresh. Quota counters (they live in
the `quota.path` file), the cost ledger, the metrics series, the
response cache, the `--payment-budget` spend and the `state:` store: it is
opened once per process, and a reload checks what the new config would
keep in it against its backend, rejecting a config that needs an atomic
backend this one is not (a payment or comparison budget, the sticky
class floor).

**Routers.** A router whose inputs did not change is reused, not
loaded again. Its inputs are its name and class, the arguments in its
config section (a hosted router's `upstream` included), and, for an
argument that names a local file or directory, the size, modification
and change times, inode and device of it and of every entry under it,
symlinks followed. The server's working directory is part of it too. A
directory of more than 10,000 entries, or one that cannot be read, is
not compared: that router is rebuilt on every reload. For an argument
that is a hub ID, the revision the local Hugging Face cache points at
counts, so downloading a new revision into the cache before the reload
rebuilds the router. The log says
`router <name> reused: its build inputs are unchanged`, and for each
router built again, `router <name> built anew: <reason>`.

Only a changed, added or opted-out router is built, so a reload that
leaves the `bert` or `mf` section alone neither reads their weights
again nor holds a second copy in memory. A rebuilt or removed router is
freed once the requests still running on the previous config finish,
so memory peaks at the old and new copy of the routers that changed,
for that long. The old and new config share a reused router while those
requests finish; one that scores one prompt at a time still does, across
both. A checkpoint republished under the same hub ID, and not yet in
the local cache, is not fetched by a reload: restart to load it. The
shipped routers opt in; any other router, an extension's or a subclass
of a shipped one, is rebuilt on every reload unless its own class sets
`REUSE_ACROSS_RELOADS = True` (see `routellm/routers/base.py`).

**What needs a restart.** Command-line flags, the listen address and
the worker count are fixed for the life of the process; so are the
routes. A change to `cache:`, `metrics:`, `state:` or `telemetry:` is not applied:
the rest of the reload is, and the log says
`config reload: <sections> changed and needs a restart to take effect`.
With payments on (`--payment-provider` and a wallet key), a change to
which endpoints may charge (`pay:`) or to their `max_payment:` rejects
the reload; restart to change them.

**Secrets.** Endpoint credentials named by `api_key_env` and variables
interpolated into the config are read from the server process's
environment, and a signal does not change that environment. A rotated
key in the environment needs a restart; a changed variable *name* in
the config, pointing at a variable the process already has, reloads.

**Workers.** With `--workers N` each worker process holds its own config
and reloads on its own `SIGHUP`. Signal every worker, and only them:

```sh
routellm-reload --pid <parent pid> --workers --lint "<preflight>"
# or, by hand: children of the parent that multiprocessing spawned
pkill -HUP -P <parent pid> -f spawn_main
```

Not `pkill -HUP -P <parent pid>` alone: the parent's children include
multiprocessing's resource tracker, which `SIGHUP` ends. The parent is
uvicorn's supervisor, which handles `SIGHUP` itself by
restarting every worker: that is a restart, not a reload, and a config
that fails to start then stops the server. Signal a process only once
it is serving: before its startup completes, `SIGHUP` still ends it.
Several replicas behind a load balancer are signalled one by one.

On that restart the parent starts each replacement worker and waits for
it to finish starting before it retires the old one. A worker loads the
config and its routers before it serves; if that takes longer than
`--timeout-worker-healthcheck` (seconds, default 30) the parent logs
`New child process was not ready in time`, keeps the old worker and
stops the restart there, so some workers may still hold the old config.
Raise the flag when routers are slow to load. The same value is how long
the parent waits for a running worker to answer a health check before it
replaces it.

Where the platform has no `SIGHUP` (Windows) there is no reload; the
server starts and serves as usual.

### Reloading with a preflight

A reload runs every check a start runs, but not a deployment's own
preflight, such as a lint a start script runs before it starts the
server. `routellm-reload` (also `python -m routellm.reload_cli`) runs
that preflight, and sends `SIGHUP` only when it passes:

```sh
# a pid, a pidfile, or the launchd job that runs the server
routellm-reload --pid 4242 --lint "python lint.py --config host.yaml"
routellm-reload --pidfile /run/routellm.pid --lint "./preflight.sh"
routellm-reload --launchd com.example.routellm --lint "python lint.py"
# a --workers N server: give the parent; each worker is signalled
routellm-reload --pid <parent pid> --workers --lint "./preflight.sh"
```

- `--lint COMMAND` is split as a shell would split it and run without a
  shell, in the caller's environment; repeat it for several, each must
  exit 0 within `--lint-timeout` seconds (default 120), or it is stopped
  and counts as failed. A preflight that reads secrets from the environment needs them
  in the caller's environment, as the start script provides them to its
  own. To signal without one, say so: `--no-lint`.
- The server is found by `--pid`, `--pidfile` (a file holding the pid)
  or `--launchd LABEL` (the pid `launchctl list LABEL` reports;
  `launchctl` sees the caller's own domain only, so a LaunchDaemon
  needs `sudo`). Its
  command line must contain `--expect` (default
  `routellm.openai_server`), so a stale pid now held by another process
  is never signalled. It is looked up before the preflight and again
  after it.
- `--workers` signals each worker under the given process: a child
  whose command line carries multiprocessing's `spawn_main` or
  `--multiprocessing-fork`, or `--expect`. Never the process itself,
  whose `SIGHUP` restarts every worker, and never its other children,
  such as the resource tracker (see Workers above). A process that has
  workers is refused without `--workers`.
- Processes are read from `/proc` where there is one, else with `ps`
  and `pgrep` (children also with `pgrep` when the kernel shows no
  per-thread `children` lists).
- `--dry-run` runs the preflight and finds the server, then sends
  nothing.
- `--wait` reads the server's `/health` before the signal and then
  every 0.2 s until one of `config.reloads` moves, and exits by the
  result (table below); `--wait-timeout` (seconds, default 30) bounds
  it. The address is `--url`, else built from the server's `--host`
  and `--port` (a wildcard host is reached on loopback). Without
  `--port` the port is uvicorn's default, 8000, when uvicorn runs the
  server, and 6060 under `python -m routellm.openai_server`; for any
  other command line pass `--url`. With `auth:` on, `--key-env VAR`
  names the environment variable holding a key `/health` accepts; it
  is sent as a bearer token to that address only, never printed. A
  redirect is not followed, so the key never goes elsewhere: it counts
  as no record. Without a readable record before the signal (server
  unreachable, a redirect, an answer that is not a record or larger
  than 64 KiB, or `auth:` on and no key), nothing is sent. `--url` and
  `--key-env` need `--wait`. One process only: `--wait` with
  `--workers` is refused, since each worker counts its own reloads and
  a request reaches one of them.

It prints pids and its own messages, never a command line, an argument
or an environment value; the preflight's own output is passed through.

| Exit | Meaning |
|------|---------|
| 0 | Signal sent (with `--dry-run`: would be) |
| 1 | A preflight failed, timed out or could not run; nothing sent |
| 2 | Usage: no way to find the server, neither `--lint` nor `--no-lint`, a process with workers and no `--workers`, or no `SIGHUP` on this platform |
| 3 | No server: nothing at the pid, the pidfile missing or holding no pid, the launchd job not loaded or not running, the process not a routellm server, or no worker under it |
| 4 | Not permitted to signal the process |
| 5 | The processes cannot be looked at: no `/proc`, and `ps` or `pgrep` is missing or did not answer in time |
| 6 | `--wait`: the reload was rejected; the previous config still serves |
| 7 | `--wait`: applied, except sections that need a restart |
| 8 | `--wait`: no reload counted within `--wait-timeout` |
| 9 | `--wait`: no reload record to read before the signal (unreachable, a redirect, not a record, or hidden without a key); nothing sent |

Usage (2) also covers `--wait` with `--workers`, `--url` or
`--key-env` without `--wait`, and a `--key-env` variable that is not
set.

Without `--wait`, exit 0 means the signal was delivered, not that the
reload applied: the server decides that, and logs it and reports it on
`/health` as above.

---

**Next:** [access.md](access.md) to require keys before exposing the port;
[resilience.md](resilience.md) for what happens when an upstream fails;
[state.md](state.md) for what is and is not shared across workers. · [Docs index](README.md)
