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
  honoured. Files it names (`auth.keys_file`, `policy:`, `quality_from:`)
  resolve against its directory, so mount them under `/etc/routellm/`
  too. Credentials come from the environment (`api_key_env:` on each
  endpoint): pass them with `-e` or `--env-file`.
- **Flags.** The entrypoint is
  `python -m routellm.openai_server --host 0.0.0.0 --port 6060`, and the
  command defaults to `--routers random`. Arguments after the image name
  replace that command, so `docker run ... routellm --routers random
  --strict-registry` keeps the host and port. The health check probes
  port 6060: do not move it with `--port`; remap it with `-p` instead.
- **Health.** `HEALTHCHECK` calls `GET /health`, which needs no key
  even when `auth:` is on.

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
the same names and defaults; `--port`, `--workers` and `--verbose`
concern the process and are not settings. `host` binds nothing: it is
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
