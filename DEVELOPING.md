# Developing RouteLLM

## Recommended: devcontainer

Open this repo in a devcontainer (VS Code: `Reopen in Container`, or
GitHub Codespaces). Preinstalled:

- `uv` — Python package/venv manager
- `python 3.12` — within `requires-python = ">=3.11"`
- `pre-commit` — git hook runner
- `gh` — GitHub CLI
- `make` — task runner

After opening, a `.venv` is created and the `dev` and `serve` extras are
installed automatically. Run the test command printed at the end of
`postCreateCommand`:

```sh
PYTHONPATH=. python -m pytest routellm/tests -q
```

## Local setup without the container

Needs only `uv`. The Makefile creates a Python 3.11 venv (the floor of
`requires-python`) with the package installed editable plus the `dev` and
`serve` extras:

```sh
make install
.venv/bin/python -m pytest routellm/tests -q
make lint
```

The editable install puts the package on the path; no `PYTHONPATH` is
needed. CI runs the suite on Python 3.12.

`make test` runs the suite through `uv run` with the `dev`, `serve`,
`metrics` and `telemetry` extras. In project mode uv resolves every
extra, including the git-URL ones (`pairing`, `fit`), so it needs network
access to those repositories the first time. Tests for an optional
feature skip when its extra is not installed; CI runs the suite both
ways.

Server tests spawn subprocess servers and open many sockets. The test
session raises its own soft open-file limit (up to 8192, never above the
hard limit) at start, so a low default such as 256 in a macOS ssh session
needs no `ulimit -n`. Where the hard limit is itself low, multi-file runs
may still fail with spurious connection errors; raise it first.

The server (`routellm/openai_server.py` et al.) listens on port 6060.

## Cassette tests

The suite blocks every non-loopback connection, so most server tests
talk to hand-written fakes on 127.0.0.1. The cassette tests
(`routellm/tests/test_cassette_*.py`) instead replay bytes a real model
server produced: the endpoint's `api_base` points at
[xrr](https://github.com/hop-top/poly-xrr)'s HTTP record/replay proxy
(`xrr http serve`), which answers from YAML cassettes committed under
`routellm/tests/cassettes/<test module>/<test name>/`. The harness is
`routellm/tests/xrr_upstream.py` (fixture `xrr_upstream`, base URL in
`.url`); it works for in-process tests and for subprocess servers.

They cover what depends on the upstream's real bytes: cost and token
counts from a real usage object (and the usage chunk at stream end),
prompt-cache counts, a real error body classified into a failure class,
a real tool-call answer through chat completions and the Anthropic
Messages dialect, the `ollama_chat/` native route, and the README
quickstart request.

**Replay is the default** and the only mode CI uses. The upstream is
never contacted; a request with no recorded answer fails the test with
xrr's nearest recorded request. Requests match on the parts of the body
that say what is asked (model, messages, stream flags, tools; see
`routellm/tests/xrr_routes.yaml`), so a sampling knob or a client-library
default that changes between litellm releases does not break a match.
No request header is matched or saved.

**The binary.** The tests need the `xrr` binary built from
`hop-top/poly-xrr` at commit `d132584` (`XRR_COMMIT` in
`xrr_upstream.py`; the HTTP proxy is not in a tagged release yet). It is
found through `XRR_BIN`, else `PATH`:

```sh
git clone https://github.com/hop-top/poly-xrr && cd poly-xrr
git checkout d132584c27077647afe1d869847e86246144707a
cd go && go build -o ~/.local/bin/xrr ./cmd/xrr
```

Without it the cassette tests skip, naming how to install it. With
`ROUTELLM_REQUIRE_XRR=1` they fail instead; the CI `litellm` jobs build
the binary at the same commit and set it, so the cassettes are replayed
against both ends of the litellm range.

**Re-recording.** Cassettes were recorded once from a local Ollama
server (no credentials) serving `qwen3:4b-instruct-2507-q4_K_M` (see
`routellm/tests/cassette_world.py`). To re-record, with that model
pulled and Ollama on its default port:

```sh
XRR_MODE=record ROUTELLM_XRR_UPSTREAM=http://127.0.0.1:11434 \
  python -m pytest routellm/tests/test_cassette_*.py -q
```

A recording run refuses to start without `ROUTELLM_XRR_UPSTREAM`, and
under CI. Each test's directory is rewritten as a whole. Only the proxy
reaches the upstream; the test process stays behind the socket blocker.
The prompts are short, use temperature 0 and a fixed seed, and the tests
assert structure (what the gateway carries against what the upstream
sent, read back from the cassette), never the model's wording.

**Review before committing.** Read every new or changed cassette file;
decode the base64 `message_b64` frames of `sse-*` files. Nothing that
identifies a machine or a person may be committed: no hostnames, user
names, home or volume paths, keys. Ollama's `/api/show` answer carries
the local Modelfile path, so the harness keeps only the fields litellm
reads from it (`SCRUB_ANSWERS`). If anything else turns up, change the
inputs and re-record rather than editing a recorded answer by hand.

**Not cassette-backed, on purpose.** Metrics, tracing, session affinity
and quotas do not depend on what the upstream says, only that it
answered, so fakes test them as well. The overhead benchmark measures
time, which a replay does not reproduce. Failure modes that must be
produced on demand (a stream broken midway, rate-limit reset headers,
timeouts, 5xx retries) stay on the programmable fake
(`routellm/tests/fake_upstream.py`).

## Your local instance config

The server discovers its config; it does not read one from the repo.
Put your own instance config in the user layer:

```sh
mkdir -p ~/.config/routellm
cp config.example.yaml ~/.config/routellm/config.yaml
```

Then `python -m routellm.openai_server` needs no `--config` at all.
`config.example.yaml` and `examples/multitier.yaml` are samples to copy
from, never configuration.

To override a few keys for this checkout only, write `./.routellm.yaml`
— it is gitignored, merges over the user layer, and `null` deletes a key
the user layer set. Check what is in effect with:

```sh
python -m routellm.config paths   # every searched location, used or absent
python -m routellm.config show    # the merged result, each key's origin
```

## Extensions

Extensions live under `extensions/<name>/` with their own `pyproject.toml`.
Install one into the active environment with:

```sh
pip install -e extensions/<name>
```

## Make targets

`make help` lists them: `install`, `build`, `test`, `lint`, `fmt`,
`check`, `clean`, `install-hooks`. There is no `mise.toml`.
