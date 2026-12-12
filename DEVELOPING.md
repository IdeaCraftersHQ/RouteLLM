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
feature skip when its extra is not installed; see "Optional test groups"
for what runs where.

`make test` runs tests in parallel via `pytest-xdist` using
`PYTEST_ARGS ?= -n auto --dist loadfile`, which keeps each test file's
module- and session-scoped fixtures on a single worker. Override
`PYTEST_ARGS` to disable parallelism or pass extra pytest flags:

```sh
make test PYTEST_ARGS="-n 0"
make test PYTEST_ARGS="-n 0 -k test_config"
```

Server tests spawn subprocess servers and open many sockets. The test
session raises its own soft open-file limit (up to 8192, never above the
hard limit) at start, so a low default such as 256 in a macOS ssh session
needs no `ulimit -n`. Where the hard limit is itself low, multi-file runs
may still fail with spurious connection errors; raise it first.

The server (`routellm/openai_server.py` et al.) listens on port 6060.

## Optional test groups

A test that needs an optional piece (an extra, a binary, a model) skips
when it is missing, and the skip reason names what to install
(`pytest -rs` lists them). Each such piece is a named group in
`routellm/tests/optional.py`. `ROUTELLM_REQUIRE` lists the groups a run
must exercise, comma-separated; for a listed group a missing piece fails
the test instead of skipping it, so a CI job cannot pass without running
what it exists for. An unknown group name is an error.

```sh
ROUTELLM_REQUIRE=metrics,telemetry python -m pytest routellm/tests -q -rs
```

New tests needing an optional piece use `optional.importorskip(module,
group)` or `@pytest.mark.needs("<group>")`, not `pytest.importorskip` or
`skipif`, so the requirement applies to them.

| Group | Needs | Run locally | CI job |
|---|---|---|---|
| `xrr` | the xrr binary (see "Cassette tests") | `XRR_BIN=<path> python -m pytest routellm/tests/test_cassette_*.py` | `litellm` (both) |
| `pairing` | `pairing` extra | `pip install -e '.[dev,serve,pairing]'`, then the suite | `pairing`, `litellm` |
| `metrics` | `metrics` extra | `pip install -e '.[dev,serve,metrics]'`, then the suite | `pairing`, `litellm` |
| `telemetry` | `telemetry` extra | `pip install -e '.[dev,serve,telemetry]'`, then the suite | `pairing`, `litellm` |
| `fit` | `fit` extra | `pip install -e '.[dev,serve,fit]'`, then `python -m pytest routellm/tests/test_quality_*.py` | `pairing` |
| `adapters` | `adapter-sdks` extra (anthropic, cohere, google-genai, ollama clients) | `pip install -e '.[dev,serve,adapter-sdks]'`, then `python -m pytest routellm/tests/adapters` | `adapters` |
| `redact` | `redact` extra and both spaCy models (docs/redact.md) | install both, then `python -m pytest routellm/tests/test_redact_*.py` | `redact` |
| `redact-encrypt` | `redact-encrypt` extra | `pip install -e '.[dev,serve,redact-encrypt]'`, then `python -m pytest routellm/tests/test_redact_*.py` | `redact` |
| `state` | `state` extra (hop-top-kit, the `sqlite` state backend) | `pip install -e '.[dev,serve,state]'`, then `python -m pytest routellm/tests/test_state_*.py routellm/tests/test_lazy_imports.py` | `state` |
| `ml` | `ml` extra (torch, transformers, datasets, huggingface_hub; ranges in `pyproject.toml`) | on Linux, `pip install 'torch>=2.13.0,!=2.14.*,<2.16' --index-url https://download.pytorch.org/whl/cpu` first (the default Linux wheel pulls the CUDA libraries); then `pip install -e '.[dev,serve,ml]'` and the ML/router tests (see `.github/workflows/tests.yml`) | `ml` |

`make test` uses `uv run`, which resolves every extra at once; to install
`fit` or `pairing` use `pip` as above.

The entry-point plugin tests (`test_decision_entry_points.py`) need no
group: the fixture writes the test plugin's installed layout directly, so
they run in every job.

Skips that remain on purpose:

- **By design** (an impossible combination, never runs anywhere): the
  dialect conformance cases a dialect cannot express. Text completions
  take one prompt with no system role and no history, and have no image
  input and no tools; Ollama's `generate` takes one prompt and has no
  tools. Ten tests; the reason names the missing capability.
- **Local only**: `test_no_network.py`'s live-network test (marker
  `network`) checks that the socket blocker lets a real connection
  through when lifted. It contacts the internet, so no CI job runs it.
  Run it with `ROUTELLM_TEST_NETWORK=1 python -m pytest
  routellm/tests/test_no_network.py -m network`.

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
Messages dialect, the `ollama_chat/` native route, the README
quickstart request, and embedding answers (vector length and usage)
through `/v1/embeddings` to an `openai/` endpoint and through the
Ollama dialect's `/api/embed` to an `ollama/` endpoint.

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
`xrr` in `ROUTELLM_REQUIRE` (or `ROUTELLM_REQUIRE_XRR=1`) they fail
instead (see "Optional test groups"); the CI `litellm` jobs build
the binary at the same commit and set it, so the cassettes are replayed
against both ends of the litellm range.

**Re-recording.** Cassettes were recorded once from a local Ollama
server (no credentials) serving `qwen3:4b-instruct-2507-q4_K_M` (see
`routellm/tests/cassette_world.py`), and `nomic-embed-text` for the
embedding cassettes (`test_cassette_embeddings.py`). To re-record, with
those models pulled and Ollama on its default port:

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

**Anthropic `count_tokens`.** `test_usage_estimate_cassette.py` replays the
real API (the `provider_api` estimator). Record with a key, which only the
proxy forwards as a header that is neither matched nor saved:

```sh
XRR_MODE=record ROUTELLM_XRR_UPSTREAM=https://api.anthropic.com ANTHROPIC_API_KEY=... \
  python -m pytest routellm/tests/test_usage_estimate_cassette.py -q
```

A key not scoped to a workspace also needs `ANTHROPIC_WORKSPACE_ID=wrkspc_...`
(sent as the `anthropic-workspace-id` header, neither matched nor saved).
An answer without a count (an error) is never kept: the pair is deleted and
the test fails with the API's message.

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
