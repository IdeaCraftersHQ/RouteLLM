"""Tests for the shipped examples and the samples in the docs.

`examples/multitier.yaml` is the one config in the repo whose tier
sides are almost all selectors, so it is the only place where a typo in
a tag, a term, or a tier name stays invisible until a server starts.
These tests load it, resolve every selector against a fake catalog, and
state that each of its documented entry points reaches an endpoint.

The models.dev catalog is never fetched: `_fetch_catalog` is patched
with records for the cloud models the example names, so the result does
not move when models.dev does.

The README Quickstart and the Python SDK pages are tested from their
own Markdown: the config, the server commands, the curl call and every
SDK sample are read out of the docs and run against local fakes.
"""

import importlib.util
import json
import re
import runpy
import shlex
import subprocess
import sys
import types
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlparse

import litellm
import pytest
import yaml
from litellm import ModelResponse

import routellm.controller
from routellm import pairing
from routellm.endpoints import EndpointRegistry, Selector
from routellm.pairing import ModelRecord, resolve_registry_pairings
from routellm.routers.base import Router
from routellm.routers.embeddings import (
    configure_embeddings,
    require_embeddings,
    reset_embedding_client,
)
from routellm.server_config import build_embedding_endpoint
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

REPO_ROOT = Path(__file__).resolve().parents[2]

EXAMPLE = REPO_ROOT / "examples" / "multitier.yaml"

#: The tiers an app is told to address by name, plus `default`.
ENTRY_TIERS = (
    "default",
    "coding",
    "copywriting",
    "design",
    "private",
    "vpn",
    "fast",
)

#: One record per `(provider, id)` the example's cloud endpoints map
#: onto. Endpoints whose litellm provider has no models.dev counterpart
#: -- Ollama and the OpenAI-compatible local server -- deliberately get
#: none: they are tag-only candidates, and their absence here is part of
#: what the example is written against.
FAKE_CATALOG = [
    ModelRecord(
        provider="anthropic",
        id="claude-sonnet-5",
        cost_input=2.0,
        cost_output=10.0,
        tool_call=True,
        reasoning=True,
        context=1000000,
        release_date="2026-06-29",
    ),
    ModelRecord(
        provider="anthropic",
        id="claude-haiku-4-5",
        cost_input=1.0,
        cost_output=5.0,
        tool_call=True,
        reasoning=True,
        context=200000,
        release_date="2025-10-15",
    ),
    ModelRecord(
        provider="openai",
        id="gpt-5.4",
        cost_input=2.5,
        cost_output=15.0,
        tool_call=True,
        reasoning=True,
        context=1050000,
        release_date="2026-03-05",
    ),
    ModelRecord(
        provider="openai",
        id="gpt-5.4-mini",
        cost_input=0.75,
        cost_output=4.5,
        tool_call=True,
        reasoning=True,
        context=400000,
        release_date="2026-03-17",
    ),
    ModelRecord(
        provider="google",
        id="gemini-3.1-pro-preview",
        cost_input=2.0,
        cost_output=12.0,
        tool_call=True,
        reasoning=True,
        context=1048576,
        release_date="2026-02-19",
    ),
    ModelRecord(
        provider="google",
        id="gemini-3.5-flash",
        cost_input=1.5,
        cost_output=9.0,
        tool_call=True,
        reasoning=True,
        context=1048576,
        release_date="2026-05-19",
    ),
    # models.dev namespaces openrouter ids by vendor, exactly as the
    # litellm model name does after its own prefix is stripped.
    ModelRecord(
        provider="openrouter",
        id="deepseek/deepseek-v4.1-flash",
        cost_input=0.15,
        cost_output=0.6,
        tool_call=True,
        reasoning=True,
        context=1048576,
        release_date="2026-09-10",
    ),
    # cohere ids are bare; litellm's `cohere_chat` maps onto them.
    ModelRecord(
        provider="cohere",
        id="command-a-03-2025",
        cost_input=2.5,
        cost_output=10.0,
        tool_call=True,
        reasoning=False,
        context=256000,
        release_date="2025-03-13",
    ),
    ModelRecord(
        provider="openai",
        id="text-embedding-3-small",
        cost_input=0.02,
        cost_output=0.0,
        tool_call=False,
        reasoning=False,
        context=8191,
        release_date="2024-01-25",
    ),
]


@pytest.fixture
def catalog(monkeypatch, tmp_path):
    """Patch the catalog fetch, and keep the snapshot out of $HOME."""
    monkeypatch.setenv(pairing.CATALOG_CACHE_ENV, str(tmp_path / "catalog.json"))
    monkeypatch.setattr(pairing, "_fetch_catalog", lambda: list(FAKE_CATALOG))
    return FAKE_CATALOG


@pytest.fixture
def config():
    """The example, loaded as the server loads it."""
    with open(EXAMPLE) as handle:
        return yaml.safe_load(handle)


@pytest.fixture
def resolved(config, catalog):
    """The example's registry with every selector resolved to a name."""
    registry = EndpointRegistry.from_config(config)
    resolve_registry_pairings(registry)
    registry.revalidate()
    return registry


def _endpoint_for(registry, name):
    """Walk from a tier or endpoint name down to one endpoint name.

    Parameters
    ----------
    registry : EndpointRegistry
        A registry whose selectors are already resolved.
    name : str
        Tier or endpoint name to start from.

    Returns
    -------
    str
        The endpoint reached by taking `strong` at every tier level.
    """
    seen = set()
    while registry.has_tier(name):
        assert name not in seen, f"cycle through {name}"
        seen.add(name)
        name = registry.get_tier(name).strong
    return name


def _reachable_endpoints(registry, name):
    """Return every endpoint reachable from a tier, by either side.

    Taking only `strong` proves one path; a governance restriction has
    to hold on all of them, because a failed level falls back to its
    sibling and a nested tier is descended by `weak`.

    Parameters
    ----------
    registry : EndpointRegistry
        A registry whose selectors are already resolved.
    name : str
        Tier or endpoint name to start from.

    Returns
    -------
    set[str]
        Every endpoint name reachable through any strong/weak descent.
    """
    found: set[str] = set()
    seen: set[str] = set()
    pending = [name]

    while pending:
        current = pending.pop()
        if not registry.has_tier(current):
            found.add(current)
            continue
        if current in seen:
            continue
        seen.add(current)
        tier = registry.get_tier(current)
        pending.extend([tier.strong, tier.weak])

    return found


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_example_loads_into_the_registry(config):
    """The example's `endpoints:` and `tiers:` survive a real load."""
    registry = EndpointRegistry.from_config(config)

    # Construction validates the tier graph: references, the shared
    # namespace, cycles, and depth.
    registry.revalidate()

    assert registry.names()
    assert set(ENTRY_TIERS).issubset(registry.tier_names())


def test_every_tier_side_names_a_tier_an_endpoint_or_selects(config):
    """No side is a stray string that happens to look like a name."""
    registry = EndpointRegistry.from_config(config)
    known = set(registry.tier_names()) | set(registry.names())

    for name in registry.tier_names():
        tier = registry.get_tier(name)
        for side in ("strong", "weak"):
            value = getattr(tier, side)
            if isinstance(value, Selector):
                continue
            assert value in known, f"{name}.{side} names {value!r}"


def test_local_endpoints_never_use_the_default_ollama_port(config):
    """Every local base URL is a tunnel, never Ollama's own 11434.

    11434 is whatever Ollama happens to run on the machine the server
    is started on; these endpoints mean the host at the far end of a
    tunnel, so pointing them there would silently answer from the
    wrong box.
    """
    registry = EndpointRegistry.from_config(config)

    for name in registry.names():
        api_base = registry.get(name).api_base or ""
        assert "11434" not in api_base, f"{name} points at the default port"


# ---------------------------------------------------------------------------
# Selector resolution
# ---------------------------------------------------------------------------


def test_every_selector_resolves_to_an_endpoint(resolved):
    """After resolution no side is a selector, and each names an endpoint."""
    endpoints = set(resolved.names())
    tiers = set(resolved.tier_names())

    for name in resolved.tier_names():
        tier = resolved.get_tier(name)
        for side in ("strong", "weak"):
            value = getattr(tier, side)
            assert not isinstance(value, Selector), f"{name}.{side} unresolved"
            assert value in endpoints | tiers, f"{name}.{side} is {value!r}"


@pytest.mark.parametrize("tier", ENTRY_TIERS)
def test_each_entry_tier_reaches_an_endpoint(resolved, tier):
    """Every tier an app may address walks down to a real endpoint."""
    assert _endpoint_for(resolved, tier) in set(resolved.names())


def test_private_never_leaves_our_own_hardware(resolved):
    """Nothing reachable from `private` is anything but our own hardware.

    Stronger than `vpn`: every reachable endpoint must be tagged
    `local` AND must not be tagged `cloud`, so no descent can reach a
    model that runs somewhere else.
    """
    reachable = _reachable_endpoints(resolved, "private")

    assert reachable, "private reaches no endpoint at all"
    for name in sorted(reachable):
        tags = resolved.get(name).tags
        assert "local" in tags, f"private reaches {name}, which is not local"
        assert "cloud" not in tags, f"private reaches {name}, which is cloud"


def test_vpn_only_reaches_the_private_network(resolved):
    """Nothing reachable from `vpn`, by any descent, lacks the tag.

    `vpn` constrains the path, not the hardware: a vendor whose public
    API is also exposed privately carries `cloud` and `vpn` both, so a
    vendor-hosted endpoint winning here is correct. What would not be
    correct is reaching an endpoint carrying no `vpn` tag at all, and
    checking only the two immediate sides would miss one that a nested
    tier or a fallback descent brings into range.
    """
    reachable = _reachable_endpoints(resolved, "vpn")

    assert reachable, "vpn reaches no endpoint at all"
    for name in sorted(reachable):
        assert "vpn" in resolved.get(name).tags, (
            f"vpn reaches {name}, which is not on the private network"
        )


# ---------------------------------------------------------------------------
# Intents
# ---------------------------------------------------------------------------


def test_every_intent_maps_to_a_configured_tier(config):
    """No intent points at a tier the example does not define."""
    registry = EndpointRegistry.from_config(config)
    intent_tiers = config["intents"]["tiers"]

    assert intent_tiers
    for intent, tier in intent_tiers.items():
        assert registry.has_tier(tier), f"intent {intent!r} -> {tier!r}"


def test_every_intent_carries_a_description(config):
    """Both detectors read `descriptions`, so each intent needs one."""
    intents = config["intents"]
    descriptions = intents.get("descriptions") or {}

    for intent in intents["tiers"]:
        assert descriptions.get(intent), f"intent {intent!r} has no description"


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------

#: The tags that used to carry capability meaning. They still work for
#: one release, with a warning, but the example must not rely on them.
DEPRECATED_CAPABILITY_TAGS = ("tools", "vision", "long_context")


def test_no_endpoint_uses_a_deprecated_capability_tag(config):
    """Capability is the typed block now; tags carry the other axes."""
    for name, endpoint in config["endpoints"].items():
        tags = endpoint.get("tags") or []
        for tag in DEPRECATED_CAPABILITY_TAGS:
            assert tag not in tags, (
                f"endpoint {name!r} still carries the deprecated "
                f"capability tag {tag!r}; write a capabilities: block"
            )


def test_every_local_endpoint_declares_its_capabilities(config):
    """models.dev knows no local runtime, so each states its own facts."""
    for name, endpoint in config["endpoints"].items():
        model = endpoint["model"]
        if not model.startswith(("ollama_chat/", "ollama/", "openai/<")):
            continue

        capabilities = endpoint.get("capabilities")
        assert capabilities, (
            f"local endpoint {name!r} declares no capabilities: block, so "
            "every capability term drops it silently"
        )
        for field in ("vision", "tools", "context"):
            assert field in capabilities, f"local endpoint {name!r} leaves {field!r} unknown"


def test_the_capability_selector_resolves_against_the_fake_catalog(resolved):
    """The `vision` tier exercises the capability grammar end to end."""
    assert resolved.has_tier("vision")

    tier = resolved.get_tier("vision")
    for side in ("strong", "weak"):
        name = getattr(tier, side)
        assert isinstance(name, str)
        assert name in resolved.names()

    # Both sides must be known to take images: an unknown capability
    # fails the term, so anything the selector kept declares vision.
    from routellm.capabilities import capabilities_for

    for side in ("strong", "weak"):
        endpoint = resolved.get(getattr(tier, side))
        record = _record_for(endpoint.model)
        assert capabilities_for(endpoint, record).vision is True


def _record_for(model):
    """Return the fake catalog record for a litellm model name, if any."""
    from routellm.pairing import catalog_provider_for

    key = catalog_provider_for(model)
    if key is None:
        return None
    for record in FAKE_CATALOG:
        if (record.provider, record.id) == key:
            return record
    return None


def test_every_area_names_existing_tiers(config):
    """The example's `areas:` block groups tiers it actually defines."""
    registry = EndpointRegistry.from_config(config)
    areas = config.get("areas") or {}

    assert areas, "the example should ship an `areas:` block"
    for area, tiers in areas.items():
        assert tiers, f"area {area!r} names no tier"
        for tier in tiers:
            assert registry.has_tier(tier), f"area {area!r} -> {tier!r}"

    # from_config is what rejects a missing tier or a tier in two
    # areas, so a load that survives it proves the block is coherent.
    assert registry.areas
    for tier, area in registry.areas.items():
        assert tier in areas[area]


# ---------------------------------------------------------------------------
# examples/router_chat.py
# ---------------------------------------------------------------------------
#
# gradio is not a dependency of this project, so the script is loaded
# against stub `gradio` and `openai` modules placed in `sys.modules`.

ROUTER_CHAT = REPO_ROOT / "examples" / "router_chat.py"


class _FakeChatInterface:
    """Records what the script hands to gradio, launches nothing."""

    instances: ClassVar[list["_FakeChatInterface"]] = []

    def __init__(self, fn, **kwargs):
        self.fn = fn
        self.kwargs = kwargs
        self.launch_kwargs = None
        _FakeChatInterface.instances.append(self)

    def queue(self):
        return self

    def launch(self, **kwargs):
        self.launch_kwargs = kwargs


class _FakeOpenAI:
    """Stands in for `openai.OpenAI`; `create` replays canned chunks."""

    chunks: ClassVar[list] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.requests: list[dict] = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return iter(type(self).chunks)


def _chunk(model, content):
    return types.SimpleNamespace(
        model=model,
        choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=content))],
    )


@pytest.fixture
def router_chat(monkeypatch):
    """Import the example with gradio and openai stubbed out."""
    gradio = types.ModuleType("gradio")
    gradio.ChatInterface = _FakeChatInterface
    gradio.Number = lambda **kwargs: ("Number", kwargs)
    gradio.Textbox = lambda **kwargs: ("Textbox", kwargs)
    gradio.Slider = lambda **kwargs: ("Slider", kwargs)
    openai = types.ModuleType("openai")
    openai.OpenAI = _FakeOpenAI

    monkeypatch.setitem(sys.modules, "gradio", gradio)
    monkeypatch.setitem(sys.modules, "openai", openai)
    # Importing must not parse the test runner's own argv or launch.
    monkeypatch.setattr(sys, "argv", ["pytest", "--not-a-router-chat-flag"])
    _FakeChatInterface.instances = []
    _FakeOpenAI.chunks = []

    spec = importlib.util.spec_from_file_location("router_chat_example", ROUTER_CHAT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert _FakeChatInterface.instances == [], "the example launches at import"
    return module


ROUTER_CHAT_ARGS = ["--router", "mf", "--threshold", "0.1"]


def _launched():
    assert len(_FakeChatInterface.instances) == 1
    return _FakeChatInterface.instances[0]


def test_router_chat_does_not_share_by_default(router_chat):
    """No public tunnel unless asked for: the router's keys sit behind it."""
    router_chat.main(ROUTER_CHAT_ARGS)

    assert _launched().launch_kwargs["share"] is False


def test_router_chat_share_flag_opts_in(router_chat):
    """`--share` is the one way to publish a gradio share link."""
    router_chat.main([*ROUTER_CHAT_ARGS, "--share"])

    assert _launched().launch_kwargs["share"] is True


def test_router_chat_keeps_host_and_port_flags(router_chat):
    """The existing bind flags still reach gradio unchanged."""
    router_chat.main([*ROUTER_CHAT_ARGS, "--host", "127.0.0.1", "--port", "9123"])

    kwargs = _launched().launch_kwargs
    assert kwargs["server_name"] == "127.0.0.1"
    assert kwargs["server_port"] == 9123


def test_router_chat_share_help_warns_it_is_public(router_chat):
    """The flag's help line says plainly what it exposes."""
    help_text = router_chat.build_parser().format_help()

    assert "--share" in help_text
    assert "public" in help_text.lower()


def test_router_chat_handler_yields_text_not_chunks(router_chat, capsys):
    """The handler streams strings, and dumps no raw chunk objects."""
    _FakeOpenAI.chunks = [
        _chunk("gpt-x", "Hello"),
        _chunk("gpt-x", None),
        _chunk("gpt-x", " world"),
    ]
    router_chat.main(ROUTER_CHAT_ARGS)
    predict = _launched().fn

    out = list(predict("hi", [], 0.1, "mf", 0.5))

    assert out, "the handler yielded nothing"
    assert all(isinstance(item, str) for item in out)
    assert out[-1] == "[gpt-x]\nHello world"
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# Documented samples: README Quickstart, Python SDK pages
# ---------------------------------------------------------------------------
#
# The samples are read out of the Markdown itself, so a doc edit that
# breaks one fails here. Nothing is copied into the tests.

README = REPO_ROOT / "README.md"
PYTHON_SDK = REPO_ROOT / "examples" / "python_sdk.md"
LOCAL_MODELS = REPO_ROOT / "examples" / "routing_to_local_models.md"
INTENT_SCRIPT = REPO_ROOT / "routellm" / "examples" / "intent_based_routing.py"

SERVER_MODULE = "routellm.openai_server"


def _section(path, heading):
    """Return the body under `heading`, up to the next heading of its level or above.

    Fence-aware: a `#` line inside a code block is not a heading.
    """
    level = len(heading.split(" ", 1)[0])
    lines = path.read_text().splitlines()
    start = lines.index(heading) + 1
    body, fenced = [], False
    for line in lines[start:]:
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and re.match(rf"#{{1,{level}}} ", line):
            break
        body.append(line)
    return "\n".join(body)


def _blocks(text, lang):
    """Return every fenced block of `lang` in `text`, in order."""
    return re.findall(rf"^```{lang}\n(.*?)^```", text, re.S | re.M)


def _quickstart():
    return _section(README, "## Quickstart")


def _quickstart_config():
    (config,) = _blocks(_quickstart(), "yaml")
    return yaml.safe_load(config)


def _shell_lines(text):
    """Every command in the `bash` blocks, continuation lines joined."""
    lines = []
    for block in _blocks(text, "bash"):
        lines.extend(block.replace("\\\n", " ").splitlines())
    return [line.strip() for line in lines if line.strip()]


def _server_commands():
    """The documented server commands, as argv lists after the module name."""
    prefix = ["python", "-m", SERVER_MODULE]
    return [
        argv[len(prefix) :]
        for argv in map(shlex.split, _shell_lines(_quickstart()))
        if argv[: len(prefix)] == prefix
    ]


def _curl():
    """Return the URL path and JSON body of the documented curl call."""
    (line,) = [line for line in _shell_lines(_quickstart()) if line.startswith("curl ")]
    argv = shlex.split(line)
    url = next(arg for arg in argv if arg.startswith("http"))
    return urlparse(url).path, json.loads(argv[argv.index("-d") + 1])


def test_quickstart_config_holds_what_the_mf_router_needs():
    """An `embedding` endpoint, a cloud and a local endpoint, a `default` tier."""
    config = _quickstart_config()
    registry = EndpointRegistry.from_config(config)
    registry.revalidate()

    default = registry.get_tier("default")
    assert {"cloud", "local"} == {
        tag for side in (default.strong, default.weak) for tag in registry.get(side).tags
    }

    # The check the controller runs before building `mf`.
    configure_embeddings(registry, build_embedding_endpoint(config))
    try:
        assert require_embeddings(["router 'mf'"]) == "embedding"
    finally:
        reset_embedding_client()


_PARSE_SCRIPT = """
import json, sys
sys.argv = ["{module}"]
import {module} as server
print(json.dumps([vars(server.parser.parse_args(a)) for a in json.loads(sys.stdin.read())]))
"""


def _child_env(tmp_path, **extra):
    """A minimal environment for a child interpreter: no real config, no keys."""
    return {
        "PYTHONPATH": ".",
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        **extra,
    }


@pytest.mark.slow
def test_quickstart_server_commands_parse(tmp_path):
    """Every documented server command is accepted by the server's own parser.

    Parsed in a child: the root conftest stubs the router registry, so
    in process `--routers` would accept `random` alone.
    """
    commands = _server_commands()
    result = subprocess.run(
        [sys.executable, "-c", _PARSE_SCRIPT.format(module=SERVER_MODULE)],
        input=json.dumps(commands),
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_child_env(tmp_path),
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    parsed = json.loads(result.stdout.strip().splitlines()[-1])

    assert all(args["config"] == "quickstart.yaml" for args in parsed)
    assert {"random", "mf"} == {router for args in parsed for router in args["routers"]}


_QUICKSTART_SCRIPT = """
import json, sys
from routellm.tests.fake_ollama import FakeOllama
from routellm.tests.fake_upstream import FakeUpstream

config, argv, path, body, config_path = json.loads(sys.argv[1])
fakes = {{"cloud": FakeUpstream("cloud"), "local": FakeOllama("local")}}
for name, fake in fakes.items():
    config["endpoints"][name]["api_base"] = fake.base
open(config_path, "w").write(json.dumps(config))

import {module} as server
from fastapi.testclient import TestClient

app = server.create_app(server.ServerSettings.from_args(server.parse_args(argv)))
with TestClient(app) as client:
    r = client.post(path, json=body)
chat = ("/api/chat", "/chat/completions")
hit = sorted(n for n, f in fakes.items() if any(h[0].rstrip("/").endswith(chat) for h in f.hits))
print(json.dumps({{"status": r.status_code, "body": r.json(), "hit": hit}}))
"""


@pytest.mark.slow
@pytest.mark.parametrize(("threshold", "side"), [("0", "cloud"), ("1", "local")])
def test_quickstart_reaches_a_routed_answer(tmp_path, threshold, side):
    """The no-ML command, the config and the curl, against local fakes.

    The config's endpoints are pointed at loopback fakes; the command
    and the request body are the documented ones. An added
    `--default-threshold` pins `random` to one side, so both endpoints
    are proven to answer.
    """
    config = _quickstart_config()
    (argv,) = [a for a in _server_commands() if "random" in a]
    config_path = tmp_path / "quickstart.yaml"
    argv = [str(config_path) if arg.endswith(".yaml") else arg for arg in argv]
    argv += ["--default-threshold", threshold]
    path, body = _curl()

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _QUICKSTART_SCRIPT.format(module=SERVER_MODULE),
            json.dumps([config, argv, path, body, str(config_path)]),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_child_env(tmp_path, OPENAI_API_KEY="sk-fake"),
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])

    assert out["status"] == 200, out["body"]
    (step,) = out["body"]["routellm"]["path"]
    assert step["tier"] == "default"
    assert step["router"] == "random"
    assert step["picked"] == side
    assert out["hit"] == [side]
    assert out["body"]["choices"][0]["message"]["content"] == f"hello from {side}"


class _EmbeddingRouter(Router):
    """Stands in for `mf`: needs an embedding endpoint, scores every prompt strong."""

    requires_embedding = True
    NO_PARALLEL = True

    def __init__(self, **config):
        self.config = config

    def calculate_strong_win_rate(self, prompt):
        return 0.9


def _response(content, model="m"):
    return ModelResponse(
        model=model,
        choices=[{"index": 0, "message": {"role": "assistant", "content": content}}],
    )


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    """Run documented SDK samples with no model, no network, no torch.

    `mf` is replaced by a router that still demands an embedding
    endpoint, so a sample that leaves it out fails as it would for real.
    Every litellm call is answered in process and recorded.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.setitem(routellm.controller.ROUTER_CLS, "mf", _EmbeddingRouter)
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return _response("routed", kwargs.get("model", "m"))

    async def acompletion(**kwargs):
        return completion(**kwargs)

    def classify(**kwargs):
        return _response("coding")

    monkeypatch.setattr(routellm.controller, "completion", completion)
    monkeypatch.setattr(routellm.controller, "acompletion", acompletion)
    monkeypatch.setattr(litellm, "completion", classify)
    yield calls
    reset_embedding_client()


def _run_sample(code, name):
    namespace = {"__name__": "__sample__"}
    exec(compile(code, name, "exec"), namespace)
    return namespace


def test_readme_intent_sample_runs(sdk):
    """The README's intent-based routing sample, as written."""
    (code,) = _blocks(_section(README, "### Quickstart with Intent-Based Routing"), "python")
    _run_sample(code, "README intent sample")

    assert sdk, "the sample made no completion call"


def test_python_sdk_samples_run(sdk):
    """Every block on the SDK page, in order, sharing one namespace."""
    text = PYTHON_SDK.read_text()
    namespace = {"__name__": "__sample__"}
    for i, code in enumerate(_blocks(text, "python")):
        exec(compile(code, f"python_sdk.md block {i}", "exec"), namespace)

    assert len(sdk) == 2, "expected a sync and an async completion"
    assert "drop-in" not in text, "the controller is not an OpenAI client"


def test_local_models_sdk_sample_runs(sdk):
    """Option A of the local-models guide: the SDK path."""
    code = "\n".join(_blocks(_section(LOCAL_MODELS, "## Option A: Python SDK"), "python"))
    _run_sample(code, "routing_to_local_models.md option A")

    assert len(sdk) == 1


def test_intent_script_routes_through_the_controller(sdk, monkeypatch, capsys):
    """`intent_based_routing.py --analyze` reaches `Controller.completion`."""
    monkeypatch.setattr(sys, "argv", ["intent_based_routing.py", "--analyze", "Write a sort"])
    runpy.run_path(str(INTENT_SCRIPT), run_name="__main__")

    assert sdk, capsys.readouterr().out
