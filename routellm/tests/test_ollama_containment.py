"""litellm's Ollama model lookup stays off the network on every path, not only the registry's.

Complements `test_ollama_model_lookup.py`, whose sentinel and fixtures
these reuse: an endpoint sent to Ollama through `custom_llm_provider`
rather than a prefix, and litellm calls made with a model that never
went through the registry.
"""

import pytest

from routellm import ollama_models
from routellm.tests.fake_ollama import FakeOllama
from routellm.tests.test_ollama_model_lookup import (  # noqa: F401  fixtures
    MESSAGES,
    cost_map,
    sentinel,
)


def _controller(**kw):
    from routellm.caching import CacheConfig
    from routellm.controller import Controller

    return Controller(config={}, routers=["random"], cache_config=CacheConfig(enabled=False), **kw)


# ---------------------------------------------------------------------------
# A provider given with the model, not as its prefix
# ---------------------------------------------------------------------------


def test_contain_recognises_a_model_sent_to_ollama_by_custom_llm_provider(cost_map):
    added = ollama_models.contain(
        [
            ("prov-a:8b", "ollama_chat"),
            ("prov-b", "ollama"),
            ("ollama/prov-c", "openai"),
            ("prov-d", "openai"),
            ("prov-e", None),
        ]
    )

    assert added == ["ollama_chat/prov-a:8b", "ollama/prov-b"]
    assert cost_map["ollama/prov-b"]["litellm_provider"] == "ollama"
    assert "openai/prov-d" not in cost_map and "ollama/prov-c" not in cost_map


def test_the_row_for_a_provider_given_separately_is_the_one_litellm_finds(sentinel, cost_map):
    from litellm.utils import get_model_info_helper

    ollama_models.contain([("prov-f", "ollama_chat")])
    # litellm's call path asks with the bare name and the provider apart.
    info = get_model_info_helper(model="prov-f", custom_llm_provider="ollama_chat")

    assert info["mode"] == "chat"
    assert sentinel.accepted == 0, sentinel.paths


@pytest.mark.parametrize("provider", ["ollama_chat", "ollama"])
def test_an_endpoint_sent_to_ollama_by_its_extra_connects_only_to_its_base(
    sentinel, cost_map, provider
):
    from routellm.endpoints import EndpointRegistry

    fake = FakeOllama("E")
    registry = EndpointRegistry.from_config(
        {
            "endpoints": {
                "x": {
                    "model": f"extra-{provider}:8b",
                    "api_base": fake.base,
                    "extra": {"custom_llm_provider": provider},
                }
            },
            "tiers": {
                "default": {"router": "random", "threshold": 0.0, "strong": "x", "weak": "x"}
            },
        }
    )
    controller = _controller(endpoints=registry, strong_model=None, weak_model=None)

    for stream in (False, True):
        res = controller.completion(model="default", messages=MESSAGES, stream=stream)
        text = "".join(c.choices[0].delta.content or "" for c in res) if stream else None
        assert (text if stream else res.choices[0].message.content) == "hello from E"

    assert sentinel.accepted == 0, sentinel.paths
    called = "/api/chat" if provider == "ollama_chat" else "/api/generate"
    assert {p for p, _, _ in fake.hits} == {called}


# ---------------------------------------------------------------------------
# Models that never went through the registry
# ---------------------------------------------------------------------------


@pytest.fixture
def default_host(monkeypatch, cost_map):
    """An Ollama server on litellm's default base: raw library names are sent there."""
    host = FakeOllama("D")
    monkeypatch.setenv("OLLAMA_API_BASE", host.base)
    return host


def _lookups(host):
    return [p for p, _, _ in host.hits if p == "/api/show"]


def test_the_domain_intent_detectors_own_embedding_model_is_not_looked_up(default_host, tmp_path):
    from routellm.middleware.domain_intent_detector import DomainIntentDetector
    from routellm.middleware.intent_model_selector import IntentModelMapping

    detector = DomainIntentDetector(
        [IntentModelMapping(intent="math")],
        embedding_model="ollama/raw-embed",
        cache_path=str(tmp_path / "cache.json"),
    )

    assert detector._get_embedding("hi").tolist() == [0.0, 1.0, 0.5]
    assert _lookups(default_host) == []
    assert {p for p, _, _ in default_host.hits} == {"/api/embed"}


def test_the_intent_selectors_raw_detection_model_is_not_looked_up(default_host):
    from routellm.middleware.intent_model_selector import IntentModelMapping, IntentModelSelector

    selector = IntentModelSelector(
        [IntentModelMapping(intent="math")], intent_detection_model="ollama_chat/raw-intent"
    )

    assert selector.detect_intent("hi") == "general"
    assert _lookups(default_host) == []


def test_a_load_balancers_raw_target_connects_only_to_its_base(sentinel, cost_map):
    from routellm.traffic import LoadBalancer, LoadBalancerConfig, TrafficManager

    fake = FakeOllama("E")
    balancer = LoadBalancer(
        LoadBalancerConfig(endpoints=[{"model": "ollama_chat/raw-lb", "api_base": fake.base}])
    )
    controller = _controller(
        strong_model="lb",
        weak_model="lb",
        traffic_manager=TrafficManager(load_balancers={"lb": balancer}),
    )

    res = controller.completion(model="router-random-0.0", messages=MESSAGES)

    assert res.choices[0].message.content == "hello from E"
    assert sentinel.accepted == 0, sentinel.paths
    assert {p for p, _, _ in fake.hits} == {"/api/chat"}


def test_a_contained_model_costs_a_call_no_write(cost_map, monkeypatch):
    call = {"model": "x-seam", "custom_llm_provider": "ollama_chat", "messages": []}
    ollama_models.contain_call(call)
    assert "ollama_chat/x-seam" in cost_map

    def refuse(models):
        raise AssertionError("contain was called again for a contained model")

    monkeypatch.setattr(ollama_models, "contain", refuse)
    for _ in range(3):
        ollama_models.contain_call(call)
    ollama_models.contain_call({"model": "openai/gpt-x"})


# ---------------------------------------------------------------------------
# litellm replacing its cost map after the registry was built
# ---------------------------------------------------------------------------


def test_a_call_after_litellm_adopts_a_new_map_is_still_not_looked_up(sentinel, cost_map):
    import litellm
    from litellm.litellm_core_utils.get_model_cost_map import adopt_model_cost_map

    from routellm.endpoints import EndpointRegistry

    fake = FakeOllama("E")
    registry = EndpointRegistry.from_config(
        {
            "endpoints": {"o": {"model": "ollama_chat/swap-o:8b", "api_base": fake.base}},
            "tiers": {
                "default": {"router": "random", "threshold": 0.0, "strong": "o", "weak": "o"}
            },
        }
    )
    controller = _controller(endpoints=registry, strong_model=None, weak_model=None)
    # What litellm's background fetch does with the map it fetched.
    fresh = {k: v for k, v in cost_map.items() if k != "ollama_chat/swap-o:8b"}
    adopt_model_cost_map(fresh)
    assert litellm.model_cost is fresh

    res = controller.completion(model="default", messages=MESSAGES)

    assert res.choices[0].message.content == "hello from E"
    assert sentinel.accepted == 0, sentinel.paths
    assert "ollama_chat/swap-o:8b" in fresh


def test_routellm_keeps_litellm_from_fetching_a_map_to_swap_in(tmp_path):
    """Importing routellm first forces litellm's local map: no background fetch can replace it."""
    import subprocess
    import sys

    from routellm.tests.test_ollama_model_lookup import REPO_ROOT, _env

    env = _env(tmp_path)
    env.pop("LITELLM_LOCAL_MODEL_COST_MAP")
    env["LITELLM_MODEL_COST_MAP_URL"] = "http://127.0.0.1:9/unreachable.json"
    probe = (
        "import routellm, litellm, threading\n"
        "from litellm.litellm_core_utils.get_model_cost_map import"
        " get_model_cost_map_source_info as info\n"
        "i = info()\n"
        "print(i['source'], i['is_env_forced'],"
        " any(t.name == 'litellm-model-cost-map-retry' for t in threading.enumerate()))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], cwd=REPO_ROOT, env=env, capture_output=True, text=True
    )

    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["local", "True", "False"]
