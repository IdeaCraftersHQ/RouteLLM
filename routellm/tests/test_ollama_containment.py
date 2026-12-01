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
