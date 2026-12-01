"""An embedding endpoint on litellm's `ollama_chat` provider, which has no embeddings.

litellm answers every such call with `LiteLLMUnknownProvider`. Where
the config says an endpoint embeds, the load refuses it, naming the
endpoint and the `ollama/` prefix to use; where only the call can tell
(a library load balancer's raw target), the call is a 400-class
`RoutingError` with the same advice, made before anything is sent and
never counted against the endpoint.
"""

import asyncio

import pytest

from routellm.tests.fake_ollama import FakeOllama
from routellm.tests.test_ollama_model_lookup import cost_map  # noqa: F401  fixture


def _registry(endpoints, **extra):
    from routellm.endpoints import EndpointRegistry

    return EndpointRegistry.from_config({"endpoints": endpoints, **extra})


EMBEDS = {"embeddings": True}


@pytest.mark.parametrize(
    "endpoint, fix",
    [
        ({"model": "ollama_chat/nomic-embed-text"}, "ollama/nomic-embed-text"),
        (
            {"model": "nomic-embed-text", "extra": {"custom_llm_provider": "ollama_chat"}},
            "custom_llm_provider: ollama",
        ),
    ],
)
def test_the_load_refuses_an_ollama_chat_embedding_endpoint(endpoint, fix):
    with pytest.raises(ValueError) as e:
        _registry({"emb": {**endpoint, "api_base": "http://h:1", "capabilities": EMBEDS}})

    assert "'emb'" in str(e.value) and fix in str(e.value)
    assert "ollama_chat" in str(e.value)


def test_the_load_accepts_ollama_chat_for_chat_and_ollama_for_embeddings():
    registry = _registry(
        {
            "chat": {"model": "ollama_chat/qwen3:8b", "api_base": "http://h:1"},
            "emb": {
                "model": "ollama/nomic-embed-text",
                "api_base": "http://h:1",
                "capabilities": EMBEDS,
            },
            "emb2": {
                "model": "nomic-embed-text",
                "api_base": "http://h:1",
                "extra": {"custom_llm_provider": "ollama"},
                "capabilities": EMBEDS,
            },
        }
    )

    assert set(registry.names()) == {"chat", "emb", "emb2"}


def test_startup_refuses_an_ollama_chat_router_embedding_endpoint():
    from routellm.routers import embeddings

    registry = _registry(
        {"embedding": {"model": "ollama_chat/nomic-embed-text", "api_base": "http://h:1"}}
    )
    embeddings.configure_embeddings(registry)
    try:
        with pytest.raises(ValueError) as e:
            embeddings.require_embeddings(["router 'mf'"])
    finally:
        embeddings.reset_embedding_client()

    assert "'embedding'" in str(e.value) and "ollama/nomic-embed-text" in str(e.value)


def test_a_call_only_the_request_can_tell_is_refused_before_it_is_sent(cost_map):
    from routellm.caching import CacheConfig
    from routellm.controller import Controller, RoutingError
    from routellm.embedding_call import EmbeddingRequest, embed
    from routellm.traffic import LoadBalancer, LoadBalancerConfig, TrafficManager

    fake = FakeOllama("E")
    registry = _registry(
        {"oe": {"model": "openai/placeholder", "api_base": fake.base, "capabilities": EMBEDS}}
    )
    balancer = LoadBalancer(
        LoadBalancerConfig(endpoints=[{"model": "ollama_chat/emb-lb", "api_base": fake.base}])
    )
    controller = Controller(
        config={},
        endpoints=registry,
        routers=["random"],
        strong_model="oe",
        weak_model="oe",
        cache_config=CacheConfig(enabled=False),
        traffic_manager=TrafficManager(load_balancers={"oe": balancer}),
    )

    with pytest.raises(RoutingError) as e:
        asyncio.run(embed(controller, EmbeddingRequest(model="oe", input=["a"])))

    assert "'oe'" in str(e.value) and "ollama/emb-lb" in str(e.value)
    assert "Nothing was sent upstream" in str(e.value)
    assert fake.hits == []
    breaker = controller.resilience.cb_map.get("oe")
    assert breaker is None or breaker.failures == 0
