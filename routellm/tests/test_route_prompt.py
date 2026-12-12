"""`Controller.route_prompt`: the public wrapper over the routing decision.

Routers are stubbed with fixed win rates and injected into the dict the
controller imports: under pytest `routellm.controller.ROUTER_CLS` and the
registry's own dict are different objects.
"""

import pytest

import routellm.controller
from routellm.caching import CacheConfig
from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.routers.base import Router

CONFIG = {
    "endpoints": {
        "cloud_strong": {"model": "gpt-4o"},
        "frontier_local": {"model": "ollama_chat/qwen3:32b"},
        "local_fast": {"model": "ollama_chat/qwen3:8b"},
    },
    "tiers": {
        "premium": {
            "router": "fixed",
            "threshold": 0.33,
            "strong": "cloud_strong",
            "weak": "frontier_local",
        },
        "default": {
            "router": "fixed",
            "threshold": 0.12,
            "strong": "premium",
            "weak": "local_fast",
        },
    },
}


class _Fixed(Router):
    win_rate = 0.2

    def calculate_strong_win_rate(self, prompt):
        return type(self).win_rate


@pytest.fixture
def controller(monkeypatch):
    monkeypatch.setitem(routellm.controller.ROUTER_CLS, "fixed", lambda **kw: _Fixed())
    return Controller(
        routers=["fixed"],
        config={},
        endpoints=EndpointRegistry.from_config(CONFIG),
        cache_config=CacheConfig(enabled=False),
        default_router="fixed",
    )


def test_route_prompt_returns_what_route_returns(controller):
    got = controller.route_prompt("hello")
    assert got == controller._route("hello", {}, "default", None, None)
    endpoint, path, pair = got
    assert endpoint == "frontier_local"
    assert [level["tier"] for level in path] == ["default", "premium"]
    assert pair is None


@pytest.mark.parametrize(
    ("given", "same_as"),
    [
        ({"tier": "premium"}, ("premium", None, None)),
        ({"threshold": 0.9}, ("default", None, 0.9)),
        ({"router": "fixed", "threshold": 0.1}, ("default", "fixed", 0.1)),
    ],
)
def test_route_prompt_forwards_its_keywords(controller, given, same_as):
    tier, router, threshold = same_as
    want = controller._route("hello", {}, tier, router, threshold)
    assert controller.route_prompt("hello", **given) == want


def test_route_prompt_forwards_kwargs_and_requirements(controller):
    kwargs = {"messages": [{"role": "user", "content": "hello"}]}
    assert controller.route_prompt("hello", kwargs=kwargs, reqs=None) == controller._route(
        "hello", kwargs, "default", None, None, None
    )


def test_everything_after_the_prompt_is_keyword_only(controller):
    with pytest.raises(TypeError):
        controller.route_prompt("hello", {})
