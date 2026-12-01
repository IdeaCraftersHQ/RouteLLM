"""The context a request needs counts its output cap under either name.

`max_completion_tokens` is OpenAI's newer name for `max_tokens`; when a
request sets both, the newer one is what upstreams read. The context
check reads the cap the way traffic rules do (`traffic.output_cap`),
so a client using the newer name is not under-counted and routed to a
leaf whose window is too small. No network is touched.
"""

import pytest

import routellm.controller
from routellm.caching import CacheConfig
from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.requirements import derive
from routellm.tests.test_capability_routing import _make_router, _route, _text

PROMPT = _text("a somewhat longer prompt than a single word")


@pytest.mark.parametrize(
    ("params", "reserved"),
    [
        ({"max_completion_tokens": 512}, 512),
        ({"max_tokens": 512}, 512),
        ({"max_completion_tokens": 512, "max_tokens": 64}, 512),
        ({"max_completion_tokens": 64, "max_tokens": 512}, 64),
        ({}, 0),
    ],
    ids=["newer_only", "older_only", "both_newer_larger", "both_newer_smaller", "neither"],
)
def test_context_needed_adds_the_output_cap(params, reserved):
    prompt_only = derive(PROMPT, {}, "default").context_needed

    assert derive(PROMPT, params, "default").context_needed == prompt_only + reserved


@pytest.fixture
def hi_router(monkeypatch):
    """A router that always picks the strong side."""
    cls = _make_router(0.9)
    monkeypatch.setitem(routellm.controller.ROUTER_CLS, "hi", lambda **kw: cls())
    return cls


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch, tmp_path):
    from routellm import pairing

    monkeypatch.setenv(pairing.CATALOG_CACHE_ENV, str(tmp_path / "catalog.json"))
    monkeypatch.setattr(pairing, "_fetch_catalog", lambda: [])


def _controller():
    # The router picks `narrow`; only a request that fits its window may go there.
    config = {
        "endpoints": {
            "narrow": {"model": "ollama_chat/small", "capabilities": {"context": 2000}},
            "wide": {"model": "ollama_chat/big", "capabilities": {"context": 200000}},
        },
        "tiers": {
            "default": {"router": "hi", "threshold": 0.12, "strong": "narrow", "weak": "wide"}
        },
    }
    return Controller(
        routers=["hi"],
        strong_model=None,
        weak_model=None,
        endpoints=EndpointRegistry.from_config(config),
        cache_config=CacheConfig(enabled=False),
    )


@pytest.mark.parametrize(
    ("params", "picked"),
    [
        ({"max_completion_tokens": 5000}, "wide"),
        ({"max_tokens": 5000}, "wide"),
        ({"max_completion_tokens": 5000, "max_tokens": 100}, "wide"),
        ({"max_completion_tokens": 100, "max_tokens": 5000}, "narrow"),
        ({}, "narrow"),
    ],
    ids=["newer_only", "older_only", "both_newer_wins", "both_newer_fits", "neither"],
)
def test_a_cap_too_large_for_the_window_routes_past_it(hi_router, params, picked):
    got, _, _ = _route(_controller(), PROMPT, **params)

    assert got == picked
