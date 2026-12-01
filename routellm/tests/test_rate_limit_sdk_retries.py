"""The provider SDK never retries a call under the resilience layer.

An upstream that answers 429 with a short `Retry-After` is called once
per resilience attempt, whatever the endpoint's `extra` says about
retries and whether rate-limit cooldown is on: litellm and the SDK
under it would otherwise call it again in place, sleeping for the wait,
behind the cooldown, the key rotation and `resilience.max_retries`.
Every upstream is a `FakeUpstream` on 127.0.0.1.
"""

import asyncio

import pytest

from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.resilience import ResilienceConfig
from routellm.tests.fake_upstream import FakeUpstream

MESSAGES = [{"role": "user", "content": "hi"}]

# An endpoint's own retry settings, none of which may reach the SDK.
EXTRAS = {
    "unset": {},
    "max_retries_0": {"max_retries": 0},
    "max_retries_2": {"max_retries": 2},
    "num_retries_2": {"num_retries": 2},
}


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "sk-fake")


def _controller(extra, cooldown, retries=0):
    fake = FakeUpstream("U", mode="429")
    fake.retry_after = "0.05"  # an SDK retry would wait this long, then call again
    endpoints = {"ep": {"model": "openai/m", "api_base": fake.base, "api_key_env": "FAKE_KEY"}}
    if extra:
        endpoints["ep"]["extra"] = dict(extra)
    config = {
        "endpoints": endpoints,
        "tiers": {"default": {"router": "random", "threshold": 0.0, "strong": "ep", "weak": "ep"}},
    }
    controller = Controller(
        routers=["random"],
        endpoints=EndpointRegistry.from_config(config),
        default_router="random",
        default_threshold=0.0,
        resilience_config=ResilienceConfig(
            rate_limit_cooldown=cooldown,
            max_retries=retries,
            initial_backoff_ms=1,
            retry_jitter=0.0,
        ),
        progress_bar=False,
    )
    controller.cache.config.enabled = False
    return controller, fake


def _calls(fake):
    return len([p for p, _, _ in fake.hits if p.endswith("/chat/completions")])


@pytest.mark.parametrize("cooldown", [True, False], ids=["cooldown", "no_cooldown"])
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("extra", list(EXTRAS.values()), ids=list(EXTRAS))
def test_a_rate_limited_call_reaches_the_upstream_once(extra, stream, cooldown):
    controller, fake = _controller(extra, cooldown)
    with pytest.raises(Exception):  # noqa: B017 - cooling or rate-limited, either way refused
        asyncio.run(controller.acompletion(model="default", messages=MESSAGES, stream=stream))
    assert _calls(fake) == 1


@pytest.mark.parametrize("extra", list(EXTRAS.values()), ids=list(EXTRAS))
def test_the_synchronous_path_reaches_the_upstream_once(extra):
    controller, fake = _controller(extra, cooldown=False)
    with pytest.raises(Exception):  # noqa: B017
        controller.completion(model="default", messages=MESSAGES)
    assert _calls(fake) == 1


def test_resilience_retries_are_the_only_retries():
    # Without cooldown a 429 is retried in place by the resilience layer:
    # one call per attempt, never more.
    controller, fake = _controller({"max_retries": 2}, cooldown=False, retries=2)
    with pytest.raises(Exception):  # noqa: B017
        asyncio.run(controller.acompletion(model="default", messages=MESSAGES))
    assert _calls(fake) == 3
