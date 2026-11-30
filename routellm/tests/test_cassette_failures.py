"""Failure classes on a real error body, in process.

test_failure_classes.py classifies statuses a loopback fake answers with
a body written by hand. Here the 404 and its body are the ones a real
model server sends for a model it does not have, replayed by xrr (see
xrr_upstream.py). The controller runs in this process; its endpoints
point at the proxy.
"""

import asyncio

import litellm
import pytest

from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.failures import FailureClass, classify
from routellm.resilience import ResilienceConfig
from routellm.tests.cassette_world import MODEL, SAMPLING

UNKNOWN = "no-such-model"
MESSAGES = [{"role": "user", "content": "Reply with the single word: ready."}]


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "sk-fake")


@pytest.fixture(autouse=True)
def _session():
    previous = litellm.aclient_session
    yield
    litellm.aclient_session = previous


def test_the_real_unknown_model_error_is_model_access(xrr_upstream):
    async def call():
        await litellm.acompletion(
            model=f"openai/{UNKNOWN}",
            api_base=xrr_upstream.url + "/v1",
            api_key="sk-fake",
            messages=MESSAGES,
            max_tokens=8,
            num_retries=0,
            **SAMPLING,
        )

    with pytest.raises(Exception) as caught:
        asyncio.run(call())
    xrr_upstream.check()
    (answer,) = xrr_upstream.served()
    assert answer.status == 404 and answer.json()["error"]["message"]
    assert classify(caught.value) == FailureClass.MODEL_ACCESS


def test_an_unknown_model_goes_straight_to_the_next_candidate(xrr_upstream):
    def ep(model):
        return {
            "model": f"openai/{model}",
            "api_base": xrr_upstream.url + "/v1",
            "api_key_env": "FAKE_KEY",
            "extra": {"max_retries": 0},
        }

    # The suite's stub "random" router picks the weak side first: `a`.
    config = {
        "endpoints": {"a": ep(UNKNOWN), "b": ep(MODEL)},
        "tiers": {"default": {"router": "random", "threshold": 0.0, "strong": "b", "weak": "a"}},
    }
    controller = Controller(
        routers=["random"],
        endpoints=EndpointRegistry.from_config(config),
        default_router="random",
        default_threshold=0.0,
        resilience_config=ResilienceConfig(max_retries=0),
        progress_bar=False,
    )
    controller.cache.config.enabled = False
    res = asyncio.run(
        controller.acompletion(model="default", messages=MESSAGES, max_tokens=8, **SAMPLING)
    )
    xrr_upstream.check()

    missing, served = xrr_upstream.served()
    assert missing.status == 404 and served.status == 200
    assert res.choices[0].message.content == served.json()["choices"][0]["message"]["content"]
    (step, *_) = res._hidden_params["routellm_path"][-1]["walk"]
    assert step["endpoint"] == "a" and step["failure_class"] == "model_access"
    # Not a fault of the endpoint: no retry, no breaker failure.
    assert controller.resilience.get_cb("a").failures == 0
