"""Failure classes and retry jitter, against local fakes.

Every upstream is a thread on 127.0.0.1 answering a fixed status, so
the exceptions classified are the ones litellm really raises for them.
Nothing leaves the loopback interface.
"""

import asyncio
import logging

import httpx
import litellm
import pytest

from routellm.audit import Auditor, AuditRecord, current_audit
from routellm.config import ConfigError
from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.failures import FailureClass, attempt_deadline, classify
from routellm.payment.limits import PaymentBudget, PaymentLimits
from routellm.payment.types import PaymentReceipt, PaymentRefused
from routellm.resilience import Resilience, ResilienceConfig
from routellm.server_config import build_resilience_config
from routellm.tests.fake_upstream import FakeUpstream

MESSAGES = [{"role": "user", "content": "hi"}]
QUOTA_BODY = {
    "error": {
        "message": "You exceeded your current quota",
        "type": "insufficient_quota",
        "code": "insufficient_quota",
    }
}
CONTEXT_BODY = {
    "error": {
        "message": "This model's maximum context length is 8192 tokens",
        "code": "context_length_exceeded",
    }
}


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "sk-fake")


@pytest.fixture(autouse=True)
def _session():
    previous = litellm.aclient_session
    yield
    litellm.aclient_session = previous


def _raised(mode, error_body=None, api_base=None):
    """What litellm raises for an upstream answering `mode`."""
    if api_base is None:
        fake = FakeUpstream("X", mode)
        fake.error_body = error_body
        api_base = fake.base

    async def call():
        await litellm.acompletion(
            model="openai/m",
            api_base=api_base,
            api_key="sk-fake",
            messages=MESSAGES,
            num_retries=0,
        )

    with pytest.raises(Exception) as caught:
        asyncio.run(call())
    return caught.value


# ------------------------------------------------------------ classification


@pytest.mark.parametrize(
    ("mode", "body", "expected"),
    [
        ("http_401", None, FailureClass.CREDENTIAL),
        ("http_403", None, FailureClass.CREDENTIAL),
        ("http_402", None, FailureClass.QUOTA),
        ("http_429", QUOTA_BODY, FailureClass.QUOTA),
        ("http_404", None, FailureClass.MODEL_ACCESS),
        ("429", None, FailureClass.RATE_LIMIT),
        ("500", None, FailureClass.TRANSIENT),
        ("http_502", None, FailureClass.TRANSIENT),
        ("http_503", None, FailureClass.TRANSIENT),
        ("http_400", None, FailureClass.CALLER_FAULT),
        ("http_400", CONTEXT_BODY, FailureClass.CALLER_FAULT),
        ("http_409", None, FailureClass.CALLER_FAULT),
        ("http_413", None, FailureClass.CALLER_FAULT),
        ("http_415", None, FailureClass.CALLER_FAULT),
        ("http_422", None, FailureClass.CALLER_FAULT),
        ("http_408", None, FailureClass.TIMEOUT),
        ("http_504", None, FailureClass.TIMEOUT),
    ],
)
def test_an_upstream_status_is_classified_from_the_litellm_exception(mode, body, expected):
    assert classify(_raised(mode, body)) is expected


def test_a_refused_connection_is_transient():
    assert classify(_raised("ok", api_base="http://127.0.0.1:1/v1")) is FailureClass.TRANSIENT
    assert classify(ConnectionResetError()) is FailureClass.TRANSIENT


def test_an_unknown_error_without_a_status_is_transient():
    assert classify(Exception("anything")) is FailureClass.TRANSIENT


def test_a_wrapped_status_is_read_through_the_wrapper():
    inner = Exception("inner")
    inner.status_code = 401
    outer = Exception("outer")
    outer.original_exception = inner
    assert classify(outer) is FailureClass.CREDENTIAL


def test_a_per_attempt_timeout_is_a_timeout():
    assert classify(TimeoutError()) is FailureClass.TIMEOUT


def test_a_cancellation_is_cancelled_unless_the_attempt_deadline_caused_it():
    seen = []

    async def go():
        try:
            await asyncio.sleep(1)
        except asyncio.CancelledError as exc:
            seen.append(classify(exc))
            raise

    async def cancelled():
        task = asyncio.ensure_future(go())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def timed_out():
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01) as deadline:
                token = attempt_deadline.set(deadline)
                try:
                    await go()
                finally:
                    attempt_deadline.reset(token)

    asyncio.run(cancelled())
    asyncio.run(timed_out())
    assert seen == [FailureClass.CANCELLED, FailureClass.TIMEOUT]


def test_a_payment_refusal_is_found_under_the_connection_error_litellm_raises():
    class Refusing(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            raise PaymentRefused("payment refused: budget spent", reason="budget")

    litellm.aclient_session = httpx.AsyncClient(transport=Refusing())
    error = _raised("ok", api_base="http://127.0.0.1:9/v1")
    assert classify(error) is FailureClass.PAYMENT_REFUSED
    assert classify(PaymentRefused("no", reason="cap")) is FailureClass.PAYMENT_REFUSED


# ------------------------------------------------------- payment refusals


def _paying_session(**kwargs):
    from routellm.payment.transport import install_payment_session
    from routellm.payment.x402 import X402Adapter
    from routellm.tests.payment.test_spend_budget import (
        AUTHORISED,
        TEST_KEY,
        ChargingProvider,
    )

    provider = ChargingProvider(amount=kwargs.pop("amount"))
    adapter = X402Adapter(private_key=TEST_KEY, networks=["base-sepolia"])
    session = install_payment_session(
        adapter, transport=provider, payable_bases=[AUTHORISED], **kwargs
    )
    return session, f"{AUTHORISED}/chat/completions"


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"amount": "1000", "budget": PaymentBudget("$0")}, "budget"),
        ({"amount": "10000", "limits": PaymentLimits(global_cap="$0.005")}, "cap"),
    ],
)
def test_the_payment_transport_refuses_with_a_reason(kwargs, reason):
    from x402.http.clients.httpx import PaymentError

    session, url = _paying_session(**kwargs)

    async def post():
        async with session:
            await session.post(url, json={"messages": []})

    with pytest.raises(PaymentRefused) as caught:
        asyncio.run(post())
    assert isinstance(caught.value, PaymentError)
    assert caught.value.reason == reason


class _Gateway:
    """Pays nothing: every refusal under test comes before it is asked."""

    name = "mock"
    networks = ("base",)

    async def pay(self, challenge):
        return PaymentReceipt(tx_hash="0x", network="base", amount="1", currency="USDC", paid_at=1)


def _controller(fakes, *, budget=None, pay=True, **resilience):
    resilience.setdefault("max_retries", 2)
    resilience.setdefault("initial_backoff_ms", 1)
    resilience.setdefault("retry_jitter", 0)
    # The provider SDK's own retries are off, so a hit is one attempt.
    endpoints = {
        name: {
            "model": "openai/m",
            "api_base": fake.base,
            "api_key_env": "FAKE_KEY",
            "extra": {"max_retries": 0},
        }
        for name, fake in fakes.items()
    }
    if budget is not None and pay:
        for entry in endpoints.values():
            entry["pay"] = True
    config = {
        "endpoints": endpoints,
        "tiers": {"default": {"router": "random", "threshold": 0.0, "strong": "b", "weak": "a"}},
    }
    controller = Controller(
        routers=["random"],
        endpoints=EndpointRegistry.from_config(config),
        default_router="random",
        default_threshold=0.0,
        resilience_config=ResilienceConfig(**resilience),
        payment_gateway=_Gateway() if budget is not None else None,
        payment_limits=PaymentLimits(global_cap="$0.01") if budget is not None else None,
        payment_budget=budget,
        progress_bar=False,
    )
    controller.cache.config.enabled = False
    return controller


def _ask(controller):
    return asyncio.run(controller.acompletion(model="default", messages=MESSAGES))


def _walk(res):
    return res._hidden_params["routellm_path"][-1].get("walk", [])


def _pair(mode, body=None):
    a, b = FakeUpstream("A", mode), FakeUpstream("B")
    a.error_body = body
    return a, b


# ---------------------------------------------------------------- behaviour


@pytest.mark.parametrize("code", [400, 409, 413, 415, 422])
def test_a_caller_fault_is_not_retried_nor_a_breaker_failure_and_the_walk_moves_on(code):
    a, b = _pair(f"http_{code}")
    controller = _controller({"a": a, "b": b})
    res = _ask(controller)
    assert res.choices[0].message.content == "hello from B"
    assert len(a.hits) == 1
    assert controller.resilience.get_cb("a").failures == 0
    assert _walk(res)[0]["failure_class"] == "caller_fault"


NOT_RETRIED = [
    ("http_401", None, "credential"),
    ("http_403", None, "credential"),
    ("http_402", None, "quota"),
    ("http_429", QUOTA_BODY, "quota"),
    ("http_404", None, "model_access"),
]


@pytest.mark.parametrize(("mode", "body", "cls"), NOT_RETRIED)
def test_credential_quota_and_model_access_go_straight_to_the_next_candidate(mode, body, cls):
    a, b = _pair(mode, body)
    controller = _controller({"a": a, "b": b})
    res = _ask(controller)
    assert res.choices[0].message.content == "hello from B"
    assert len(a.hits) == 1
    assert controller.resilience.get_cb("a").failures == 0
    assert _walk(res)[0]["failure_class"] == cls


@pytest.mark.parametrize(("mode", "body", "cls"), NOT_RETRIED)
def test_listing_their_status_in_retry_on_codes_does_not_retry_them(mode, body, cls):
    a, b = _pair(mode, body)
    codes = [401, 402, 403, 404, 429, 500, 502, 503, 504]
    controller = _controller({"a": a, "b": b}, retry_on_codes=codes)
    res = _ask(controller)
    assert res.choices[0].message.content == "hello from B"
    assert len(a.hits) == 1
    assert controller.resilience.get_cb("a").failures == 0


def test_a_payment_refusal_is_not_retried_nor_a_breaker_failure_and_names_its_reason(caplog):
    a, b = _pair("http_402")
    controller = _controller({"a": a, "b": b}, budget=PaymentBudget("$0"))
    b.mode = "ok"
    caplog.set_level(logging.WARNING)
    res = _ask(controller)
    assert res.choices[0].message.content == "hello from B"
    assert len(a.hits) == 1
    assert controller.resilience.get_cb("a").failures == 0
    step = _walk(res)[0]
    assert step["error"] == "PaymentRefused"
    assert (step["failure_class"], step["refusal"]) == ("payment_refused", "budget")
    assert "--payment-budget" in caplog.text


def test_a_refusal_under_the_transport_surfaces_as_the_refusal_not_a_connection_error(caplog):
    attempts = []

    class Refusing(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            attempts.append(str(request.url))
            raise PaymentRefused("payment refused: budget spent", reason="budget")

    litellm.aclient_session = httpx.AsyncClient(transport=Refusing())
    a, b = _pair("ok")
    controller = _controller({"a": a, "b": b})
    caplog.set_level(logging.WARNING)
    with pytest.raises(PaymentRefused, match="budget spent"):
        _ask(controller)
    assert len(attempts) == 2  # one per endpoint, none in place
    assert controller.resilience.get_cb("a").failures == 0
    assert controller.resilience.get_cb("b").failures == 0
    assert "payment refused: budget spent" in caplog.text


def test_an_exhausted_walk_raises_the_refusal_and_audits_its_class():
    a, b = _pair("http_402")
    b.mode = "http_402"
    controller = _controller({"a": a, "b": b}, budget=PaymentBudget("$0"))
    record = AuditRecord(request_id="r1")

    async def go():
        current_audit.set(record)
        await controller.acompletion(model="default", messages=MESSAGES)

    with pytest.raises(PaymentRefused, match="budget"):
        asyncio.run(go())
    assert [(s["failure_class"], s["refusal"]) for s in record.walk] == [
        ("payment_refused", "budget"),
        ("payment_refused", "budget"),
    ]


def test_an_endpoint_not_authorised_to_pay_is_a_scope_refusal():
    a, b = _pair("http_402")
    controller = _controller({"a": a, "b": b}, budget=PaymentBudget("$1"), pay=False)
    res = _ask(controller)
    assert len(a.hits) == 1
    step = _walk(res)[0]
    assert (step["failure_class"], step["refusal"]) == ("payment_refused", "scope")


def test_a_transient_failure_is_still_retried_and_counted():
    a, b = _pair("500")
    controller = _controller({"a": a, "b": b})
    res = _ask(controller)
    assert res.choices[0].message.content == "hello from B"
    assert len(a.hits) == 3
    assert controller.resilience.get_cb("a").failures == 3
    assert _walk(res)[0]["failure_class"] == "transient"


def test_the_audit_walk_keeps_the_class_and_the_refusal_reason():
    class Mem:
        def __init__(self):
            self.events = []

        def emit(self, event):
            self.events.append(dict(event))

        def close(self):
            pass

    sink = Mem()
    record = AuditRecord(
        request_id="r1",
        walk=[
            {
                "endpoint": "a",
                "outcome": "failed",
                "error": "PaymentRefused",
                "failure_class": "payment_refused",
                "refusal": "budget",
            }
        ],
    )
    Auditor(sink, b"k" * 32, enforce=True).emit(record, "failed", status=502)
    (step,) = sink.events[0]["routing"]["walk"]
    assert step["failure_class"] == "payment_refused" and step["refusal"] == "budget"


# ------------------------------------------------------------------- jitter


class _Status(Exception):
    def __init__(self, status_code):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


def _always_503():
    raise _Status(503)


async def _always_503_async():
    raise _Status(503)


def _waits(monkeypatch, config, uniform=None, sync=False):
    slept, asked = [], []
    resilience = Resilience(config)
    if uniform is not None:

        def pick(low, high):
            asked.append((low, high))
            return uniform(low, high)

        resilience.uniform = pick
    if sync:
        monkeypatch.setattr("routellm.resilience.time.sleep", slept.append)
        with pytest.raises(_Status):
            resilience.wrap_completion("e", _always_503)
    else:

        async def sleep(seconds):
            slept.append(seconds)

        monkeypatch.setattr("routellm.resilience.asyncio.sleep", sleep)
        with pytest.raises(_Status):
            asyncio.run(resilience.wrap_acompletion("e", _always_503_async))
    return slept, asked


BACKOFF = {"max_retries": 3, "initial_backoff_ms": 100, "backoff_factor": 2.0, "cb_enabled": False}


def test_jitter_defaults_to_a_fifth():
    assert ResilienceConfig().retry_jitter == 0.2


@pytest.mark.parametrize("sync", [False, True])
def test_backoff_is_scaled_by_a_uniform_factor_within_the_jitter(monkeypatch, sync):
    config = ResilienceConfig(**BACKOFF)
    slept, asked = _waits(monkeypatch, config, uniform=lambda low, high: high, sync=sync)
    assert slept == pytest.approx([0.12, 0.24, 0.48])
    assert asked == [pytest.approx((0.8, 1.2))] * 3

    slept, _ = _waits(monkeypatch, config, uniform=lambda low, high: low, sync=sync)
    assert slept == pytest.approx([0.08, 0.16, 0.32])


def test_zero_jitter_keeps_the_exact_backoff(monkeypatch):
    config = ResilienceConfig(**BACKOFF, retry_jitter=0)
    slept, asked = _waits(monkeypatch, config, uniform=lambda low, high: high)
    assert slept == pytest.approx([0.1, 0.2, 0.4])
    assert asked == []


def test_jitter_is_read_from_the_config_and_bounded():
    assert build_resilience_config({"resilience": {"retry_jitter": 0.5}}).retry_jitter == 0.5
    for bad in (-0.1, 1.5):
        with pytest.raises(ConfigError, match="retry_jitter"):
            build_resilience_config({"resilience": {"retry_jitter": bad}})
