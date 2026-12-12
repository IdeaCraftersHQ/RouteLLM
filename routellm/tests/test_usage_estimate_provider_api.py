"""`provider_api`: the count runs off the request path.

A stub injects what a recording cannot (a slow answer, a 5xx, a full
queue, the request's headers). The exact count and the request's
structure are in test_usage_estimate_cassette.py.
"""

import logging
import time

import pytest

from routellm import usage_estimate
from routellm.tests.provider_api_world import SlowAnthropic, World, anthropic_host, usd


@pytest.fixture
def stub(monkeypatch):
    monkeypatch.setenv("FAKE_ANTHROPIC_KEY", "sk-ant-fake")
    fake = SlowAnthropic()
    yield fake
    fake.close()


def _world(stub, tmp_path, **spec):
    return World(anthropic_host(stub.base, "FAKE_ANTHROPIC_KEY", **spec), tmp_path)


def test_the_count_never_holds_the_request_and_the_local_estimate_is_recorded_at_once(
    stub, tmp_path
):
    stub.delay = 1.5
    world = _world(stub, tmp_path)
    usage_estimate.TiktokenEstimator().count("warm the encoding")
    started = time.monotonic()
    world.charge()
    elapsed = time.monotonic() - started
    assert elapsed < 0.75, f"charge waited {elapsed:.2f}s for count_tokens"
    now = world.entry()  # the local estimate: 5 prompt + 2 answer tokens
    assert (now.tokens_in, now.tokens_out, now.requests) == (5, 2, 1)
    assert now.estimators == ("tiktoken",)
    assert world.user().tokens_in == 5


def test_the_exact_count_corrects_user_and_group_totals_without_a_new_request(stub, tmp_path):
    world = _world(stub, tmp_path)
    world.charge()
    world.drain()
    entry = world.entry()
    assert (entry.tokens_in, entry.tokens_out) == (77, 2)
    assert entry.requests == 1 and entry.estimated == 1
    assert entry.estimators == ("provider_api", "tiktoken")
    assert entry.cost_usd == pytest.approx(usd(77, 2))
    for total in (world.user(), world.group()):
        assert (total.requests, total.tokens_in, total.tokens_out) == (1, 77, 2)
        assert total.estimated == 1
        assert total.cost_usd == pytest.approx(usd(77, 2))


def test_a_smaller_exact_count_corrects_downward(stub, tmp_path):
    stub.reply = 2
    world = _world(stub, tmp_path)
    world.charge()
    world.drain()
    assert world.entry().tokens_in == 2
    assert world.user().cost_usd == pytest.approx(usd(2, 2))
    assert world.group().cost_usd == pytest.approx(usd(2, 2))


def test_the_correction_lands_in_the_period_of_the_original(stub, tmp_path, monkeypatch):
    world = _world(stub, tmp_path)
    start = world.quota.clock()
    world.quota.clock = lambda: start
    stub.delay = 0.3
    world.charge()
    world.quota.clock = lambda: start + 90 * 86400  # later: another month by the time it lands
    world.drain()
    from routellm.quota_store import period_key

    assert world.quota.store.usage("p", period_key("month", start)).tokens_in == 77
    assert world.quota.store.usage("p", period_key("month", start + 90 * 86400)).tokens_in == 0


@pytest.mark.parametrize("status", [500, 429])
def test_a_failed_count_leaves_the_estimate_and_logs_once(stub, tmp_path, caplog, status):
    stub.status = status
    world = _world(stub, tmp_path)
    with caplog.at_level(logging.WARNING, logger="routellm.usage_estimate"):
        world.charge()
        world.charge()
        world.drain()
    entry = world.entry()
    assert (entry.tokens_in, entry.requests) == (10, 2)  # 5 each, never corrected
    assert entry.estimators == ("tiktoken",)
    assert len([r for r in caplog.records if "provider_api" in r.getMessage()]) == 1


def test_a_count_past_the_timeout_leaves_the_estimate(stub, tmp_path):
    stub.delay = 1.0
    world = _world(stub, tmp_path, timeout_ms=100)
    world.charge()
    world.drain()
    assert world.entry().tokens_in == 5 and world.entry().estimators == ("tiktoken",)


def test_an_unset_credential_leaves_the_estimate(stub, tmp_path, monkeypatch):
    world = _world(stub, tmp_path)
    monkeypatch.delenv("FAKE_ANTHROPIC_KEY")
    world.charge()
    world.drain()
    assert world.entry().tokens_in == 5 and stub.calls == []


def test_a_full_queue_drops_the_count_with_a_log_and_nothing_breaks(stub, tmp_path, caplog):
    stub.delay = 0.5
    world = _world(stub, tmp_path)
    world.host.usage_estimation._worker = usage_estimate._CountWorker(size=1, threads=1)
    with caplog.at_level(logging.WARNING, logger="routellm.usage_estimate"):
        for _ in range(5):
            world.charge()
        world.drain()
    entry = world.entry()
    assert entry.requests == 5
    corrected = (entry.tokens_in - 25) / 72  # each correction adds 77 - 5
    assert 1 <= corrected < 5 and corrected == int(corrected)
    assert len([r for r in caplog.records if "queue full" in r.getMessage()]) == 1


def test_the_endpoints_own_credential_goes_with_the_call(stub, tmp_path):
    world = _world(stub, tmp_path)
    world.charge()
    world.drain()
    (path, headers, body) = stub.calls[0]
    headers = {k.lower(): v for k, v in headers.items()}
    assert path == "/v1/messages/count_tokens" and body["model"] == "claude-test"
    assert headers["x-api-key"] == "sk-ant-fake"
    assert headers["anthropic-version"] == "2023-06-01"


def test_the_endpoints_extra_headers_go_with_the_call_but_never_replace_the_credential(
    stub, tmp_path
):
    host = anthropic_host(
        stub.base,
        "FAKE_ANTHROPIC_KEY",
        extra={"extra_headers": {"anthropic-workspace-id": "wrkspc_test", "x-api-key": "nope"}},
    )
    world = World(host, tmp_path)
    world.charge()
    world.drain()
    (_, headers, _) = stub.calls[0]
    headers = {k.lower(): v for k, v in headers.items()}
    assert headers["anthropic-workspace-id"] == "wrkspc_test"
    assert headers["x-api-key"] == "sk-ant-fake"


def test_the_payload_has_the_requests_system_roles_and_tools(stub, tmp_path):
    from routellm.tests.test_usage_estimate_cassette import MESSAGES, TOOLS

    world = _world(stub, tmp_path)
    world.charge([*MESSAGES, {"role": "user", "content": "and tomorrow?"}], TOOLS)
    world.drain()
    body = stub.calls[0][2]
    assert body["system"] == "You are terse."
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert body["messages"][2]["content"][-1] == {"type": "text", "text": "and tomorrow?"}
    assert body["tools"][0]["name"] == "get_weather"
    assert set(body) == {"model", "system", "messages", "tools"}
