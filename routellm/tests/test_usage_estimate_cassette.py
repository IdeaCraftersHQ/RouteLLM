"""`provider_api` against Anthropic's real `count_tokens`, replayed by xrr.

The cassettes hold the request the gateway sent (system, role-preserving
messages, tools) and the count the real API answered. Replay is the
default and needs no key. To record, with a key (see DEVELOPING.md):

    XRR_MODE=record ROUTELLM_XRR_UPSTREAM=https://api.anthropic.com \
      ANTHROPIC_API_KEY=... [ANTHROPIC_WORKSPACE_ID=wrkspc_...] python -m pytest \
      routellm/tests/test_usage_estimate_cassette.py -q

The key travels as the `x-api-key` header, which xrr neither matches nor
saves; the answer is cut to the count and a content type
(`xrr_upstream.SCRUB_ANSWERS`).
"""

import json
import os
import re

import pytest
import yaml

from routellm.tests import xrr_upstream as xu
from routellm.tests.provider_api_world import World, anthropic_host, usd

KEY_ENV = "ANTHROPIC_API_KEY"
WORKSPACE_ENV = "ANTHROPIC_WORKSPACE_ID"  # only for a key not scoped to a workspace
MODEL = "claude-haiku-5-5"  # a real model: count_tokens refuses unknown ids
SYSTEM = "You are terse."
CALL = {
    "id": "toolu_01",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}
MESSAGES = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "What is the weather in Paris?"},
    {"role": "assistant", "content": None, "tool_calls": [CALL]},
    {"role": "tool", "tool_call_id": "toolu_01", "content": "18 C, clear"},
]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


@pytest.fixture
def world(xrr_upstream, tmp_path, monkeypatch):
    if xrr_upstream.settings.mode == xu.RECORD:
        if not os.environ.get(KEY_ENV):
            pytest.fail(f"recording needs {KEY_ENV} set", pytrace=False)
    else:
        monkeypatch.setenv(KEY_ENV, "replay-placeholder")  # replay never contacts the API
    # A key not scoped to a workspace needs the workspace id on every call; the
    # header is not part of the recorded request key, so replay needs none.
    workspace = os.environ.get(WORKSPACE_ENV)
    extra = {"extra_headers": {"anthropic-workspace-id": workspace}} if workspace else None
    return World(anthropic_host(xrr_upstream.url, KEY_ENV, extra=extra, model=MODEL), tmp_path)


def _asked(xrr_upstream):
    """The recorded request key: what the gateway really sent."""
    (req,) = sorted(xrr_upstream.cassettes.glob("http-*.req.yaml"))
    return json.loads(yaml.safe_load(req.read_text())["payload"]["body"])["key"]


def test_the_exact_count_corrects_the_estimate_for_user_and_group(world, xrr_upstream):
    world.charge(MESSAGES, TOOLS)
    world.drain()
    xrr_upstream.check()
    (answer,) = xrr_upstream.served()
    exact = answer.json()["input_tokens"]
    assert isinstance(exact, int) and exact > 0
    entry = world.entry()
    assert entry.tokens_in == exact and entry.requests == 1
    assert entry.estimators == ("provider_api", "tiktoken")
    assert entry.cost_usd == pytest.approx(usd(exact, entry.tokens_out))
    for total in (world.user(), world.group()):
        assert (total.requests, total.tokens_in) == (1, exact)
        assert total.cost_usd == pytest.approx(usd(exact, entry.tokens_out))


def test_the_request_sent_keeps_system_roles_and_tools(world, xrr_upstream):
    world.charge(MESSAGES, TOOLS)
    world.drain()
    xrr_upstream.check()  # the real API accepted this shape
    key = _asked(xrr_upstream)
    assert key["/system"] == SYSTEM
    messages = key["/messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"][0]["type"] == "tool_use"
    assert messages[1]["content"][0]["input"] == {"city": "Paris"}
    assert messages[2]["content"][0]["type"] == "tool_result"
    assert messages[2]["content"][0]["tool_use_id"] == messages[1]["content"][0]["id"]
    (tool,) = key["/tools"]
    assert tool["name"] == "get_weather" and tool["input_schema"]["required"] == ["city"]
    assert set(tool) <= {"name", "description", "input_schema"}


def test_no_cassette_holds_a_key(world, xrr_upstream):
    world.charge(MESSAGES, TOOLS)
    world.drain()
    secrets = ["sk-ant-"]
    if os.environ.get(KEY_ENV) and os.environ[KEY_ENV] != "replay-placeholder":
        secrets.append(os.environ[KEY_ENV])
    files = [*xu.CASSETTES.glob("test_usage_estimate_cassette/*/*.yaml")]
    assert files, "no cassettes to check"
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not any(re.search(re.escape(s), text) for s in secrets), path
        assert "x-api-key" not in text.lower(), path
