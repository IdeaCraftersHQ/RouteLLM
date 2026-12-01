"""A real tool-call answer through the gateway, as is and through a dialect.

The upstream's tool call (id, function name, arguments) is read from the
cassette xrr replayed (see xrr_upstream.py) and compared with what the
client got: on chat completions it must arrive unchanged; on the
Anthropic Messages dialect (Anthropic in, OpenAI-compatible upstream
out) it must arrive as the equivalent `tool_use` block. Streamed and not.
The server runs in a subprocess with both endpoints on the proxy.
"""

import json

import pytest

from routellm.tests.cassette_world import (
    SAMPLING,
    WEATHER_ASK,
    WEATHER_TOOL,
    finish_reasons,
    openai_ep,
    sse_data,
    streamed_tool_calls,
    tool_calls,
)
from routellm.tests.test_audit_server import KEY_A, _run

pytestmark = pytest.mark.slow

CONFIG = {"cache": {"enabled": False}}
CHAT = {
    "model": "default",
    "messages": [{"role": "user", "content": WEATHER_ASK}],
    "tools": [WEATHER_TOOL],
    "max_tokens": 64,
    **SAMPLING,
}
MESSAGES_API = {
    "model": "default",
    "max_tokens": 64,
    "temperature": 0,
    "messages": [{"role": "user", "content": WEATHER_ASK}],
    "tools": [
        {
            "name": WEATHER_TOOL["function"]["name"],
            "description": WEATHER_TOOL["function"]["description"],
            "input_schema": WEATHER_TOOL["function"]["parameters"],
        }
    ],
}
ANTHROPIC_HEADERS = {"x-api-key": KEY_A, "anthropic-version": "2023-06-01", "X-Data-Class": "open"}


def _ep(url):
    return {"a": openai_ep(url), "b": openai_ep(url)}


def _upstream_call(proxy):
    """The upstream's one answer: a tool call, as the model really sent it."""
    (answer,) = proxy.served()
    assert answer.status == 200
    return answer


def test_chat_tool_call_arrives_unchanged(tmp_path, xrr_upstream):
    out = _run(
        tmp_path,
        f"""
r = client.post("/v1/chat/completions", json={CHAT!r}, headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
emit({{"status": r.status_code, "body": r.json()}})
""",
        ep_extra=_ep(xrr_upstream.url),
        config_extra=CONFIG,
    )
    xrr_upstream.check()
    upstream = _upstream_call(xrr_upstream).json()["choices"][0]
    sent = tool_calls(upstream["message"])
    assert sent and sent[0][1] == WEATHER_TOOL["function"]["name"]

    assert out["status"] == 200
    (choice,) = out["body"]["choices"]
    assert tool_calls(choice["message"]) == sent
    assert choice["finish_reason"] == upstream["finish_reason"] == "tool_calls"


def test_streamed_chat_tool_call_arrives_unchanged(tmp_path, xrr_upstream):
    body = {**CHAT, "stream": True}
    out = _run(
        tmp_path,
        f"""
h = H("{KEY_A}", **{{"X-Data-Class": "open"}})
with client.stream("POST", "/v1/chat/completions", json={body!r}, headers=h) as r:
    lines = list(r.iter_lines())
emit({{"status": r.status_code, "lines": lines}})
""",
        ep_extra=_ep(xrr_upstream.url),
        config_extra=CONFIG,
    )
    xrr_upstream.check()
    upstream = _upstream_call(xrr_upstream).chunks()
    sent = streamed_tool_calls(upstream)
    assert sent and sent[0][1] == WEATHER_TOOL["function"]["name"]

    assert out["status"] == 200
    relayed = sse_data(out["lines"])
    assert streamed_tool_calls(relayed) == sent
    assert finish_reasons(relayed) == finish_reasons(upstream) == ["tool_calls"]
    # The gateway asked for usage; this client did not, and reads none.
    assert any(chunk.get("usage") for chunk in upstream)
    assert not any("usage" in chunk for chunk in relayed)


def test_messages_dialect_turns_the_real_tool_call_into_a_tool_use_block(tmp_path, xrr_upstream):
    out = _run(
        tmp_path,
        f"""
r = client.post("/v1/messages", json={MESSAGES_API!r}, headers={ANTHROPIC_HEADERS!r})
emit({{"status": r.status_code, "body": r.json()}})
""",
        ep_extra=_ep(xrr_upstream.url),
        config_extra=CONFIG,
    )
    xrr_upstream.check()
    ((call_id, name, arguments),) = tool_calls(
        _upstream_call(xrr_upstream).json()["choices"][0]["message"]
    )

    assert out["status"] == 200, out["body"]
    body = out["body"]
    assert body["type"] == "message" and body["role"] == "assistant"
    assert body["stop_reason"] == "tool_use"
    (block,) = [b for b in body["content"] if b["type"] == "tool_use"]
    assert (block["id"], block["name"], block["input"]) == (call_id, name, arguments)


def _anthropic_events(lines):
    """`(event, data)` pairs of an Anthropic SSE stream."""
    out, event = [], None
    for line in lines:
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            out.append((event, json.loads(line[5:].strip())))
    return out


def test_streamed_messages_dialect_carries_the_real_tool_call(tmp_path, xrr_upstream):
    body = {**MESSAGES_API, "stream": True}
    out = _run(
        tmp_path,
        f"""
with client.stream("POST", "/v1/messages", json={body!r}, headers={ANTHROPIC_HEADERS!r}) as r:
    lines = list(r.iter_lines())
emit({{"status": r.status_code, "lines": lines}})
""",
        ep_extra=_ep(xrr_upstream.url),
        config_extra=CONFIG,
    )
    xrr_upstream.check()
    ((call_id, name, arguments),) = streamed_tool_calls(_upstream_call(xrr_upstream).chunks())

    assert out["status"] == 200
    events = _anthropic_events(out["lines"])
    kinds = [e for e, _ in events]
    assert kinds[0] == "message_start" and kinds[-1] == "message_stop"
    (start,) = [
        d["content_block"]
        for e, d in events
        if e == "content_block_start" and d["content_block"]["type"] == "tool_use"
    ]
    partial = "".join(
        d["delta"]["partial_json"]
        for e, d in events
        if e == "content_block_delta" and d["delta"]["type"] == "input_json_delta"
    )
    assert (start["id"], start["name"], json.loads(partial)) == (call_id, name, arguments)
    (stop,) = [d["delta"]["stop_reason"] for e, d in events if e == "message_delta"]
    assert stop == "tool_use"
