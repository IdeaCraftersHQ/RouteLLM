"""Cache markers from every dialect that carries one reach the upstream unchanged.

The harness server routes to an OpenAI-compatible fake on its own base, the
family litellm forwards markers to verbatim, so what the fake records is
exactly what this server handed litellm. Each dialect runs once streamed and
once not. The decode tests pin where a Bedrock Converse `cachePoint` lands.
"""

import json

import httpx
import pytest

from routellm.tests.adapters.conformance import KEY
from routellm.tests.adapters.test_anthropic_messages import HEADERS
from routellm.tests.adapters.test_anthropic_messages import decode as anthropic_decode
from routellm.tests.adapters.test_bedrock_converse import decode as converse_decode

CC = {"type": "ephemeral"}
POINT = {"cachePoint": {"type": "default"}}
BEARER = {"authorization": f"Bearer {KEY}"}
STREAMS = pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])


def _post(harness, path, body, headers):
    response = httpx.post(f"{harness.base}{path}", json=body, headers=headers, timeout=60)
    assert response.status_code == 200, response.text
    # a stream is only complete once read; the upstream saw the body before the first byte
    assert harness.upstream.hits, "the request never reached the upstream"
    return harness.upstream.hits[-1][2]


def _anthropic_body(text, stream):
    return {
        "model": "default",
        "max_tokens": 32,
        "stream": stream,
        "system": [{"type": "text", "text": "stable prefix", "cache_control": CC}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": text, "cache_control": CC}]}
        ],
        "tools": [{"name": "f", "input_schema": {"type": "object"}, "cache_control": CC}],
    }


def _assert_anthropic_markers(sent, text):
    assert sent["messages"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": "stable prefix", "cache_control": CC}],
    }
    assert sent["messages"][1] == {
        "role": "user",
        "content": [{"type": "text", "text": text, "cache_control": CC}],
    }
    assert sent["tools"][0]["cache_control"] == CC
    assert json.dumps(sent).count('"cache_control"') == 3


@pytest.mark.slow
@STREAMS
def test_chat_completions(harness, stream):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": CC}]},
        {
            "role": "user",
            "content": [{"type": "text", "text": f"chat {stream}", "cache_control": CC}],
        },
    ]
    tools = [
        {
            "type": "function",
            "function": {"name": "f", "parameters": {"type": "object"}},
            "cache_control": CC,
        }
    ]
    body = {"model": "default", "messages": messages, "tools": tools, "stream": stream}
    sent = _post(harness, "/v1/chat/completions", body, BEARER)
    assert sent["messages"] == messages
    assert sent["tools"] == tools


@pytest.mark.slow
@STREAMS
def test_anthropic_messages(harness, stream):
    text = f"anthropic {stream}"
    sent = _post(
        harness,
        "/v1/messages",
        _anthropic_body(text, stream),
        {**HEADERS, "x-api-key": KEY},
    )
    _assert_anthropic_markers(sent, text)


@pytest.mark.slow
@STREAMS
def test_bedrock_invoke_anthropic_body(harness, stream):
    text = f"invoke {stream}"
    body = _anthropic_body(text, stream=False)
    del body["model"], body["stream"]
    body["anthropic_version"] = "bedrock-2023-05-31"
    verb = "invoke-with-response-stream" if stream else "invoke"
    sent = _post(harness, f"/model/default/{verb}", body, BEARER)
    _assert_anthropic_markers(sent, text)


@pytest.mark.slow
@STREAMS
def test_bedrock_converse(harness, stream):
    text = f"converse {stream}"
    body = {
        "system": [{"text": "stable prefix"}, POINT],
        "messages": [{"role": "user", "content": [{"text": text}, POINT]}],
        "toolConfig": {
            "tools": [
                {"toolSpec": {"name": "f", "inputSchema": {"json": {"type": "object"}}}},
                POINT,
            ]
        },
    }
    verb = "converse-stream" if stream else "converse"
    sent = _post(harness, f"/model/default/{verb}", body, BEARER)
    _assert_anthropic_markers(sent, text)


# -- decode -------------------------------------------------------------------------------


def test_anthropic_markers_are_kept_wherever_they_appear():
    request, _ = anthropic_decode(
        {
            "model": "default",
            "max_tokens": 8,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "q", "cache_control": CC}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "a", "cache_control": CC},
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "f",
                            "input": {},
                            "cache_control": CC,
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": "r",
                            "cache_control": CC,
                        }
                    ],
                },
            ],
            "tools": [{"name": "f", "input_schema": {"type": "object"}}],
        }
    )
    user, assistant, tool = request.messages
    assert user["content"] == [{"type": "text", "text": "q", "cache_control": CC}]
    assert assistant["content"] == [{"type": "text", "text": "a", "cache_control": CC}]
    assert assistant["tool_calls"][0]["cache_control"] == CC
    assert tool["cache_control"] == CC


def test_converse_cache_points_mark_the_block_before_them():
    request, _ = converse_decode(
        {
            "system": [POINT, {"text": "a"}, {"text": "b"}, POINT],
            "messages": [
                {"role": "user", "content": [{"text": "q"}, {"text": "r"}, POINT]},
                {
                    "role": "assistant",
                    "content": [
                        {"text": "t"},
                        POINT,
                        {"toolUse": {"toolUseId": "t1", "name": "f", "input": {}}},
                        POINT,
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"toolResult": {"toolUseId": "t1", "content": [{"text": "out"}]}},
                        POINT,
                    ],
                },
            ],
            "toolConfig": {
                "tools": [
                    {"toolSpec": {"name": "f"}},
                    POINT,
                    {"toolSpec": {"name": "g"}},
                ]
            },
        }
    )
    system, user, assistant, tool = request.messages
    assert system == {
        "role": "system",
        "content": [
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b", "cache_control": CC},
        ],
    }
    assert user["content"] == [
        {"type": "text", "text": "q"},
        {"type": "text", "text": "r", "cache_control": CC},
    ]
    assert assistant["content"] == [{"type": "text", "text": "t", "cache_control": CC}]
    assert assistant["tool_calls"][0]["cache_control"] == CC
    assert tool == {"role": "tool", "tool_call_id": "t1", "content": "out", "cache_control": CC}
    assert request.tools[0]["cache_control"] == CC and "cache_control" not in request.tools[1]


def test_converse_without_cache_points_keeps_its_plain_shapes():
    request, _ = converse_decode(
        {
            "system": [{"text": "a"}, {"text": "b"}],
            "messages": [{"role": "user", "content": [{"text": "q"}]}],
        }
    )
    assert request.messages == [
        {"role": "system", "content": "a\n\nb"},
        {"role": "user", "content": "q"},
    ]
