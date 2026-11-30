"""Provider prompt caching: what reaches the provider, the auto-inject option, cache token counts.

Four layers:

- `TestLitellm*` pin what the installed litellm does with a `cache_control`
  marker per provider family, and which usage fields carry cache reads and
  writes, by capturing the body it sends to a loopback fake upstream (or,
  for api.openai.com, by running its request transform: nothing is sent).
  A litellm upgrade that changes either fails here, by family.
- `routellm.prompt_cache` on its own: where a marker is found, where one is
  added, which families take one, and the guards around it.
- The endpoint option, the server path (subprocess, real app, fake
  upstreams) and the fallback that must go out unmodified.
- Cache token counts on the audit event, the stream-end callbacks and the
  trace record; markers kept across audio and video rewrites.
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
from pydantic import ValidationError

from routellm import prompt_cache
from routellm.cost import cache_tokens
from routellm.endpoints import Endpoint, EndpointRegistry
from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

REPO_ROOT = Path(__file__).resolve().parents[2]
CC = {"type": "ephemeral"}


def _marked_messages():
    return [
        {"role": "system", "content": [{"type": "text", "text": "SYS", "cache_control": CC}]},
        {"role": "user", "content": [{"type": "text", "text": "USR", "cache_control": CC}]},
    ]


def _marked_tools():
    return [
        {
            "type": "function",
            "function": {"name": "f", "description": "d", "parameters": {"type": "object"}},
            "cache_control": CC,
        }
    ]


@pytest.fixture
def aws(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-secret")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")


def _sent(model, *, tools=True, native=None, openai_path=False, messages=None):
    """The body litellm sends for `model` to a fake upstream, and its response (or None)."""
    fake = FakeUpstream("p")
    fake.native = native
    res = None
    try:
        res = litellm.completion(
            model=model,
            messages=messages or _marked_messages(),
            tools=_marked_tools() if tools else None,
            api_base=fake.base if openai_path else fake.base.removesuffix("/v1"),
            api_key="k",
            num_retries=0,
            max_tokens=5,
        )
    except Exception:  # the answer shape is not the point when native is None
        res = None
    assert fake.hits, f"{model}: nothing reached the upstream"
    return fake.hits[-1][2], res


def _markers(obj) -> int:
    return json.dumps(obj).count('"cache_control"')


# -- litellm: request bodies, per provider family ----------------------------------------


class TestLitellmForwarding:
    def test_anthropic_forwards_markers_on_system_parts_and_tools(self):
        body, _ = _sent("anthropic/claude-sonnet-4-5")
        assert body["system"] == [{"type": "text", "text": "SYS", "cache_control": CC}]
        assert body["messages"][0]["content"][0]["cache_control"] == CC
        assert body["tools"][0]["cache_control"] == CC

    def test_anthropic_forwards_markers_on_tool_calls_and_tool_results(self):
        messages = [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                        "cache_control": CC,
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "r", "cache_control": CC},
        ]
        body, _ = _sent("anthropic/claude-sonnet-4-5", messages=messages)
        assistant, result = body["messages"][1], body["messages"][2]
        assert assistant["content"][-1] == {
            "type": "tool_use",
            "id": "t1",
            "name": "f",
            "input": {},
            "cache_control": CC,
        }
        assert result["content"][0]["cache_control"] == CC

    def test_bedrock_invoke_forwards_markers(self, aws):
        body, _ = _sent("bedrock/invoke/anthropic.claude-3-7-sonnet-20250219-v1:0")
        assert body["system"][0]["cache_control"] == CC
        assert body["messages"][0]["content"][0]["cache_control"] == CC
        assert body["tools"][0]["cache_control"] == CC

    def test_bedrock_converse_translates_markers_to_cache_points(self, aws):
        body, _ = _sent("bedrock/anthropic.claude-3-7-sonnet-20250219-v1:0")
        point = {"cachePoint": {"type": "default"}}
        assert body["system"] == [{"text": "SYS"}, point]
        assert body["messages"][0]["content"] == [{"text": "USR"}, point]
        assert body["toolConfig"]["tools"][-1] == point
        assert _markers(body) == 0

    def test_bedrock_converse_drops_markers_for_a_model_without_prompt_caching(self, aws):
        body, _ = _sent("bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0")
        assert "cachePoint" not in json.dumps(body) and _markers(body) == 0

    def test_openai_compatible_base_forwards_markers_verbatim(self):
        body, _ = _sent("openai/model-x", openai_path=True)
        assert body["messages"] == _marked_messages()
        assert body["tools"] == _marked_tools()

    def test_openrouter_forwards_markers_verbatim(self):
        body, _ = _sent("openrouter/anthropic/claude-sonnet-4.5", openai_path=True)
        assert body["messages"] == _marked_messages()

    def test_openai_itself_has_its_markers_stripped(self):
        from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig

        body = OpenAIGPTConfig().transform_request(
            model="gpt-4o",
            messages=_marked_messages(),
            optional_params={"tools": _marked_tools()},
            litellm_params={
                "custom_llm_provider": "openai",
                "api_base": "https://api.openai.com/v1",
            },
            headers={},
        )
        assert _markers(body) == 0

    def test_gemini_drops_markers_on_a_short_prompt(self):
        body, _ = _sent("gemini/gemini-2.5-flash")
        assert _markers(body) == 0 and body["system_instruction"] == {"parts": [{"text": "SYS"}]}

    def test_ollama_chat_drops_message_markers(self):
        body, _ = _sent("ollama_chat/llama3", tools=False)
        assert body["messages"][0] == {"role": "system", "content": "SYS", "images": []}
        assert _markers(body) == 0

    def test_litellm_adds_no_marker_of_its_own_by_default(self):
        assert litellm.enable_anthropic_prompt_caching is False
        body, _ = _sent(
            "anthropic/claude-sonnet-4-5",
            tools=False,
            messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "q"}],
        )
        assert _markers(body) == 0


# -- litellm: usage fields, per provider family ------------------------------------------

_ANTHROPIC_ANSWER = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude",
    "content": [{"type": "text", "text": "hi"}],
    "stop_reason": "end_turn",
    "usage": {
        "input_tokens": 10,
        "output_tokens": 2,
        "cache_creation_input_tokens": 100,
        "cache_read_input_tokens": 200,
    },
}
_CONVERSE_ANSWER = {
    "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
    "stopReason": "end_turn",
    "usage": {
        "inputTokens": 10,
        "outputTokens": 2,
        "totalTokens": 312,
        "cacheReadInputTokens": 200,
        "cacheWriteInputTokens": 100,
    },
    "metrics": {"latencyMs": 1},
}
_GEMINI_ANSWER = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP"}
    ],
    "usageMetadata": {
        "promptTokenCount": 210,
        "candidatesTokenCount": 2,
        "totalTokenCount": 212,
        "cachedContentTokenCount": 200,
    },
}
_OLLAMA_ANSWER = {
    "model": "llama3",
    "created_at": "2024-01-01T00:00:00Z",
    "message": {"role": "assistant", "content": "hi"},
    "done": True,
    "prompt_eval_count": 10,
    "eval_count": 2,
}


def _openai_answer(usage):
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
        ],
        "usage": usage,
    }


class TestLitellmUsage:
    @pytest.mark.parametrize(
        "model",
        ["anthropic/claude-sonnet-4-5", "bedrock/invoke/anthropic.claude-3-7-sonnet-20250219-v1:0"],
    )
    def test_anthropic_shapes_report_reads_and_writes(self, model, aws):
        _, res = _sent(model, tools=False, native=_ANTHROPIC_ANSWER)
        assert cache_tokens(res.usage) == {"cache_read_tokens": 200, "cache_write_tokens": 100}
        # cached tokens are inside prompt_tokens, which is what cost_usd prices
        assert res.usage.prompt_tokens == 310

    def test_bedrock_converse_reports_reads_and_writes(self, aws):
        _, res = _sent(
            "bedrock/anthropic.claude-3-7-sonnet-20250219-v1:0",
            tools=False,
            native=_CONVERSE_ANSWER,
        )
        assert cache_tokens(res.usage) == {"cache_read_tokens": 200, "cache_write_tokens": 100}

    def test_gemini_reports_reads_only(self):
        _, res = _sent("gemini/gemini-2.5-flash", tools=False, native=_GEMINI_ANSWER)
        assert cache_tokens(res.usage) == {"cache_read_tokens": 200, "cache_write_tokens": None}

    def test_openai_compatible_reports_what_the_server_sends(self):
        usage = {
            "prompt_tokens": 210,
            "completion_tokens": 2,
            "total_tokens": 212,
            "prompt_tokens_details": {"cached_tokens": 200},
        }
        _, res = _sent(
            "openai/model-x", tools=False, native=_openai_answer(usage), openai_path=True
        )
        assert cache_tokens(res.usage) == {"cache_read_tokens": 200, "cache_write_tokens": None}
        anthropic_style = {
            "prompt_tokens": 210,
            "completion_tokens": 2,
            "total_tokens": 212,
            "cache_read_input_tokens": 200,
            "cache_creation_input_tokens": 9,
        }
        _, res = _sent(
            "openai/model-x", tools=False, native=_openai_answer(anthropic_style), openai_path=True
        )
        assert cache_tokens(res.usage) == {"cache_read_tokens": 200, "cache_write_tokens": 9}

    def test_ollama_reports_none(self):
        _, res = _sent("ollama_chat/llama3", tools=False, native=_OLLAMA_ANSWER)
        assert cache_tokens(res.usage) == {"cache_read_tokens": None, "cache_write_tokens": None}


# -- cost.cache_tokens --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (None, (None, None)),
        ({"prompt_tokens": 3}, (None, None)),
        ({"prompt_tokens_details": {"cached_tokens": 4}}, (4, None)),
        ({"prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}}, (0, 0)),
        ({"cache_read_input_tokens": 5, "cache_creation_input_tokens": 6}, (5, 6)),
        ({"prompt_tokens_details": {"cache_creation_tokens": 7}}, (None, 7)),
        ({"prompt_tokens_details": {"cached_tokens": True}}, (None, None)),
        (SimpleNamespace(prompt_tokens_details=SimpleNamespace(cached_tokens=8)), (8, None)),
    ],
)
def test_cache_tokens(usage, expected):
    got = cache_tokens(usage)
    assert (got["cache_read_tokens"], got["cache_write_tokens"]) == expected


# -- routellm.prompt_cache ----------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"messages": [{"role": "user", "content": "q", "cache_control": CC}]},
        {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "q", "cache_control": CC}]}
            ]
        },
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "t", "type": "function", "cache_control": CC}],
                }
            ]
        },
        {"messages": [{"role": "user", "content": "q"}], "tools": _marked_tools()},
        {
            "messages": [{"role": "user", "content": "q"}],
            "tools": [{"type": "function", "function": {"name": "f", "cache_control": CC}}],
        },
    ],
)
def test_a_marker_is_found_wherever_it_is(kwargs):
    assert prompt_cache.carries_marker(kwargs)


def test_no_marker_in_a_plain_request():
    kwargs = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
        ],
        "tools": [{"type": "function", "function": {"name": "f"}}],
    }
    assert not prompt_cache.carries_marker(kwargs)
    assert not prompt_cache.carries_marker({"messages": "bare string"})


def test_inject_marks_the_last_block_of_the_leading_system_run():
    kwargs = {
        "messages": [
            {"role": "system", "content": "one"},
            {
                "role": "system",
                "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            },
            {"role": "user", "content": "q"},
            {"role": "system", "content": "mid-conversation note"},
        ],
        "tools": [{"type": "function", "function": {"name": "f"}}],
    }
    before = json.loads(json.dumps(kwargs))
    out = prompt_cache.with_marker(kwargs)
    assert kwargs == before  # never mutated
    assert out["messages"][1]["content"] == [
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b", "cache_control": CC},
    ]
    assert _markers(out) == 1


def test_inject_turns_a_string_system_prompt_into_one_marked_text_part():
    out = prompt_cache.with_marker(
        {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]}
    )
    assert out["messages"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": "s", "cache_control": CC}],
    }


def test_inject_marks_the_last_tool_without_a_system_prompt():
    tools = [
        {"type": "function", "function": {"name": "f"}},
        {"type": "function", "function": {"name": "g"}},
    ]
    out = prompt_cache.with_marker({"messages": [{"role": "user", "content": "q"}], "tools": tools})
    assert out["tools"][1] == {**tools[1], "cache_control": CC}
    assert "cache_control" not in tools[1] and _markers(out) == 1


def test_inject_adds_nothing_without_system_or_tools():
    kwargs = {"messages": [{"role": "user", "content": "q"}]}
    assert prompt_cache.with_marker(kwargs) == kwargs
    empty = {"messages": [{"role": "system", "content": ""}, {"role": "user", "content": "q"}]}
    assert _markers(prompt_cache.with_marker(empty)) == 0


@pytest.mark.parametrize(
    ("model", "api_base", "takes"),
    [
        ("anthropic/claude-sonnet-4-5", None, True),
        ("bedrock/anthropic.claude-3-7-sonnet-20250219-v1:0", None, True),
        ("bedrock/invoke/anthropic.claude-3-7-sonnet-20250219-v1:0", None, True),
        ("openrouter/anthropic/claude-sonnet-4.5", None, True),
        ("openai/model-x", "http://127.0.0.1:8000/v1", True),
        ("openai/gpt-4o", None, False),
        ("openai/gpt-4o", "https://api.openai.com/v1", False),
        ("gemini/gemini-2.5-flash", None, False),
        ("ollama_chat/llama3", "http://127.0.0.1:11434", False),
        ("not-a-provider-model", None, False),
    ],
)
def test_which_families_take_an_injected_marker(model, api_base, takes):
    assert prompt_cache.takes_markers(model, api_base) is takes


def _host(auto_inject=True, treatment=None):
    registry = EndpointRegistry.from_config(
        {
            "endpoints": {
                "a": {
                    "model": "openai/model-a",
                    "api_base": "http://127.0.0.1:9/v1",
                    "prompt_cache": {"auto_inject": auto_inject},
                },
                "b": {"model": "openai/model-b", "api_base": "http://127.0.0.1:9/v1"},
            }
        }
    )
    policy = None
    if treatment is not None:
        policy = SimpleNamespace(classes={"pii": SimpleNamespace(treatment=treatment)})
    return SimpleNamespace(endpoints=registry, policy=policy)


PLAIN = {
    "model": "m",
    "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
}
REQS = SimpleNamespace(data_class="pii")


def _auto_inject(host, name="a", kwargs=PLAIN, model="openai/model-a", reqs=REQS):
    return prompt_cache.auto_inject(host, kwargs, name, model, "http://127.0.0.1:9/v1", reqs)


def test_auto_inject_injects_on_an_opted_in_endpoint():
    assert _markers(_auto_inject(_host(), reqs=None)) == 1
    assert _markers(_auto_inject(_host(treatment="raw"))) == 1


def test_auto_inject_leaves_an_endpoint_without_the_option_alone():
    assert _auto_inject(_host(), name="b") is PLAIN
    assert _auto_inject(_host(auto_inject=False)) is PLAIN


def test_auto_inject_never_injects_under_redact():
    assert _auto_inject(_host(treatment="redact")) is PLAIN


def test_auto_inject_never_adds_to_a_caller_marker():
    marked = {**PLAIN, "tools": _marked_tools()}
    assert _auto_inject(_host(), kwargs=marked) is marked


def test_auto_inject_skips_a_family_that_takes_no_marker():
    assert _auto_inject(_host(), model="gemini/gemini-2.5-flash") is PLAIN


# -- the endpoint option ------------------------------------------------------------------


def test_option_is_off_by_default():
    assert Endpoint(name="e", model="m").prompt_cache.auto_inject is False


def test_option_parses():
    assert Endpoint(
        name="e", model="m", prompt_cache={"auto_inject": True}
    ).prompt_cache.auto_inject


@pytest.mark.parametrize(
    "value", [{"auto_inject": True, "ttl": "1h"}, {"auto": True}, {"auto_inject": "yes"}, "on"]
)
def test_option_refuses_unknown_keys_and_non_booleans(value):
    with pytest.raises(ValidationError):
        Endpoint(name="e", model="m", prompt_cache=value)


# -- the server path ----------------------------------------------------------------------

_PREAMBLE = """
import json, sys
from routellm.tests.fake_upstream import FakeUpstream
sys.argv = ["x", "--config", {config!r}, "--routers", "random"]

A = FakeUpstream("A")   # strong side: the picked leaf at threshold 0
B = FakeUpstream("B")   # weak side: its sibling, the fallback
open({config!r}, "w").write(json.dumps({{
    "endpoints": {{
        "a": {{"model": "openai/model-a", "api_base": A.base, "api_key_env": "FAKE_KEY",
               "prompt_cache": {{"auto_inject": True}}}},
        "b": {{"model": "openai/model-b", "api_base": B.base, "api_key_env": "FAKE_KEY"}},
    }},
    "tiers": {{"default": {{"router": "random", "threshold": 0.0, "strong": "a", "weak": "b"}}}},
}}))

import routellm.openai_server as server
server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
from fastapi.testclient import TestClient

TOOLS = [{{"type": "function", "function": {{"name": "f", "parameters": {{"type": "object"}}}}}}]
SYSTEM = [{{"role": "system", "content": "stable prefix"}}, {{"role": "user", "content": "hi"}}]

with TestClient(server.app) as client:
    server.CONTROLLER.cache.config.enabled = False
    server.CONTROLLER.resilience.config.max_retries = 0
"""


def _run(tmp_path, body):
    indented = "\n".join("    " + line for line in body.strip("\n").splitlines())
    script = _PREAMBLE.format(config=str(tmp_path / "config.json")) + indented + "\n"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": ".",
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "FAKE_KEY": "sk-fake",
        },
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.slow
def test_server_injects_on_the_opted_in_leaf_stream_and_not(tmp_path):
    out = _run(
        tmp_path,
        """
seen = []
for stream in (False, True):
    r = client.post("/v1/chat/completions", json={"model": "default", "messages": SYSTEM, "stream": stream})
    assert r.status_code == 200, r.text
    seen.append(A.hits[-1][2])
r = client.post("/v1/chat/completions", json={
    "model": "default", "messages": [{"role": "user", "content": "hi"}], "tools": TOOLS})
seen.append(A.hits[-1][2])
print(json.dumps({"seen": seen}))
""",
    )
    marked = [{"type": "text", "text": "stable prefix", "cache_control": CC}]
    plain, streamed, tools = out["seen"]
    assert plain["messages"][0] == {"role": "system", "content": marked}
    assert streamed["messages"][0] == {"role": "system", "content": marked}
    assert plain["messages"][1] == {"role": "user", "content": "hi"}
    assert tools["tools"][0]["cache_control"] == CC and _markers(tools) == 1


@pytest.mark.slow
def test_server_fallback_to_a_leaf_without_the_option_is_sent_unmodified(tmp_path):
    out = _run(
        tmp_path,
        """
A.mode = "500"
r = client.post("/v1/chat/completions", json={"model": "default", "messages": SYSTEM})
print(json.dumps({"status": r.status_code, "a": [h[2] for h in A.hits], "b": [h[2] for h in B.hits]}))
""",
    )
    assert out["status"] == 200
    assert out["a"] and all(_markers(body) == 1 for body in out["a"])
    assert out["b"] and out["b"][-1]["messages"] == [
        {"role": "system", "content": "stable prefix"},
        {"role": "user", "content": "hi"},
    ]


@pytest.mark.slow
def test_server_keeps_a_caller_marker_and_adds_none(tmp_path):
    out = _run(
        tmp_path,
        """
messages = [{"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral"}}]}]
r = client.post("/v1/chat/completions", json={"model": "default", "messages": messages})
print(json.dumps({"status": r.status_code, "sent": messages, "seen": A.hits[-1][2]["messages"]}))
""",
    )
    assert out["status"] == 200 and out["seen"] == out["sent"]


# -- cache token counts: audit, stream end, trace -----------------------------------------


def test_audit_event_carries_cache_tokens_from_the_response():
    from routellm.audit import Auditor, AuditRecord

    events = []
    auditor = Auditor(SimpleNamespace(emit=events.append), b"k" * 32, enforce=True)
    record = AuditRecord(request_id="r", route="chat")
    usage = SimpleNamespace(
        prompt_tokens=10, completion_tokens=2, prompt_tokens_details={"cached_tokens": 7}
    )
    auditor.emit(record, "served", res=SimpleNamespace(usage=usage, _hidden_params={}))
    auditor.emit(record, "served", res=SimpleNamespace(usage=None, _hidden_params={}))
    auditor.emit(
        record, "served", tokens_in=1, tokens_out=1, cache_read_tokens=4, cache_write_tokens=5
    )
    got = [(e["tokens_in"], e["cache_read_tokens"], e["cache_write_tokens"]) for e in events]
    assert got == [(10, 7, None), (None, None, None), (1, 4, 5)]


def test_stream_end_passes_cache_tokens_to_every_callback():
    import asyncio

    from routellm.cost import Ledger, stream_charger
    from routellm.metrics import observe_stream_end
    from routellm.stream_guard import StreamGuard

    received = []

    def then(outcome, reason, tokens_in, tokens_out, **fields):
        received.append((outcome, tokens_in, fields))

    host = SimpleNamespace(endpoints=None, _catalog_records=None, default_model_pair=None)
    res = SimpleNamespace(_hidden_params={})
    done = observe_stream_end(stream_charger(host, res, None, then, ledger=Ledger()))
    guard = StreamGuard(SimpleNamespace(), "rid", done)
    guard.saw(SimpleNamespace(usage=None))
    guard.saw(
        SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=9,
                completion_tokens=1,
                cache_read_input_tokens=6,
                cache_creation_input_tokens=2,
            )
        )
    )
    guard.ok()
    asyncio.run(guard.finish())
    ((outcome, tokens_in, fields),) = received
    assert (outcome, tokens_in) == ("served", 9)
    assert (fields["cache_read_tokens"], fields["cache_write_tokens"]) == (6, 2)
    assert "cost_usd" in fields


def test_trace_record_carries_cache_tokens(tmp_path):
    from routellm.quality import FineTuneConfig, QualityManager

    qm = QualityManager(fine_tune_config=FineTuneConfig(enabled=True, trace_dir=str(tmp_path)))
    response = {
        "choices": [{"message": {"content": "hi"}}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 7, "cache_write_tokens": 3},
        },
    }
    qm.record_trace("p", "a", response)
    qm.record_trace("p", "a", {"choices": [{"message": {"content": "hi"}}]})
    traces = [json.loads(f.read_text()) for f in tmp_path.glob("*.json")]
    blocks = {
        (t["routellm"]["cache_read_tokens"], t["routellm"]["cache_write_tokens"]) for t in traces
    }
    assert blocks == {(7, 3), (None, None)}


# -- markers across content rewrites -------------------------------------------------------


def test_transcription_keeps_the_marker_of_the_audio_part():
    from routellm.transcription import _replace

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "listen"},
                {
                    "type": "input_audio",
                    "input_audio": {"data": "AA", "format": "wav"},
                    "cache_control": CC,
                },
            ],
        }
    ]
    out = _replace(messages, {(0, 1): "the transcript"})
    assert out[0]["content"][1] == {"type": "text", "text": "the transcript", "cache_control": CC}
    plain = _replace([{"role": "user", "content": [{"type": "input_audio"}]}], {(0, 0): "t"})
    assert plain[0]["content"] == [{"type": "text", "text": "t"}]


def test_video_preprocessing_moves_the_marker_to_the_last_replacement_part():
    from routellm.video import _replace

    rendered = [
        {"type": "text", "text": "scene 1"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
    ]
    messages = [
        {
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": "v"}, "cache_control": CC}],
        }
    ]
    out = _replace(messages, {(0, 0): rendered})
    assert out[0]["content"] == [rendered[0], {**rendered[1], "cache_control": CC}]
    assert "cache_control" not in rendered[1]
