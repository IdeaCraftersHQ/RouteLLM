"""What the cassette tests share: the recorded model and wire helpers.

The cassettes under `cassettes/test_cassette_*/` were recorded from a
local Ollama server (no credentials) serving `MODEL`. The tests assert
structure -- that the gateway carries what the upstream really sent --
never the model's wording.
"""

import json

#: The model the cassettes were recorded from; part of every match key.
MODEL = "qwen3:4b-instruct-2507-q4_K_M"

#: Deterministic where the server honours it; small, so recordings stay short.
SAMPLING = {"temperature": 0, "seed": 7}

WEATHER_TOOL = {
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
WEATHER_ASK = "What is the weather in Paris? Use the tool."


def openai_ep(url: str, model: str = MODEL, **extra) -> dict:
    """An OpenAI-compatible endpoint on the proxy (`ep_extra` of `_run`)."""
    return {"model": f"openai/{model}", "api_base": url + "/v1", **extra}


def sse_data(lines: list[str]) -> list[dict]:
    """The JSON `data:` payloads of an SSE body, `[DONE]` left out."""
    out = []
    for line in lines:
        if line.startswith("data:"):
            data = line[5:].strip()
            if data and data != "[DONE]":
                out.append(json.loads(data))
    return out


def stream_usage(chunks: list[dict]) -> dict | None:
    """The usage of the last chunk that carried one."""
    usage = None
    for chunk in chunks:
        usage = chunk.get("usage") or usage
    return usage


def tool_calls(message: dict) -> list[tuple]:
    """`(id, name, arguments)` of a chat message's tool calls, arguments parsed."""
    return [
        (c.get("id"), c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in message.get("tool_calls") or []
    ]


def streamed_tool_calls(chunks: list[dict]) -> list[tuple]:
    """Tool calls assembled from chat-completion stream deltas, by index."""
    calls: dict[int, dict] = {}
    for chunk in chunks:
        for choice in chunk.get("choices") or []:
            for delta in (choice.get("delta") or {}).get("tool_calls") or []:
                call = calls.setdefault(delta.get("index", 0), {"id": None, "name": "", "args": ""})
                call["id"] = delta.get("id") or call["id"]
                fn = delta.get("function") or {}
                call["name"] += fn.get("name") or ""
                call["args"] += fn.get("arguments") or ""
    return [(c["id"], c["name"], json.loads(c["args"])) for _, c in sorted(calls.items())]


def finish_reasons(chunks: list[dict]) -> list[str]:
    return [
        choice["finish_reason"]
        for chunk in chunks
        for choice in chunk.get("choices") or []
        if choice.get("finish_reason")
    ]
