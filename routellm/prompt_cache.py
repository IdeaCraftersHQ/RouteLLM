"""Provider prompt caching: find a caller's cache markers, add one when asked.

A `cache_control` marker (`{"type": "ephemeral"}`) on a system part, a
content part, a tool call, a tool message or a tool tells a provider that
caches explicitly to cache the prompt up to and including that block. The
server forwards a caller's markers as they are; litellm then forwards,
translates or drops them per provider (docs/prompt-caching.md).

An endpoint with `prompt_cache: {auto_inject: true}` gets one marker added
to a call that carries none, at the end of the stable prefix:

- the last block of the leading run of system messages (a string system
  prompt becomes one marked text part);
- else, with no system prompt, the last tool definition;
- else nothing.

It is added per attempt, where the controller calls each leaf a routed
request tries, after the leaf is chosen and after the request transforms
ran, so a fallback to an endpoint without the option goes out unmodified
(shadow and compare calls get none). It is never added when:

- the request's class has the `redact` treatment: placeholders differ from
  one request to the next, so the prefix is not stable;
- the caller marked anything itself: its caching strategy is kept as sent;
- the provider family does not take explicit markers (OpenAI itself strips
  them, Gemini turns them into context-cache API calls, Ollama drops them).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import litellm

from routellm.transform import context_for

__all__ = ["auto_inject", "carries_marker", "takes_markers", "with_marker"]

MARKER = "cache_control"
EPHEMERAL = {"type": "ephemeral"}

#: Providers whose litellm code forwards or translates a marker to an
#: explicit cache of the provider's own.
_EXPLICIT = frozenset({"anthropic", "bedrock", "openrouter"})


def _has(obj: Any) -> bool:
    return isinstance(obj, Mapping) and obj.get(MARKER) is not None


def carries_marker(kwargs: Mapping[str, Any]) -> bool:
    """Whether any message, content part, tool call or tool of the call is marked."""
    messages = kwargs.get("messages")
    for message in messages if isinstance(messages, list) else ():
        if _has(message):
            return True
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if isinstance(content, list) and any(_has(part) for part in content):
            return True
        if any(_has(call) for call in message.get("tool_calls") or ()):
            return True
    return any(
        _has(tool) or (isinstance(tool, Mapping) and _has(tool.get("function")))
        for tool in kwargs.get("tools") or ()
    )


def takes_markers(model: str, api_base: str | None) -> bool:
    """Whether litellm hands this leaf's provider a marker it caches by.

    An `openai/` model counts only on a base that is not OpenAI's own: a
    compatible server or gateway receives the marker verbatim, OpenAI's
    API has it stripped.
    """
    try:
        _, provider, _, _ = litellm.get_llm_provider(model=model, api_base=api_base)
    except Exception:
        return False
    if provider in _EXPLICIT:
        return True
    if provider != "openai" or not api_base:
        return False
    host = (urlsplit(api_base).hostname or "").lower()
    return not (host == "openai.com" or host.endswith(".openai.com"))


def _marked_system(message: dict) -> dict | None:
    content = message.get("content")
    if isinstance(content, str) and content:
        return {**message, "content": [{"type": "text", "text": content, MARKER: dict(EPHEMERAL)}]}
    if isinstance(content, list) and content and isinstance(content[-1], dict):
        return {**message, "content": [*content[:-1], {**content[-1], MARKER: dict(EPHEMERAL)}]}
    return None


def with_marker(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `kwargs` with one marker at the end of its stable prefix.

    `kwargs` itself is returned when there is nowhere to put one.
    """
    messages = kwargs.get("messages")
    if isinstance(messages, list):
        last = None
        for index, message in enumerate(messages):
            if not (isinstance(message, Mapping) and message.get("role") == "system"):
                break
            last = index
        if last is not None:
            marked = _marked_system(messages[last])
            if marked is not None:
                out = [*messages]
                out[last] = marked
                return {**kwargs, "messages": out}
    tools = kwargs.get("tools")
    if isinstance(tools, list) and tools and isinstance(tools[-1], dict):
        tail = {**copy.deepcopy(tools[-1]), MARKER: dict(EPHEMERAL)}
        return {**kwargs, "tools": [*tools[:-1], tail]}
    return kwargs


def auto_inject(host, kwargs: dict, endpoint: str, model: str, api_base: str | None, reqs) -> dict:
    """The kwargs of one upstream call, with a marker added when its endpoint asks.

    `host` is the controller; `endpoint` the routed name, `model` and
    `api_base` what the call goes to after load balancing, `reqs` the
    request's requirements (its effective data class).
    """
    if not host.endpoints.resolve(endpoint).prompt_cache.auto_inject:
        return kwargs
    if context_for(host, reqs, None).treatment == "redact":
        return kwargs
    if carries_marker(kwargs) or not takes_markers(model, api_base):
        return kwargs
    return with_marker(kwargs)
