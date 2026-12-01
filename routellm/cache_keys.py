"""Digests the response cache keys entries on: namespace, conversation, context."""

import hashlib
import json
from typing import Any


def cache_namespace(principal: str | None, data_class: str | None) -> str:
    """Digest naming whose entries a request may read and write.

    An entry is visible only inside the namespace it was stored under:
    one caller, one data class. The digest, not the names, reaches the
    cache database, so a shared or inspectable store does not list
    callers or classes. Components are encoded unambiguously and `None`
    differs from an empty name.

    Parameters
    ----------
    principal : str, optional
        The authenticated caller's name; None when auth is off.
    data_class : str, optional
        The request's effective data class; None when none applies.

    Returns
    -------
    str
        SHA256 hex digest; "" for no principal and no class, the namespace
        of an unauthenticated, unclassified setup.
    """
    if principal is None and data_class is None:
        return ""
    canonical = json.dumps([principal, data_class], separators=(",", ":"))
    return hashlib.sha256(b"routellm-cache-ns\0" + canonical.encode()).hexdigest()


def conversation_key(messages: Any) -> str:
    """Digest of a whole conversation, for use in a cache key.

    Covers every message: role, text, content parts (images included,
    by value), tool calls and tool results. Two conversations that merely
    end in the same message get different digests.

    Parameters
    ----------
    messages : Any
        The request's `messages`, a list of dicts or a bare string.

    Returns
    -------
    str
        SHA256 hex digest of the canonical JSON form.
    """
    canonical = json.dumps(messages, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _blank_text(content: Any) -> Any:
    """`content` with the text of its text parts emptied, structure kept."""
    if isinstance(content, str):
        return ""
    if isinstance(content, list):
        return [
            {**part, "text": ""} if isinstance(part, dict) and part.get("type") == "text" else part
            for part in content
        ]
    return content


def context_key(messages: Any) -> str:
    """Digest of everything in a conversation except its last turn's text.

    The semantic cache compares the final user turn by embedding, so that
    is the one thing allowed to differ between a request and the entry it
    reuses. Everything else must match exactly: earlier messages, the
    system prompt, and the last turn's role, tool calls and non-text
    parts (images included, by value).

    Parameters
    ----------
    messages : Any
        The request's `messages`, a list of dicts or a bare string.

    Returns
    -------
    str
        SHA256 hex digest of the canonical JSON form.
    """
    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, dict):
            last = {**last, "content": _blank_text(last.get("content"))}
        scope: Any = [*messages[:-1], last]
    else:
        scope = _blank_text(messages)
    return conversation_key(scope)
