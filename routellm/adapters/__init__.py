"""Dialect adapters: other LLM APIs in front of `/v1/chat/completions` and `/v1/embeddings`.

Each module of this package holds one dialect: an `Adapter` subclass
decorated with `@register`. `mount_adapters` imports them all and serves
their routes, so a new dialect is one new module and no edit elsewhere.
See `docs/adapters.md`.
"""

from routellm.adapters.base import (
    CHAT,
    EMBEDDINGS,
    Adapter,
    AdapterRefusal,
    Call,
    Reply,
    Route,
    bearer,
    refuse,
    refuse_unknown,
    top_k_value,
)
from routellm.adapters.registry import adapters, discover, mount_adapters, register
from routellm.adapters.stream import stream_events
from routellm.chat_request import ChatCompletionRequest
from routellm.embedding_call import EmbeddingRequest, NativeParams

__all__ = [
    "CHAT",
    "EMBEDDINGS",
    "Adapter",
    "AdapterRefusal",
    "Call",
    "ChatCompletionRequest",
    "EmbeddingRequest",
    "NativeParams",
    "Reply",
    "Route",
    "adapters",
    "bearer",
    "discover",
    "mount_adapters",
    "refuse",
    "refuse_unknown",
    "register",
    "stream_events",
    "top_k_value",
]
