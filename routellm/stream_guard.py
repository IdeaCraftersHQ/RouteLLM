"""Bookkeeping every streamed response shares, whatever its wire format.

A stream that fails after its first chunk has already sent a 200, and a
caller that goes away cancels the generator mid-stream. Either way the
upstream must be closed and the audit trail told how the stream ended.
`StreamGuard` holds that, so the SSE framing of `/v1/chat/completions`
and the framing of a dialect adapter cannot drift apart.
"""

import logging
from collections.abc import AsyncIterator, Callable
from typing import Any, NamedTuple

from routellm.usage_estimate import chunk_text

__all__ = ["StreamFrame", "StreamGuard"]


class StreamFrame(NamedTuple):
    """A framed stream: the bytes (or text) to send, and how to label them."""

    content: AsyncIterator[Any]
    media_type: str
    headers: dict[str, str]


class StreamGuard:
    """Tracks one stream's outcome and closes its upstream exactly once.

    Usage: call `saw` per chunk, `ok` when the stream ended cleanly,
    `failed` on an exception, and `await finish()` in a `finally`.
    `done(outcome, reason, tokens_in, tokens_out, usage=usage)`, when
    given, is called once from `finish`: `served`, or `failed` for an
    upstream error or a caller that went away; `usage` is the last usage
    a chunk carried (None when none did), for
    `routellm.cost.stream_charger` to price and break down. A
    `RoutedStream` keeps the usage its upstream reported in
    `_hidden_params["routellm_usage"]`, and that is what counts: it
    holds usage withheld from a consumer that did not ask, and never
    LiteLLM's own count for an upstream that reported none. The text of
    the chunks seen goes to `_hidden_params["routellm_output_text"]`
    beside it, for an estimate when no usage came.
    """

    def __init__(self, response: Any, request_id: str, done: Callable[..., None] | None = None):
        self.response = response
        self.request_id = request_id
        self.done = done
        self.outcome, self.reason, self.usage = "failed", "client_disconnect", None
        self.text: list[str] = []

    def saw(self, chunk: Any) -> None:
        self.usage = getattr(chunk, "usage", None) or self.usage
        if piece := chunk_text(chunk):
            self.text.append(piece)

    def ok(self) -> None:
        self.outcome, self.reason = "served", None

    def failed(self, exc: Exception) -> None:
        """Record a failure. The exception can name the upstream and echo its
        text, so it is logged here under the request id and never sent."""
        self.outcome, self.reason = "failed", "stream_error"
        logging.getLogger(__name__).error(
            f"Stream failed after its first chunk (request id {self.request_id}): "
            f"{type(exc).__name__}: {exc!s}"
        )

    async def finish(self) -> None:
        # A client that disconnects cancels the generator mid-stream;
        # without this the upstream connection (and the provider's
        # generation) would run on until garbage collection.
        try:
            closer = getattr(self.response, "aclose", None)
            if closer is not None:
                await closer()
        finally:
            if self.done is not None:
                usage = self.usage
                hidden = getattr(self.response, "_hidden_params", None)
                if isinstance(hidden, dict):
                    hidden["routellm_output_text"] = "".join(self.text)
                    if "routellm_usage" in hidden:
                        usage = hidden["routellm_usage"]
                self.done(
                    self.outcome,
                    self.reason,
                    getattr(usage, "prompt_tokens", None),
                    getattr(usage, "completion_tokens", None),
                    usage=usage,
                )
