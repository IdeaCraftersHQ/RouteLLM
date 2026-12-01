"""A streamed completion that is only handed out once it has started.

litellm opens a stream lazily enough that a leaf can accept the call and
still fail on the first read. Routing has to learn that before it commits
to the leaf, because a sibling can only take over while nothing has been
sent to the client. `RoutedStream.open` therefore reads the first chunk
up front; a failure there is an ordinary leaf failure, and a stream that
survives it is replayed from that chunk.

After the first chunk the leaf is committed. A failure then reaches the
consumer as the exception it was, and the server turns it into an error
event; the sibling is never called.

`open_within` adds the time-to-first-token cutoff: the stream is opened
and read up to its first content-bearing chunk (`carries_content`),
holding back any role-only or empty chunk before it, and the whole of
that is bounded. Expiry closes the upstream and raises
`FirstTokenTimeout`, an ordinary failure before the first chunk.

The gateway asks the upstream for usage on every streamed call. With
`hide_usage` (a consumer that did not ask) the usage-only chunk is not
handed out and no chunk carries a `usage` field; the end hooks still read
every chunk as it came. Either way the last reported usage is kept in
`_hidden_params["routellm_usage"]` (None until one arrives), which the
stream's bookkeeping (`StreamGuard`) reads in place of the chunks.

Asked for usage, LiteLLM ends a stream with a usage chunk even when the
provider reported none, holding its own count of the text. That count is
not a report: the end hooks never see that chunk and it is not kept as
the stream's usage, so such a stream is priced as unknown, as one that
reported nothing. A consumer that asked still reads the chunk, as
LiteLLM yields it.

`assemble_stream` rebuilds a finished stream's answer for its trace.
"""

import asyncio
import copy
import inspect
import logging
import weakref
from collections.abc import Awaitable, Callable
from typing import Any

from litellm import CustomStreamWrapper, stream_chunk_builder

from routellm.failures import FirstTokenTimeout

logger = logging.getLogger(__name__)


async def _close_upstream(*targets) -> None:
    """Close each distinct target that has a way to be closed.

    Prefers `aclose`, falls back to `close`; either may be sync or
    async. A failure to close is logged and swallowed: it must never
    replace the error that made closing necessary.
    """
    seen: list = []
    for target in targets:
        if target is None or any(target is s for s in seen):
            continue
        seen.append(target)
        closer = getattr(target, "aclose", None) or getattr(target, "close", None)
        if closer is None:
            continue
        try:
            result = closer()
            if inspect.isawaitable(result):
                await result
        except Exception as e:
            logger.warning(f"Closing the upstream stream failed: {e!s}")


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


#: Delta fields whose presence makes a chunk worth forwarding.
_CONTENT_FIELDS = ("content", "reasoning_content", "tool_calls", "function_call", "audio")


def _without_usage(chunk: Any) -> Any:
    """A copy of `chunk` with no `usage` field; the chunk itself is left as it came."""
    if isinstance(chunk, dict):
        return {k: v for k, v in chunk.items() if k != "usage"}
    out = copy.copy(chunk)
    try:
        del out.usage
    except AttributeError:
        out.usage = None
    return out


def carries_content(chunk: Any) -> bool:
    """Whether `chunk` carries anything of the answer.

    A role-only delta (`{"role": "assistant", "content": ""}`, which
    LiteLLM passes on as the first chunk of an OpenAI-compatible stream)
    and a chunk with no choices carry nothing. Text, reasoning text, a
    tool call or a finish reason does. A chunk of an unknown shape (no
    `choices` at all) counts as content, so nothing is held back that
    cannot be read.
    """
    choices = _field(chunk, "choices")
    if choices is None:
        return True
    for choice in choices:
        if _field(choice, "finish_reason"):
            return True
        delta = _field(choice, "delta")
        if delta is not None and any(_field(delta, f) for f in _CONTENT_FIELDS):
            return True
    return False


async def open_within(
    opening: Callable[[], Awaitable["RoutedStream"]], endpoint: str, cutoff_ms: int | None
) -> "RoutedStream":
    """Run `opening()` under a time-to-first-token cutoff.

    `opening` sends the request and returns the primed stream
    (`RoutedStream.open` with `until_content`). None for `cutoff_ms`
    runs it unbounded. On expiry the cancellation reaches `open`, which
    closes the upstream, and `FirstTokenTimeout` is raised in place of
    the bare `TimeoutError`; a timeout from anywhere else passes as is.
    """
    if cutoff_ms is None:
        return await opening()
    cutoff = asyncio.timeout(cutoff_ms / 1000)
    try:
        async with cutoff:
            return await opening()
    except TimeoutError:
        if cutoff.expired():
            raise FirstTokenTimeout(endpoint, cutoff_ms) from None
        raise


class RoutedStream:
    """An async iterator of chunks that reports once when it ends.

    `_hidden_params` mirrors what a non-streamed response carries, so
    the path attached to a stream is read the same way.

    Parameters
    ----------
    first : Any
        The chunk already read from `source`.
    source : AsyncIterator
        The upstream iterator, positioned after `first`.
    on_end : callable, optional
        Called once with `(chunks, error)` when the stream is exhausted
        (`error` None) or fails (`error` the exception). Never called for
        a consumer that stops early.
    stream : Any, optional
        The object `source` was taken from, when it is a different object
        and has its own way to be closed (a provider stream whose
        iterator is a generator, say). Closed along with `source`.
    restore : StreamRestore, optional
        Restores each chunk on its way out (a request transform's
        inverse). `on_end` still gets the chunks as the upstream sent
        them, the transformed form, so a trace never holds the restored
        text; only what the consumer reads is restored.
    hide_usage : bool, optional
        The consumer did not ask for usage: a chunk that carries usage and
        nothing of the answer is not handed out and any other loses its
        `usage` field. `on_end` still gets every chunk as the upstream
        sent it.

    The upstream is closed however the stream ends: exhausted, failed,
    or abandoned by `aclose()`.
    """

    def __init__(
        self,
        first,
        source,
        on_end: Callable[[list, Exception | None], Any] | None = None,
        stream=None,
        restore=None,
        hide_usage: bool = False,
    ):
        self._pending = [first]
        self._hide_usage = hide_usage
        self._exhausted = False
        self._restore = restore
        self._out: list = []
        self._drained = False
        self._chunks: list = []
        self._source = source
        self._stream = stream
        self._closed = False
        self._on_end = on_end
        self._also: list[Callable[[list, Exception | None], Any]] = []
        self._on_close: list[Callable[[], Any]] = []
        self._ended = False
        # The last usage the upstream reported, whatever the consumer reads.
        self._hidden_params: dict[str, Any] = {"routellm_usage": None}
        # The upstream's response headers, as litellm records them on its
        # own stream, so a header read off a stream reads the same way.
        upstream = getattr(stream, "_hidden_params", None)
        if isinstance(upstream, dict) and "additional_headers" in upstream:
            self._hidden_params["additional_headers"] = upstream["additional_headers"]

    @classmethod
    async def open(
        cls,
        stream,
        on_end=None,
        restore=None,
        until_content: bool = False,
        hide_usage: bool = False,
    ) -> "RoutedStream":
        """Read the first chunk of `stream` and return the primed stream.

        Raises whatever the first read raises, and `RuntimeError` for a
        stream that ends without a single chunk, so the caller can treat
        both as the leaf failing. In every one of those cases, a
        cancellation (a timeout around this call) included, the upstream
        is closed before the exception leaves.

        With `until_content`, reading goes on past chunks that carry
        nothing (`carries_content`) to the first that does; the ones
        before it are replayed ahead of it, and a failure among them is
        a failure before the first chunk. A stream that ends after a
        chunk or more and before any content is returned as it is.
        """
        source = stream.__aiter__()
        read: list = []
        exhausted = False
        try:
            while True:
                try:
                    read.append(await source.__anext__())
                except StopAsyncIteration:
                    if not read:
                        raise
                    exhausted = True
                    break
                if not until_content or carries_content(read[-1]):
                    break
        except StopAsyncIteration:
            await _close_upstream(source, stream)
            raise RuntimeError("upstream stream ended before its first chunk") from None
        except BaseException:
            # Not redundant. A litellm stream over httpx also drops its
            # connection when this read is cancelled (a cutoff expiring),
            # but that is the transport's behaviour, not a contract: a
            # stream that is not an httpx response (another provider
            # SDK, a custom handler) releases nothing on cancellation,
            # and only this close frees the upstream.
            await _close_upstream(source, stream)
            raise
        primed = cls(read[0], source, on_end, stream=stream, restore=restore, hide_usage=hide_usage)
        primed._pending = read
        primed._exhausted = exhausted
        return primed

    def __aiter__(self):
        return self

    async def __anext__(self):
        while True:
            if self._out:
                return self._out.pop(0)
            try:
                if self._drained:
                    raise StopAsyncIteration
                if self._pending:
                    chunk = self._pending.pop(0)
                elif self._exhausted:
                    raise StopAsyncIteration
                else:
                    chunk = await self._source.__anext__()
            except StopAsyncIteration:
                if self._restore is not None and not self._drained:
                    # Text still held back goes out before the end.
                    self._drained = True
                    self._out = self._restore.finish()
                    continue
                self._finish(None)
                await self.aclose()
                raise
            except Exception as e:
                self._finish(e)
                await self.aclose()
                raise
            usage = _field(chunk, "usage")
            content = carries_content(chunk) if usage else True
            counted = not content and self._counted()
            if not counted:
                self._chunks.append(chunk)
                if usage:
                    self._hidden_params["routellm_usage"] = usage
            if self._hide_usage and usage:
                if not content:
                    continue
                chunk = _without_usage(chunk)
            if self._restore is None:
                return chunk
            try:
                # A copy: `_chunks` is what the trace records, and it must
                # keep the form the upstream sent.
                self._out = self._restore.feed(copy.deepcopy(chunk))
            except Exception as e:
                self._finish(e)
                await self.aclose()
                raise

    def _counted(self) -> bool:
        """Whether LiteLLM counted the usage it hands out, the provider having reported none.

        LiteLLM keeps the chunks it built from the provider's stream
        (`chunks`); a provider that reported usage left it on one of them.
        A stream that is not LiteLLM's is taken at its word.
        """
        if not isinstance(self._stream, CustomStreamWrapper):
            return False
        return not any(_field(chunk, "usage") for chunk in self._stream.chunks)

    def also_on_end(self, hook: Callable[[list, Exception | None], Any]) -> None:
        """Call `hook(chunks, error)` as well when the stream ends, after `on_end`."""
        self._also.append(hook)

    def also_on_close(self, hook: Callable[[], Any]) -> None:
        """Call `hook()` once the stream is closed, however it ends.

        Unlike `also_on_end` this runs for a consumer that stops early
        too (`aclose()`, which a client going away triggers), and for a
        stream collected without being closed.
        """
        self._on_close.append(hook)
        weakref.finalize(self, hook)

    def _finish(self, error: Exception | None) -> None:
        if self._ended:
            return
        self._ended = True
        for hook in (self._on_end, *self._also):
            if hook is None:
                continue
            try:
                hook(self._chunks, error)
            except Exception as e:
                logger.error(f"Stream end hook failed: {e!s}")

    async def aclose(self) -> None:
        """Close the upstream stream, once, if it has a way to be closed."""
        if self._closed:
            return
        self._closed = True
        try:
            await _close_upstream(self._source, self._stream)
        finally:
            for hook in self._on_close:
                try:
                    hook()
                except Exception as e:
                    logger.error(f"Stream close hook failed: {e!s}")


class _Unpriced:
    """The part of LiteLLM's call logger `stream_chunk_builder` reads.

    Given one, the builder takes the provider from it instead of looking
    the answer's model name up (a bare name such as `model-a` misses, and
    LiteLLM prints a banner on the miss), and it prices nothing: cost
    comes from `routellm.cost`, never from the rebuilt answer.
    """

    def __init__(self, provider: str | None) -> None:
        self.model_call_details = {"custom_llm_provider": provider}

    def response_cost_calculator(self, **_: Any) -> None:
        return None


def assemble_stream(chunks: list, messages: Any = None) -> Any:
    """Rebuild a finished stream's answer from its chunks.

    Parameters
    ----------
    chunks : list
        Every chunk the stream yielded, in order.
    messages : Any, optional
        The request's messages, for the prompt count of a stream that
        reported no usage.

    Returns
    -------
    ModelResponse or None
        What `litellm.stream_chunk_builder` builds; None for no chunks.
        Its usage is the stream's own report. A stream that reported none
        (an upstream that ignores `stream_options`) gets LiteLLM's count
        of the prompt and the answer text instead: LiteLLM stamps a zero
        usage on such a stream's chunks, which the builder would take for
        a report, so it is handed the chunks as plain dicts, without that
        stamp. The count is never priced: cost comes from the report
        alone (`routellm.cost.last_usage`).
    """
    provider = None
    for chunk in reversed(chunks):
        hidden = chunk.get("_hidden_params") if isinstance(chunk, dict) else None
        hidden = getattr(chunk, "_hidden_params", hidden)
        if isinstance(hidden, dict) and hidden.get("custom_llm_provider"):
            provider = hidden["custom_llm_provider"]
            break
    if not any(_field(chunk, "usage") for chunk in chunks):
        chunks = [_plain(chunk) for chunk in chunks]
    return stream_chunk_builder(chunks, messages=messages, logging_obj=_Unpriced(provider))


def _plain(chunk: Any) -> Any:
    """`chunk` as a dict, the form whose usage the builder counts itself."""
    dump = getattr(chunk, "model_dump", None)
    return dump() if dump is not None else chunk
