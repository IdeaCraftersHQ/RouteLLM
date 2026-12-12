"""What one request needs, read off the request itself.

No router runs, no network is touched, and nothing here is inferred
from the model name: `derive` looks at the messages and the kwargs the
client actually sent, and returns a small frozen record the tier walk
checks against each side's `Capabilities`.

Five facts are read and nothing else::

    vision              an image part in some message's content
    audio               an audio part (`input_audio`, `audio_url`)
    tools               a non-empty `tools` or `functions`
    structured_output   a `response_format` of json_schema/json_object
    context_needed      the prompt's token count plus the output cap

`stream`, `n`, `temperature`, `seed`, `user` and the rest never affect
requirements, which is asserted by a test rather than only stated here.
"""

import base64
import binascii
import logging
import struct
from dataclasses import dataclass, field
from typing import Any

import litellm

from routellm.traffic import output_cap
from routellm.video import is_video_part

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_AUDIO_TOKENS_PER_SECOND",
    "Requirements",
    "audio_seconds",
    "derive",
    "prompt_text",
]

#: Content part types that mean the request carries an image.
_IMAGE_PART_TYPES = frozenset({"image_url", "input_image"})

#: Content part types that mean the request carries audio input.
_AUDIO_PART_TYPES = frozenset({"input_audio", "audio_url"})

#: `response_format` types that mean the request wants a schema.
_STRUCTURED_TYPES = frozenset({"json_schema", "json_object"})

#: Characters per token in the fallback count. Crude on purpose: it
#: only has to be good enough to compare against a context window.
_CHARS_PER_TOKEN = 4

#: Advisory tokens charged per second of audio when the config does not
#: set `audio_tokens_per_second`. Providers differ (published figures run
#: from about 10 to 32 per second), so this sits at the high end: the
#: estimate exists to keep a long clip from slipping past a context
#: window, and over-counting is the safe error.
DEFAULT_AUDIO_TOKENS_PER_SECOND = 32.0

#: Bytes per second assumed for audio that is not a readable WAV, keyed
#: by `input_audio.format`. Deliberately LOW bitrates: a lower rate means
#: more seconds from the same bytes, so the estimate errs long. Anything
#: not listed gets `_DEFAULT_BYTES_PER_SECOND`.
_BYTES_PER_SECOND = {
    "mp3": 4000,  # 32 kbit/s
    "aac": 4000,
    "m4a": 4000,
    "ogg": 3000,  # 24 kbit/s
    "opus": 3000,
    "webm": 3000,
    "flac": 8000,  # lossless, roughly 64 kbit/s at the quietest
    "wav": 16000,  # headerless/broken WAV: 8 kHz 16-bit mono PCM
    "pcm": 16000,
}
_DEFAULT_BYTES_PER_SECOND = 4000

#: How much of a clip is decoded to read a WAV header. Headers sit in
#: the first few dozen bytes; the rest is sized from the base64 length.
_WAV_HEAD_CHARS = 4096

#: Whether the token-counter fallback has already been logged. One
#: DEBUG line per process is plenty; the fallback is not an error.
_warned_fallback = False


@dataclass(frozen=True)
class Requirements:
    """What one request needs of whatever endpoint answers it.

    Attributes
    ----------
    vision : bool
        Whether some message carries an image part.
    audio : bool
        Whether some message carries an audio part.
    video : bool
        Whether some message still carries a video part (mode `passthrough`).
    tools : bool
        Whether the request defines tools or functions.
    structured_output : bool
        Whether the request asks for a JSON schema or JSON object.
    context_needed : int, optional
        Estimated prompt tokens plus the output cap, or None when no
        count could be made. Advisory: it is compared against an
        endpoint's context window only when both numbers are known.
    data_class : str, optional
        The request's effective data class under a loaded policy, set
        by the controller once the class is final. A request that
        carries one is never empty: every candidate is then checked
        against the class's reach and jurisdiction. None (no policy)
        leaves the request exactly as it was.
    route_policy : str, optional
        The name of the routing policy policy routing selected, set with
        `data_class`. Tag lists and `require_policy_allow` gates read it.
    """

    vision: bool = False
    audio: bool = False
    video: bool = False
    tools: bool = False
    structured_output: bool = False
    context_needed: int | None = None
    data_class: str | None = None
    route_policy: str | None = None
    access: Any = field(default=None, hash=False)

    def is_empty(self) -> bool:
        """Return whether this request needs nothing in particular.

        Returns
        -------
        bool
            True when no capability is demanded and no context count
            was made. The tier walk short-circuits on this, which is
            what keeps a request that carries no images, no tools and
            no `response_format` on the existing code path by
            construction rather than by luck.
        """
        return (
            not self.vision
            and not self.audio
            and not self.video
            and not self.tools
            and not self.structured_output
            and self.context_needed is None
            and self.data_class is None
            and self.route_policy is None
            and self.access is None
        )


def derive(
    messages: Any,
    kwargs: dict[str, Any],
    model: str | None,
    audio_tokens_per_second: float = DEFAULT_AUDIO_TOKENS_PER_SECOND,
) -> Requirements:
    """Read a request's requirements off its messages and kwargs.

    Never raises: a hand-rolled client may send message content in
    shapes the OpenAI schema does not describe, and a routing decision
    is not the place to reject them.

    `functions` is read alongside `tools` even though
    `ChatCompletionRequest` declares no `functions` field, so a
    `functions` body never reaches the controller through the server.
    The controller is also a public API the SDK path calls directly,
    where `functions` does arrive. The asymmetry is deliberate: adding
    `functions` to the server model would start forwarding a deprecated
    parameter to providers that reject it.

    Parameters
    ----------
    messages : Any
        The request's messages, in any shape a client may send.
    kwargs : dict
        The request kwargs, read for `tools`, `functions`,
        `response_format` and the output cap (`max_completion_tokens`,
        else `max_tokens`).
    model : str, optional
        The REQUEST's model string, which is a tier name rather than a
        provider model. `litellm.token_counter` tolerates one it does
        not know, and the count only has to be good enough to compare
        against a context window.
    audio_tokens_per_second : float, optional
        Advisory cost charged per second of `input_audio`, which
        `litellm.token_counter` cannot count. Defaults to
        `DEFAULT_AUDIO_TOKENS_PER_SECOND`.

    Returns
    -------
    Requirements
        What the request needs.
    """
    return Requirements(
        vision=_has_part(messages, _IMAGE_PART_TYPES),
        audio=_has_part(messages, _AUDIO_PART_TYPES),
        video=_has_video(messages),
        tools=bool(kwargs.get("tools")) or bool(kwargs.get("functions")),
        structured_output=_wants_schema(kwargs.get("response_format")),
        context_needed=_context_needed(messages, kwargs, model, audio_tokens_per_second),
    )


def _has_part(messages: Any, part_types: frozenset[str]) -> bool:
    """Return whether any message content carries a part of these types.

    A string `content` can never set this, whatever it says. Every
    access is guarded: `content` may be a str, a list of dicts, or a
    list of things that are neither.
    """
    if not isinstance(messages, list):
        return False

    for message in messages:
        if not isinstance(message, dict):
            continue

        content = message.get("content")
        if not isinstance(content, list):
            continue

        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in part_types:
                return True

    return False


def _has_video(messages: Any) -> bool:
    """Return whether any message content carries a video part."""
    if not isinstance(messages, list):
        return False
    return any(
        is_video_part(part)
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    )


def _wants_schema(response_format: Any) -> bool:
    """Return whether a `response_format` asks for structured output."""
    if not isinstance(response_format, dict):
        return False
    return response_format.get("type") in _STRUCTURED_TYPES


def _context_needed(
    messages: Any,
    kwargs: dict[str, Any],
    model: str | None,
    audio_tokens_per_second: float,
) -> int | None:
    """Return the estimated tokens this request occupies.

    The prompt's count plus whatever the output cap reserves for the
    answer, since both have to fit inside the same window. The cap is
    read as traffic rules read it: `max_completion_tokens` when set,
    else `max_tokens`.
    """
    reserved = output_cap(kwargs) or 0
    try:
        reserved = int(reserved)
    except (TypeError, ValueError):
        reserved = 0

    audio = round(_audio_total_seconds(messages) * audio_tokens_per_second)
    return _count_tokens(messages, model) + audio + reserved


def _count_tokens(messages: Any, model: str | None) -> int:
    """Return the prompt's token count, falling back to chars over four."""
    global _warned_fallback

    try:
        return int(litellm.token_counter(model=model, messages=_without_audio(messages)))
    except Exception as exc:
        if not _warned_fallback:
            _warned_fallback = True
            logger.debug(
                "token_counter failed (%s); estimating context from "
                "characters over %d for the rest of this process",
                exc,
                _CHARS_PER_TOKEN,
            )
        return _rough_tokens(messages)


def _audio_total_seconds(messages: Any) -> float:
    """Return the summed estimated duration of every audio part."""
    if not isinstance(messages, list):
        return 0.0

    total = 0.0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in _AUDIO_PART_TYPES:
                total += audio_seconds(part)
    return total


def audio_seconds(part: dict[str, Any]) -> float:
    """Return the estimated duration of one audio part, in seconds.

    A WAV is read off its header (`byte rate` and the `data` chunk
    size). Any other format, or a WAV whose header cannot be read, is
    sized from the byte length at a conservative bitrate for the
    format. A part with no payload (an `audio_url`, which is not
    fetched here, or an empty `input_audio`) is 0: the estimate is
    advisory and cannot guess what it was not given.

    Parameters
    ----------
    part : dict
        An `input_audio` content part.

    Returns
    -------
    float
        Estimated seconds, never negative.
    """
    body = part.get("input_audio")
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, str) or not data:
        return 0.0

    fmt = body.get("format")
    fmt = fmt.lower() if isinstance(fmt, str) else ""

    size = max(len(data) * 3 // 4 - data[-2:].count("="), 0)
    if fmt in ("wav", "wave", "x-wav"):
        seconds = _wav_seconds(data, size)
        if seconds is not None:
            return seconds

    per_second = _BYTES_PER_SECOND.get(fmt, _DEFAULT_BYTES_PER_SECOND)
    return size / per_second


def _wav_seconds(data: str, size: int) -> float | None:
    """Return a WAV's duration from its header, or None when unreadable."""
    head_chars = min(len(data), _WAV_HEAD_CHARS) // 4 * 4
    try:
        head = base64.b64decode(data[:head_chars])
    except (binascii.Error, ValueError):
        return None

    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None

    byte_rate = None
    pos = 12
    while pos + 8 <= len(head):
        chunk = head[pos : pos + 4]
        (length,) = struct.unpack_from("<I", head, pos + 4)
        body = pos + 8
        if chunk == b"fmt " and body + 12 <= len(head):
            (byte_rate,) = struct.unpack_from("<I", head, body + 8)
        elif chunk == b"data":
            if not byte_rate:
                return None
            # A streamed WAV leaves the size at 0 or 0xFFFFFFFF; trust
            # the bytes that follow, and never more than were sent.
            available = max(size - body, 0)
            if length in (0, 0xFFFFFFFF) or length > available:
                length = available
            return length / byte_rate
        pos = body + length + (length & 1)
    return None


def _without_audio(messages: Any) -> Any:
    """Return `messages` with audio and video parts removed, for token counting.

    `litellm.token_counter` raises on an `input_audio` part, and a
    base64 payload counted as text would swamp the estimate. Audio is
    therefore skipped: the count covers the text and the other parts
    only, and is advisory in any case. The request itself is never
    altered; this returns a copy of the shapes it touches.
    """
    if not isinstance(messages, list):
        return messages

    cleaned = []
    for original in messages:
        message = original
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            kept = [
                part
                for part in content
                if not (
                    (isinstance(part, dict) and part.get("type") in _AUDIO_PART_TYPES)
                    or is_video_part(part)
                )
            ]
            message = {**message, "content": kept}
        cleaned.append(message)
    return cleaned


def _rough_tokens(messages: Any) -> int:
    """Return a characters-over-four estimate over every message."""
    messages = _without_audio(messages)
    if not isinstance(messages, list):
        return len(str(messages)) // _CHARS_PER_TOKEN

    total = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else message
        total += len(str(content)) // _CHARS_PER_TOKEN
    return total


def prompt_text(messages: Any) -> str:
    """Return the last message's content as a string a router can read.

    A vision request's content is a `list[dict]`, and the routers all
    expect a string, so the text parts are joined and everything else
    dropped. A string content passes through unchanged.

    Parameters
    ----------
    messages : Any
        The request's messages.

    Returns
    -------
    str
        The prompt text, empty when there is none to be had.
    """
    if not isinstance(messages, list) or not messages:
        return ""

    last = messages[-1]
    content = last.get("content") if isinstance(last, dict) else last
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)

    parts = [
        part.get("text", "")
        for part in content
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ]
    return " ".join(text for text in parts if text)


#: The name this function had before it was public; existing callers keep it.
_prompt_text = prompt_text
