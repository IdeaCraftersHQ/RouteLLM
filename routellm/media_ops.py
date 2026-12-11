"""Per-modality non-chat operations and unit-count extractors.

Sits on top of `routellm.media_calls.run_media_call` so each modality
(`images/generations`, `images/edits`, `audio/transcriptions`,
`audio/speech`, `ocr`) declares only its LiteLLM entrypoint, capability
flag, local-only rule, and unit-pricing counter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from routellm.media_calls import MediaContext, MediaResult, run_media_call

__all__ = [
    "IMAGE_EDIT_PARAMS",
    "IMAGE_GEN_PARAMS",
    "OCR_PARAMS",
    "SPEECH_PARAMS",
    "TRANSCRIPTION_PARAMS",
    "edit_image",
    "generate_image",
    "run_ocr",
    "synthesize_speech",
    "transcribe_audio",
]

IMAGE_GEN_PARAMS = frozenset({"n", "size", "quality", "style", "response_format", "user"})
IMAGE_EDIT_PARAMS = frozenset({"n", "size", "quality", "response_format", "user"})
TRANSCRIPTION_PARAMS = frozenset(
    {"language", "prompt", "response_format", "temperature", "timestamp_granularities", "user"}
)
SPEECH_PARAMS = frozenset({"voice", "response_format", "speed", "instructions"})
OCR_PARAMS = frozenset({"pages", "include_image_base64"})


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _int_opt(val: Any) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _image_count(res: Any, params: Mapping[str, Any]) -> int:
    if params.get("n"):
        return int(params["n"])
    data = _field(res, "data")
    return len(data) if isinstance(data, list) and data else 1


def _transcription_duration(res: Any) -> float:
    dur = _field(res, "duration")
    if dur is None and isinstance(extra := getattr(res, "model_extra", None), Mapping):
        dur = extra.get("duration")
    if isinstance(dur, (int, float)) and not isinstance(dur, bool) and dur > 0:
        return float(dur)
    return 0.0


def _ocr_page_count(res: Any, req_pages: list[int] | None) -> int:
    if (usage_info := _field(res, "usage_info")) is not None:
        processed = _int_opt(_field(usage_info, "pages_processed"))
        if processed and processed > 0:
            return processed
    pages = _field(res, "pages")
    if isinstance(pages, list) and pages:
        return len(pages)
    return len(req_pages) if req_pages else 1


async def generate_image(
    host: Any, model: str, prompt: str, params: Mapping[str, Any], ctx: MediaContext
) -> MediaResult:
    """Run `/v1/images/generations` through the unified gateway gate chain."""
    spec = ("images_generations", "image_generation", "aimage_generation", False)
    return await run_media_call(
        host,
        spec,
        model,
        {"prompt": prompt, **params},
        ctx,
        prompt_text=prompt,
        units_fn=lambda res: {"images": _image_count(res, params)},
    )


async def edit_image(
    host: Any,
    model: str,
    prompt: str,
    image: Any,
    mask: Any,
    params: Mapping[str, Any],
    ctx: MediaContext,
) -> MediaResult:
    """Run `/v1/images/edits` through the unified gateway gate chain."""
    spec = ("images_edits", "image_generation", "aimage_edit", True)
    payload = {"image": image, "prompt": prompt, **params}
    if mask is not None:
        payload["mask"] = mask
    return await run_media_call(
        host,
        spec,
        model,
        payload,
        ctx,
        prompt_text=prompt,
        units_fn=lambda res: {"images": _image_count(res, params)},
    )


async def transcribe_audio(
    host: Any, model: str, file: Any, params: Mapping[str, Any], ctx: MediaContext
) -> MediaResult:
    """Run `/v1/audio/transcriptions` through the unified gateway gate chain."""
    spec = ("audio_transcriptions", "audio_transcription", "atranscription", True)
    prompt = params.get("prompt")
    return await run_media_call(
        host,
        spec,
        model,
        {"file": file, **params},
        ctx,
        prompt_text=prompt if isinstance(prompt, str) else None,
        units_fn=lambda res: {"seconds": _transcription_duration(res)},
    )


async def synthesize_speech(
    host: Any, model: str, text: str, params: Mapping[str, Any], ctx: MediaContext
) -> MediaResult:
    """Run `/v1/audio/speech` through the unified gateway gate chain."""
    spec = ("audio_speech", "audio_speech", "aspeech", False)
    return await run_media_call(
        host,
        spec,
        model,
        {"input": text, **params},
        ctx,
        prompt_text=text,
        units_fn=lambda _res: {"chars": len(text)},
    )


async def run_ocr(
    host: Any, model: str, document: Mapping[str, Any], params: Mapping[str, Any], ctx: MediaContext
) -> MediaResult:
    """Run `/v1/ocr` through the unified gateway gate chain."""
    spec = ("ocr", "ocr", "aocr", True)
    req_pages = params.get("pages") if isinstance(params.get("pages"), list) else None
    return await run_media_call(
        host,
        spec,
        model,
        {"document": document, **params},
        ctx,
        units_fn=lambda res: {"pages": _ocr_page_count(res, req_pages)},
    )
