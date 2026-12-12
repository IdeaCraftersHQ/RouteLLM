"""Standalone non-chat HTTP routes wired through the unified gateway gate chain.

Registers `/v1/images/generations`, `/v1/images/edits`, `/v1/audio/transcriptions`,
`/v1/audio/speech`, and `/v1/ocr`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping
from types import SimpleNamespace
from typing import Any

import fastapi
import shortuuid
from fastapi import Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, ValidationError

from routellm.access_gate import (
    check_addressed_model,
    estimate_request_tokens,
    path_header,
    resolve_request_access,
)
from routellm.audit_http import Trail, settle
from routellm.concurrency import EndpointsSaturated
from routellm.controller import RoutingError
from routellm.media_calls import MediaContext, MediaResult, apply_media_params
from routellm.media_ops import (
    IMAGE_EDIT_PARAMS,
    IMAGE_GEN_PARAMS,
    OCR_PARAMS,
    SPEECH_PARAMS,
    TRANSCRIPTION_PARAMS,
    edit_image,
    generate_image,
    run_ocr,
    synthesize_speech,
    transcribe_audio,
)
from routellm.policy import PolicyDenied
from routellm.request_class import RequestClassRefusal
from routellm.resilience import EndpointsCooling

logger = logging.getLogger(__name__)

__all__ = [
    "NON_CHAT_AUDITED_ROUTES",
    "AudioSpeechRequest",
    "ImageEditJsonRequest",
    "ImageGenerationRequest",
    "OcrRequest",
    "non_chat_router",
]

NON_CHAT_AUDITED_ROUTES: dict[str, str] = {
    "/v1/images/generations": "images_generations",
    "/v1/images/edits": "images_edits",
    "/v1/audio/transcriptions": "audio_transcriptions",
    "/v1/audio/speech": "audio_speech",
    "/v1/ocr": "ocr",
}

_AUDIO_CONTENT_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}


class ImageGenerationRequest(BaseModel):
    """OpenAI `POST /v1/images/generations` request body."""

    model: str
    prompt: str = Field(min_length=1)
    n: int | None = Field(default=None, ge=1)
    size: str | None = None
    quality: str | None = None
    style: str | None = None
    response_format: str | None = None
    user: str | None = None
    metadata: dict[str, Any] | None = None


class ImageEditJsonRequest(BaseModel):
    """JSON body variant for `POST /v1/images/edits`."""

    model: str
    prompt: str = Field(min_length=1)
    image: Any
    mask: Any = None
    n: int | None = Field(default=None, ge=1)
    size: str | None = None
    quality: str | None = None
    response_format: str | None = None
    user: str | None = None
    metadata: dict[str, Any] | None = None


class AudioSpeechRequest(BaseModel):
    """OpenAI `POST /v1/audio/speech` request body."""

    model: str
    input: str = Field(min_length=1)
    voice: str | dict[str, Any] | None = None
    response_format: str | None = None
    speed: float | None = Field(default=None, gt=0)
    instructions: str | None = None
    metadata: dict[str, Any] | None = None


class OcrRequest(BaseModel):
    """`POST /v1/ocr` request body."""

    model: str
    document: dict[str, Any]
    pages: list[int] | None = None
    include_image_base64: bool | None = None
    metadata: dict[str, Any] | None = None


def _server():
    from routellm import openai_server

    return openai_server


def _dep_require_principal(http_request: Request):
    return _server().require_principal(http_request)


def _dep_refuse_loops(http_request: Request):
    return _server().refuse_loops(http_request)


non_chat_router = fastapi.APIRouter(
    dependencies=[fastapi.Depends(_dep_require_principal), fastapi.Depends(_dep_refuse_loops)]
)


def _error_json(message: str, status_code: int) -> JSONResponse:
    return JSONResponse({"object": "error", "message": message}, status_code=status_code)


def _map_failure(exc: Exception, request_id: str, route: str) -> tuple[Any, str, int, str]:
    srv = _server()
    if isinstance(exc, PolicyDenied):
        return _error_json(str(exc), exc.status), "refused", exc.status, "policy_denied"
    if isinstance(exc, RoutingError):
        return _error_json(str(exc), 400), "refused", 400, "routing_error"
    if isinstance(exc, EndpointsCooling):
        return srv._cooling_response(exc, request_id), "failed", 503, "endpoints_cooling"
    if isinstance(exc, EndpointsSaturated):
        return srv._saturated_response(exc, request_id), "failed", 503, "endpoints_saturated"
    logger.error("%s failed (request id %s): %s: %s", route, request_id, type(exc).__name__, exc)
    response = JSONResponse({"object": "error", **srv._error_body(request_id)}, status_code=502)
    return response, "failed", 502, "provider_error"


def _json_response(outcome: MediaResult) -> JSONResponse:
    res = outcome.response
    if hasattr(res, "model_dump"):
        body = res.model_dump(exclude_none=True)
    elif isinstance(res, Mapping):
        body = dict(res)
    else:
        body = {"data": res}
    body["routellm"] = {
        "path": outcome.path,
        "cost_usd": outcome.cost_usd,
        "baseline_cost_usd": None,
    }
    return JSONResponse(content=body, headers=path_header(outcome.path))


async def _read_audio_bytes(res: Any) -> bytes:
    if isinstance(res, (bytes, bytearray)):
        return bytes(res)
    if (content := getattr(res, "content", None)) is not None:
        return bytes(content)
    if callable(aread := getattr(res, "aread", None)):
        return bytes(await aread())
    if callable(read := getattr(res, "read", None)):
        return bytes(read())
    return b""


def _record_usage(
    http_request: Request, rt: Any, resolved_access: Any, outcome: MediaResult
) -> None:
    principal_obj = http_request.state.principal
    principal_name = getattr(principal_obj, "principal", None)
    ledger = http_request.app.state.ledger
    if rt.quota is not None:
        ledger = rt.quota.charging(
            ledger,
            principal_obj=principal_obj,
            resolved_access=resolved_access,
            reserved_tokens=getattr(http_request.state, "reserved_tokens", 0),
            admit_minute=getattr(http_request.state, "admit_minute", None),
            endpoints=rt.controller.endpoints,
        )
    record_with_facts = getattr(ledger, "record_with_facts", None)
    extra = {"estimator": outcome.estimator} if outcome.estimator else {}
    if record_with_facts is not None:
        record_with_facts(
            principal_name,
            outcome.endpoint,
            outcome.tokens_in,
            outcome.tokens_out,
            outcome.cost_usd,
            provider=outcome.provider,
            credential=outcome.credential,
            **extra,
        )
    else:
        ledger.record(
            principal_name,
            outcome.endpoint,
            outcome.tokens_in,
            outcome.tokens_out,
            outcome.cost_usd,
            **extra,
        )


async def _run_gated(
    http_request: Request,
    *,
    route: str,
    model: str,
    metadata: Mapping[str, Any] | None,
    prompt_digest: str | None,
    estimated_tokens: int,
    client_params: Mapping[str, Any],
    standard_keys: Collection[str],
    execute: Callable[[Any, dict[str, Any], MediaContext], Awaitable[MediaResult]],
    build_response: Callable[[MediaResult, dict[str, Any]], Awaitable[Response]] | None = None,
) -> Response:
    srv = _server()
    request_id = shortuuid.uuid()
    rt = srv.runtime(http_request)
    trail = Trail.start(rt.audit, http_request, request_id, route, prompt=prompt_digest)
    resolved_access = resolve_request_access(rt.access, http_request.state.principal, http_request)
    try:
        declared = srv._declare(
            SimpleNamespace(metadata=metadata), http_request, access_resolved=resolved_access
        )
    except RequestClassRefusal as exc:
        return settle(trail, srv._class_refusal(exc), "refused", exc.status, "class_refused")
    if trail is not None:
        trail.declared(declared)
        trail.record.cache = "bypass"
    if (model_denial := check_addressed_model(resolved_access, model)) is not None:
        msg = f"{model_denial}: model {model!r} is not allowed"
        return settle(trail, _error_json(msg, 403), "refused", 403, "policy_denied")
    if (
        refused := srv._admit(
            http_request,
            trail,
            request_id,
            resolved_access=resolved_access,
            estimated_tokens=estimated_tokens,
        )
    ) is not None:
        return refused

    effective_params = apply_media_params(resolved_access, client_params, standard_keys)
    ctx = MediaContext(
        declared_class=declared.data_class,
        principal=http_request.state.principal,
        attributes=srv._attributes(http_request),
        request_id=request_id,
    )
    try:
        outcome = await execute(rt.controller, effective_params, ctx)
    except Exception as exc:
        return settle(trail, *_map_failure(exc, request_id, route))

    _record_usage(http_request, rt, resolved_access, outcome)
    response = (
        await build_response(outcome, effective_params)
        if build_response is not None
        else _json_response(outcome)
    )
    return settle(
        trail,
        response,
        "served",
        200,
        res=outcome,
        tokens_in=outcome.tokens_in,
        tokens_out=outcome.tokens_out,
        cost_usd=outcome.cost_usd,
        baseline_cost_usd=None,
    )


def _parse_metadata_field(raw: Any) -> dict[str, Any] | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("metadata must be a JSON object")
        return parsed
    raise ValueError("metadata must be a JSON object")


async def _read_upload(item: Any, default_name: str) -> tuple[str, bytes, str]:
    filename = getattr(item, "filename", None) or default_name
    content_type = getattr(item, "content_type", None) or "application/octet-stream"
    return (filename, await item.read(), content_type)


def _invalid_form(http_request: Request, route: str, exc: Exception) -> Response:
    rt = _server().runtime(http_request)
    trail = Trail.start(rt.audit, http_request, None, route)
    return settle(trail, _error_json(str(exc), 422), "refused", 422, "invalid_request")


@non_chat_router.post("/v1/images/generations")
async def create_image_generation(request: ImageGenerationRequest, http_request: Request):
    """Generate images through the unified gateway gate chain."""
    client_params = request.model_dump(exclude_unset=True, exclude_none=True)
    for handled in ("model", "prompt", "metadata"):
        client_params.pop(handled, None)
    return await _run_gated(
        http_request,
        route="images_generations",
        model=request.model,
        metadata=request.metadata,
        prompt_digest=request.prompt,
        estimated_tokens=estimate_request_tokens(request.prompt),
        client_params=client_params,
        standard_keys=IMAGE_GEN_PARAMS,
        execute=lambda ctl, p, ctx: generate_image(ctl, request.model, request.prompt, p, ctx),
    )


@non_chat_router.post("/v1/images/edits")
async def create_image_edit(http_request: Request):
    """Edit an image (multipart/form-data or JSON) through the unified gateway gate chain."""
    content_type = (http_request.headers.get("content-type") or "").lower()
    mask_arg: Any = None
    try:
        if "application/json" in content_type:
            req = ImageEditJsonRequest.model_validate(await http_request.json())
            model, prompt, image_arg, mask_arg, metadata = (
                req.model,
                req.prompt,
                req.image,
                req.mask,
                req.metadata,
            )
            client_params = req.model_dump(exclude_unset=True, exclude_none=True)
            for handled in ("model", "prompt", "image", "mask", "metadata"):
                client_params.pop(handled, None)
        else:
            form = await http_request.form()
            model = str(form.get("model") or "").strip()
            prompt = str(form.get("prompt") or "").strip()
            image_field = form.get("image")
            if not model or not prompt or image_field is None:
                raise ValueError("model, prompt, and image are required")
            image_arg = (
                await _read_upload(image_field, "image.png")
                if hasattr(image_field, "read")
                else image_field
            )
            if (mask_field := form.get("mask")) is not None:
                mask_arg = (
                    await _read_upload(mask_field, "mask.png")
                    if hasattr(mask_field, "read")
                    else mask_field
                )
            metadata = _parse_metadata_field(form.get("metadata"))
            client_params = {}
            if (raw_n := form.get("n")) not in (None, ""):
                n_val = int(str(raw_n))
                if n_val < 1:
                    raise ValueError("n must be >= 1")
                client_params["n"] = n_val
            for key in ("size", "quality", "response_format", "user"):
                if (val := form.get(key)) not in (None, ""):
                    client_params[key] = str(val)
    except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _invalid_form(http_request, "images_edits", exc)

    return await _run_gated(
        http_request,
        route="images_edits",
        model=model,
        metadata=metadata,
        prompt_digest=prompt,
        estimated_tokens=estimate_request_tokens(prompt),
        client_params=client_params,
        standard_keys=IMAGE_EDIT_PARAMS,
        execute=lambda ctl, p, ctx: edit_image(ctl, model, prompt, image_arg, mask_arg, p, ctx),
    )


@non_chat_router.post("/v1/audio/transcriptions")
async def create_audio_transcription(http_request: Request):
    """Transcribe uploaded audio through the unified gateway gate chain."""
    try:
        form = await http_request.form()
        model = str(form.get("model") or "").strip()
        file_field = form.get("file")
        if not model or file_field is None or not hasattr(file_field, "read"):
            raise ValueError("model and file are required")
        file_arg = await _read_upload(file_field, "audio.wav")
        metadata = _parse_metadata_field(form.get("metadata"))
        client_params: dict[str, Any] = {}
        for key in ("language", "prompt", "response_format", "user"):
            if (val := form.get(key)) not in (None, ""):
                client_params[key] = str(val)
        if (raw_temp := form.get("temperature")) not in (None, ""):
            client_params["temperature"] = float(str(raw_temp))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return _invalid_form(http_request, "audio_transcriptions", exc)

    prompt_val = client_params.get("prompt")

    async def _resp(outcome: MediaResult, params: dict[str, Any]) -> Response:
        if params.get("response_format") in ("text", "srt", "vtt"):
            text = (
                outcome.response
                if isinstance(outcome.response, str)
                else str(getattr(outcome.response, "text", ""))
            )
            return PlainTextResponse(content=text, headers=path_header(outcome.path))
        return _json_response(outcome)

    return await _run_gated(
        http_request,
        route="audio_transcriptions",
        model=model,
        metadata=metadata,
        prompt_digest=prompt_val if isinstance(prompt_val, str) else None,
        estimated_tokens=estimate_request_tokens(prompt_val) if prompt_val else 0,
        client_params=client_params,
        standard_keys=TRANSCRIPTION_PARAMS,
        execute=lambda ctl, p, ctx: transcribe_audio(ctl, model, file_arg, p, ctx),
        build_response=_resp,
    )


@non_chat_router.post("/v1/audio/speech")
async def create_audio_speech(request: AudioSpeechRequest, http_request: Request):
    """Synthesize speech audio bytes through the unified gateway gate chain."""
    client_params = request.model_dump(exclude_unset=True, exclude_none=True)
    for handled in ("model", "input", "metadata"):
        client_params.pop(handled, None)

    async def _resp(outcome: MediaResult, params: dict[str, Any]) -> Response:
        fmt = str(params.get("response_format") or "mp3").lower()
        media_type = _AUDIO_CONTENT_TYPES.get(fmt, "application/octet-stream")
        return Response(
            content=await _read_audio_bytes(outcome.response),
            media_type=media_type,
            headers=path_header(outcome.path),
        )

    return await _run_gated(
        http_request,
        route="audio_speech",
        model=request.model,
        metadata=request.metadata,
        prompt_digest=request.input,
        estimated_tokens=estimate_request_tokens(request.input),
        client_params=client_params,
        standard_keys=SPEECH_PARAMS,
        execute=lambda ctl, p, ctx: synthesize_speech(ctl, request.model, request.input, p, ctx),
        build_response=_resp,
    )


@non_chat_router.post("/v1/ocr")
async def create_ocr(request: OcrRequest, http_request: Request):
    """Run document OCR through the unified gateway gate chain."""
    client_params = request.model_dump(exclude_unset=True, exclude_none=True)
    for handled in ("model", "document", "metadata"):
        client_params.pop(handled, None)
    return await _run_gated(
        http_request,
        route="ocr",
        model=request.model,
        metadata=request.metadata,
        prompt_digest=None,
        estimated_tokens=0,
        client_params=client_params,
        standard_keys=OCR_PARAMS,
        execute=lambda ctl, p, ctx: run_ocr(ctl, request.model, request.document, p, ctx),
    )
