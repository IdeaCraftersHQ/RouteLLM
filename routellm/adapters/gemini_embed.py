"""Gemini embeddings: `POST /v1beta/models/{model}:embedContent` and `:batchEmbedContents`.

For the `google-genai` SDK (`client.models.embed_content`, which calls
`batchEmbedContents` against the Gemini Developer API) and any HTTP client
following Gemini's embeddings reference. Both run the `/v1/embeddings`
pipeline, so the model in the path names an endpoint or tier that embeds
(`docs/embeddings.md`); a `models/` prefix is dropped. Also under `/v1`.
Auth and errors are the Gemini chat dialect's: `x-goog-api-key` or `?key=`,
`{"error": {"code", "message", "status"}}`.

Requests
--------
An embedContent body, and each entry of a batch's `requests`, is
`model`, `content`, and the options `taskType`, `title`,
`outputDimensionality`, either at the top level (as the SDK and litellm
send them) or under `embedContentConfig` (as the current reference shows
them), which also holds `autoTruncate`, `documentOcr`,
`audioTrackExtraction`. snake_case spellings are accepted.

  mapped    content.parts: exactly one text part per content (several parts
            would be one vector of their join, which the pipeline cannot
            ask for); outputDimensionality (`dimensions`); model (when
            given it must be the path's model)
  Gemini    taskType, title: sent to a Gemini upstream (litellm provider
            `gemini`). Both change the vector and no other provider has
            them, so for any other upstream the request is refused with a
            400 naming the field, before anything is sent.
            `TASK_TYPE_UNSPECIFIED` is the default and sends nothing.
  ignored   content.role; autoTruncate true (Gemini's default; routellm
            never truncates, an over-long input is the upstream's to
            handle); documentOcr and audioTrackExtraction false
  refused   non-text parts (inlineData, fileData, ...), several or no
            parts; autoTruncate false (litellm does not send it, so a
            Gemini upstream would truncate anyway); documentOcr or
            audioTrackExtraction true; any other field
A batch takes one model: an entry naming another is refused. Entries
that differ in taskType, title or outputDimensionality are grouped by
those options, each group one upstream call on the same endpoint (at most
`MAX_PARTS`, else refused), every pipeline check applying to each, and the
vectors answered in request order. The client sees one request: one
answer, or one error if any call fails, never part of an answer; the
calls already served are charged and audited with the request
(`embedding_parts`).

Responses
---------
embedContent: `{"embedding": {"values": [...]}}`; batchEmbedContents:
`{"embeddings": [{"values": [...]}, ...]}` in request order. Both carry
`usageMetadata.promptTokenCount` when the upstream reported input tokens to
routellm, and no usage otherwise: nothing is estimated here. A Gemini
upstream's count never reaches routellm through litellm
(`embedding_native.upstream_usage`), so its answer carries none.
"""

from __future__ import annotations

from typing import Any

from routellm.adapters import (
    EMBEDDINGS,
    Adapter,
    Call,
    EmbeddingRequest,
    NativeParams,
    Route,
    refuse,
    refuse_unknown,
    register,
)
from routellm.adapters.gemini import _VERSIONS, _error, _list, _object
from routellm.embedding_parts import MAX_PARTS, EmbeddingPart

__all__ = ["GeminiEmbedAdapter"]

_SINGLE, _BATCH = "embedContent", "batchEmbedContents"
_OPTIONS = ("taskType", "title", "outputDimensionality")
_CONFIG = {*_OPTIONS, "autoTruncate", "documentOcr", "audioTrackExtraction"}
_REQUEST = {"model", "content", "embedContentConfig", *_OPTIONS}
_PROVIDERS = frozenset({"gemini"})
_LITELLM = {"taskType": "task_type", "title": "title"}


def _model_name(raw: str) -> str:
    return raw.removeprefix("models/")


def _text(content: Any, where: str) -> str:
    content = _object(content, f"{where}.content")
    refuse_unknown(content, {"parts", "role"}, where=f"{where}.content")
    parts = _list(content.get("parts", []), f"{where}.content.parts")
    if len(parts) != 1:
        refuse(f"{where}.content must hold exactly one text part", f"{where}.content")
    part = _object(parts[0], f"{where}.content.parts")
    kinds = sorted(set(part) - {"text"})
    if kinds:
        refuse(
            f"{where}.content carries {', '.join(kinds)}: embeddings here take one text part",
            f"{where}.content.parts",
        )
    if not isinstance(part.get("text"), str):
        refuse(f"{where}.content.parts[0].text must be a string", f"{where}.content.parts")
    return part["text"]


def _options(entry: dict, where: str) -> dict[str, Any]:
    """`taskType`, `title`, `outputDimensionality` of one request, top level or config."""
    options = {k: entry[k] for k in _OPTIONS if entry.get(k) is not None}
    if entry.get("embedContentConfig") is not None:
        config = _object(entry["embedContentConfig"], f"{where}.embedContentConfig")
        refuse_unknown(config, _CONFIG, where=f"{where}.embedContentConfig")
        if config.get("autoTruncate") is False:
            refuse(
                "autoTruncate false is not supported: routellm cannot ask the upstream "
                "to refuse an over-long input",
                "autoTruncate",
            )
        for key in ("documentOcr", "audioTrackExtraction"):
            if config.get(key):
                refuse(f"{key} is not supported: embeddings here take text only", key)
        for key in _OPTIONS:
            if config.get(key) is None:
                continue
            if key in options and options[key] != config[key]:
                refuse(f"{key} is given twice with different values", key)
            options[key] = config[key]
    if options.get("taskType") == "TASK_TYPE_UNSPECIFIED":
        del options["taskType"]
    for key in ("taskType", "title"):
        if key in options and not isinstance(options[key], str):
            refuse(f"{key} must be a string", key)
    dims = options.get("outputDimensionality")
    if dims is not None and (isinstance(dims, bool) or not isinstance(dims, int) or dims <= 0):
        refuse("outputDimensionality must be a positive whole number", "outputDimensionality")
    return options


def _entry(raw: Any, model: str, where: str) -> tuple[str, dict[str, Any]]:
    entry = _object(raw, where)
    refuse_unknown(entry, _REQUEST, where=where)
    named = entry.get("model")
    if named is not None and (not isinstance(named, str) or _model_name(named) != model):
        refuse(
            f"{where}.model names {named!r} but the path names {model!r}: requests that "
            "differ in model cannot be one embeddings call",
            f"{where}.model",
        )
    if entry.get("content") is None:
        refuse(f"{where}.content is required", f"{where}.content")
    return _text(entry["content"], where), _options(entry, where)


def _native(options: dict[str, Any]) -> NativeParams:
    required = {_LITELLM[k]: options[k] for k in _LITELLM if k in options}
    return NativeParams(
        label="Gemini",
        providers=_PROVIDERS,
        required=required,
        fields={v: k for k, v in _LITELLM.items()},
    )


def _parts(options: list[dict[str, Any]]) -> list[EmbeddingPart]:
    """The batch's entries grouped by their options, groups in order of first appearance.

    One embeddings call takes one value of each option, so each group is
    one upstream call; more than `MAX_PARTS` groups is refused.
    """
    groups: dict[str, list[int]] = {}
    for i, entry in enumerate(options):
        groups.setdefault(repr(sorted(entry.items())), []).append(i)
    if len(groups) > MAX_PARTS:
        refuse(
            f"requests mix {len(groups)} different combinations of taskType, title and "
            f"outputDimensionality; a batch may mix at most {MAX_PARTS} (each is one "
            "upstream call). Split the batch.",
            "requests",
        )
    parts = []
    for indices in groups.values():
        first = options[indices[0]]
        parts.append(
            EmbeddingPart(
                indices=tuple(indices),
                dimensions=first.get("outputDimensionality"),
                native=_native(first),
            )
        )
    return parts


@register
class GeminiEmbedAdapter(Adapter):
    name = "gemini_embed"
    routes = tuple(
        Route("POST", f"{version}/models/{{model:path}}:{method}", operation=EMBEDDINGS)
        for version in _VERSIONS
        for method in (_SINGLE, _BATCH)
    )

    def credential(self, headers, query):
        return headers.get("x-goog-api-key") or query.get("key")

    def decode_embedding(self, call: Call) -> EmbeddingRequest:
        model = _model_name(call.path_params["model"])
        batch = call.route.path.endswith(f":{_BATCH}")
        body = _object(call.body, "request body")
        call.state["batch"] = batch
        if batch:
            refuse_unknown(body, {"requests"}, where="batchEmbedContents request")
            requests = _list(body.get("requests"), "requests")
            if not requests:
                refuse("requests must not be empty", "requests")
            entries = [_entry(r, model, f"requests[{i}]") for i, r in enumerate(requests)]
            request = EmbeddingRequest(model=model, input=[text for text, _ in entries])
            return request.in_parts(_parts([o for _, o in entries]))
        text, options = _entry(body, model, "request")
        request = EmbeddingRequest(
            model=model, input=text, dimensions=options.get("outputDimensionality")
        )
        return request.carrying(_native(options))

    def encode_embedding(self, response: dict, call: Call) -> Any:
        data = sorted(response.get("data") or [], key=lambda item: item.get("index", 0))
        vectors = [{"values": item.get("embedding")} for item in data]
        out: dict[str, Any] = (
            {"embeddings": vectors} if call.state["batch"] else {"embedding": vectors[0]}
        )
        tokens = (response.get("usage") or {}).get("prompt_tokens")
        if tokens:
            out["usageMetadata"] = {"promptTokenCount": tokens}
        return out

    def encode_error(self, status: int, error: dict, call: Call):
        return _error(status, error["message"])
