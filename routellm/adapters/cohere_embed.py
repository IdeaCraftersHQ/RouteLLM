"""Cohere Embed API: `POST /v2/embed` (and the v1 `POST /v1/embed`).

For the `cohere` SDK's `ClientV2.embed` (and the v1 `Client.embed`), or any
HTTP client following Cohere's Embed reference. Both routes run the
`/v1/embeddings` pipeline, so `model` names an endpoint or tier that embeds
(`docs/embeddings.md`). Wire shapes follow the Cohere v2 Embed reference as
modelled by the SDK (`cohere.types.EmbedByTypeResponse`, `EmbedInput`).

Auth and errors are the Cohere chat dialect's: `Authorization: Bearer`,
`{"message": "..."}` (plus `id` when the request id is known).

Requests (`/v2/embed`)
----------------------
  mapped    model, texts, inputs (each one text content block, embedded
            as that text), output_dimension (`dimensions`),
            embedding_types (`float` only; absent means float)
  Cohere    input_type, max_tokens: sent as is to a Cohere upstream
            (litellm provider `cohere`, or a Cohere model on Bedrock,
            `bedrock/cohere.embed-...`). Both change the vector, and no
            other provider has them, so for any other upstream the request
            is refused with a 400 naming the field, before anything is
            sent; max_tokens is refused for Bedrock too, where litellm
            does not send it.
            An absent or null input_type is refused for a Cohere upstream:
            Cohere requires it for v3 and newer models, and litellm would
            otherwise send `search_document` on the client's behalf.
            truncate: sent to a Cohere upstream; dropped for any other,
            since it only matters for an input over the model's limit,
            which routellm never truncates itself (as Ollama's `truncate`)
  ignored   priority (queue order at Cohere, no effect on the vector)
  refused   images and image or multi-block inputs (`/v1/embeddings`
            carries text only); embedding_types other than float: int8,
            uint8, binary and ubinary would need a quantisation routellm
            does not perform; base64 is "the float embedding bytes
            appended together" in Cohere's reference, with neither the
            float width nor the byte order stated, and the official SDK
            does not decode it, so neither is approximated; any other field
`/v1/embed` takes the v1 subset (model, texts, images, input_type,
embedding_types, truncate) under the same rules.

Responses
---------
v2: `id`, `embeddings` by type (`{"float": [...]}`, one vector per input in
order), `texts`, `meta.billed_units.input_tokens` (the upstream's count;
no `billed_units` when the upstream reported none),
`response_type: embeddings_by_type`. v1 without `embedding_types`:
`embeddings` as a list and `response_type: embeddings_floats`.
"""

from __future__ import annotations

import uuid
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
from routellm.embedding_native import BEDROCK_COHERE

__all__ = ["CohereEmbedAdapter"]

V2_PATH = "/v2/embed"
V1_PATH = "/v1/embed"

_V1_FIELDS = {"model", "texts", "images", "input_type", "embedding_types", "truncate"}
_V2_FIELDS = _V1_FIELDS | {"inputs", "output_dimension", "max_tokens"}
_V2_IGNORED = {"priority"}
_TRUNCATE = {"NONE", "START", "END"}
_PROVIDERS = frozenset({"cohere", BEDROCK_COHERE})
# litellm does not send max_tokens to a Cohere model on Bedrock.
_ONLY = {"max_tokens": frozenset({"cohere"})}


def _whole(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        refuse(f"{field} must be a positive whole number", field)
    return value


def _texts(body: dict) -> list[str]:
    """The inputs as text: `texts`, or `inputs` of one text block each."""
    if body.get("images") is not None:
        refuse("images is not supported: embeddings here carry text only", "images")
    texts, inputs = body.get("texts"), body.get("inputs")
    if texts is not None and inputs is not None:
        refuse("Send texts or inputs, not both", "texts")
    if inputs is None:
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            refuse("texts must be a non-empty list of strings", "texts")
        return texts
    if not isinstance(inputs, list) or not inputs:
        refuse("inputs must be a non-empty list", "inputs")
    out = []
    for i, item in enumerate(inputs):
        where = f"inputs[{i}]"
        if not isinstance(item, dict):
            refuse(f"{where} must be an object", where)
        refuse_unknown(item, {"content"}, where=where)
        content = item.get("content")
        if not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict):
            refuse(f"{where}.content must hold exactly one text block", where)
        block = content[0]
        if block.get("type") != "text":
            refuse(
                f"{where} has a {block.get('type')!r} block: embeddings here carry one text "
                "block per input",
                where,
            )
        refuse_unknown(block, {"type", "text"}, where=f"{where}.content[0]")
        if not isinstance(block.get("text"), str):
            refuse(f"{where}.content[0].text must be a string", where)
        out.append(block["text"])
    return out


def _types(raw: Any) -> bool:
    """Whether `embedding_types` was given; only `float` is served."""
    if raw is None:
        return False
    if not isinstance(raw, list) or not raw:
        refuse("embedding_types must be a non-empty list", "embedding_types")
    for kind in raw:
        if kind != "float":
            refuse(
                f"embedding_types {kind!r} is not supported: only float vectors are "
                "returned, never quantised or re-encoded",
                "embedding_types",
            )
    return True


@register
class CohereEmbedAdapter(Adapter):
    name = "cohere_embed"
    routes = (
        Route("POST", V2_PATH, operation=EMBEDDINGS),
        Route("POST", V1_PATH, operation=EMBEDDINGS),
    )

    def decode_embedding(self, call: Call) -> EmbeddingRequest:
        body = call.body
        if not isinstance(body, dict):
            refuse("Request body must be a JSON object")
        v2 = call.route.path == V2_PATH
        refuse_unknown(
            body,
            _V2_FIELDS if v2 else _V1_FIELDS,
            ignored=_V2_IGNORED if v2 else frozenset(),
            where="embed request",
        )
        model = body.get("model")
        if not isinstance(model, str) or not model:
            refuse("model is required", "model")
        texts = _texts(body)
        typed = _types(body.get("embedding_types"))
        required: dict[str, Any] = {}
        optional: dict[str, Any] = {}
        if (input_type := body.get("input_type")) is not None:
            if not isinstance(input_type, str) or not input_type:
                refuse("input_type must be a string", "input_type")
            required["input_type"] = input_type
        if body.get("max_tokens") is not None:
            required["max_tokens"] = _whole(body["max_tokens"], "max_tokens")
        if (truncate := body.get("truncate")) is not None:
            if truncate not in _TRUNCATE:
                refuse("truncate must be NONE, START or END", "truncate")
            optional["truncate"] = truncate
        dimensions = None
        if body.get("output_dimension") is not None:
            dimensions = _whole(body["output_dimension"], "output_dimension")
        call.state.update(v2=v2, texts=texts, by_type=v2 or typed)
        request = EmbeddingRequest(model=model, input=texts, dimensions=dimensions)
        native = NativeParams(
            label="Cohere",
            providers=_PROVIDERS,
            required=required,
            optional=optional,
            needs=("input_type",),
            only=_ONLY,
        )
        return request.carrying(native)

    def encode_embedding(self, response: dict, call: Call) -> Any:
        data = sorted(response.get("data") or [], key=lambda item: item.get("index", 0))
        vectors = [item.get("embedding") for item in data]
        tokens = (response.get("usage") or {}).get("prompt_tokens")
        by_type = call.state["by_type"]
        meta: dict[str, Any] = {"api_version": {"version": "2" if call.state["v2"] else "1"}}
        if tokens:
            meta["billed_units"] = {"input_tokens": tokens}
        return {
            "id": str(uuid.uuid4()),
            "embeddings": {"float": vectors} if by_type else vectors,
            "texts": call.state["texts"],
            "meta": meta,
            "response_type": "embeddings_by_type" if by_type else "embeddings_floats",
        }

    def encode_error(self, status: int, error: dict, call: Call) -> Any:
        out = {"message": error["message"]}
        if error.get("request_id"):
            out["id"] = error["request_id"]
        return out
