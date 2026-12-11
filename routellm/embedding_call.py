"""`POST /v1/embeddings`: one embedding call, held to the chat path's rules.

The request names a tier or an endpoint as its `model`. No router runs:
an embedding has no strong/weak decision. What runs is everything the
chat path applies around a call:

* the decision step over the input text, and the routing policy, give
  the effective class;
* a named tier must be one of that class's entry tiers;
* the target endpoint passes the auxiliary-call check
  (`Controller._aux_denial`): class reach and jurisdiction, the routing
  policy's tag denials, the egress gates and, for a class whose
  treatment is `redact`, a local endpoint only (a vector of redacted
  text is not the vector of the text, so nothing is redacted here);
* the endpoint's keys, retries, cooldown and breaker, as on any call.

An endpoint embeds when its `capabilities:` block says `embeddings:
true`. A tier embeds through the one such endpoint it can reach; a tier
reaching none or several is refused, since vectors of two models are
not comparable and a fallback between them would change the answer
silently.

The gateway's own embeddings (`routellm.routers.embeddings`, for the
`mf` and `sw_ranking` routers and the semantic cache) are a separate
use with their own endpoint setting; nothing here reads or changes it.
"""

import base64
import json
import logging
import struct
from types import SimpleNamespace
from typing import Any, Literal

from litellm import UnsupportedParamsError, aembedding
from pydantic import BaseModel, Field, PrivateAttr, field_validator

from routellm import telemetry
from routellm.access_gate import attach_credential_hidden_params, check_addressed_model
from routellm.attempts import Attempts
from routellm.audit import note as audit_note
from routellm.auth import current_principal
from routellm.capabilities import side_capabilities
from routellm.class_tiers import check_entry_tier, reachable_leaves
from routellm.controller import RoutingError, outbound_headers
from routellm.embedding_native import NativeParams, native_kwargs, upstream_usage
from routellm.embedding_parts import EmbeddingIncomplete, EmbeddingPart, merge
from routellm.failures import failure_fields, payment_refusal
from routellm.ollama_models import embedding_refusal as ollama_embedding_refusal
from routellm.policy import PolicyDenied
from routellm.target_walk import attempt_labels, attempts
from routellm.targets import slot

logger = logging.getLogger(__name__)

__all__ = [
    "EmbeddingIncomplete",
    "EmbeddingPart",
    "EmbeddingRequest",
    "NativeParams",
    "embed",
    "embedding_body",
    "embedding_prompt",
    "embedding_target",
]

#: What the request span and the attempt spans call this operation.
OPERATION = "embeddings"


class _NoRetries(int):
    """Zero retries that litellm's embedding path keeps.

    That path replaces a falsy `max_retries` with its default of 2
    (`max_retries or DEFAULT_MAX_RETRIES`), so a plain 0 still lets the
    provider SDK retry a 429 in place, sleeping for its `Retry-After`.
    A truthy zero survives the `or` and reaches the SDK as 0.

    Verified on litellm 1.106.4 through 1.106.12 (every release the
    pin allows), in `OpenAIChatCompletion.embedding`
    (`litellm/llms/openai/openai.py`), the path of `openai/` and
    OpenAI-compatible endpoints. Before removing this, check that
    line in the new release and run
    `routellm/tests/test_embeddings_litellm_retries.py`: it fails as
    soon as a plain 0 reaches the SDK (workaround no longer needed)
    or this value stops doing so (workaround broken).
    """

    def __bool__(self) -> bool:
        return True


NO_RETRIES = _NoRetries(0)


class EmbeddingRequest(BaseModel):
    """The OpenAI embeddings request. Other fields are ignored, never forwarded."""

    model: str
    input: str | list[str] | list[int] | list[list[int]]
    encoding_format: Literal["float", "base64"] | None = None
    dimensions: int | None = Field(default=None, gt=0)
    user: str | None = None
    # Set by a dialect route only, never from a request body.
    _native: NativeParams | None = PrivateAttr(default=None)
    _parts: tuple[EmbeddingPart, ...] | None = PrivateAttr(default=None)

    def carrying(self, native: NativeParams | None) -> "EmbeddingRequest":
        """This request, with a dialect's provider parameters (see `NativeParams`)."""
        self._native = native or None
        return self

    @property
    def native(self) -> NativeParams | None:
        return self._native

    def in_parts(self, parts: list[EmbeddingPart]) -> "EmbeddingRequest":
        """This request, served as one upstream call per part (see `embedding_parts`).

        `input` is then a list of strings, every position in exactly one
        part; the request's own `dimensions` and provider fields are
        unused.
        """
        self._parts = tuple(parts) if len(parts) > 1 else None
        if len(parts) == 1:
            self.dimensions, self._native = parts[0].dimensions, parts[0].native
        return self

    @property
    def parts(self) -> tuple[EmbeddingPart, ...] | None:
        return self._parts

    @field_validator("input")
    @classmethod
    def _not_empty(cls, value):
        if value in ("", []) or (isinstance(value, list) and [] in value):
            raise ValueError("input must not be empty")
        return value


def is_tokens(value: Any) -> bool:
    """Whether `input` is token ids (one array or several) rather than text."""
    return isinstance(value, list) and bool(value) and not isinstance(value[0], str)


def embedding_prompt(value: Any) -> str:
    """The text the audit digest and the decision step read: the inputs, one per line.

    Token input has no text; its digest covers the ids as JSON.
    """
    if isinstance(value, str):
        return value
    if is_tokens(value):
        return json.dumps(value, separators=(",", ":"))
    return "\n".join(value)


def can_embed(host, name: str) -> bool:
    """Whether endpoint `name` declares `capabilities.embeddings: true`."""
    caps = side_capabilities(name, host.endpoints, host._tier_caps, host._catalog_records)
    return caps.embeddings is True


def embedding_target(host, model: str) -> tuple[str | None, str]:
    """Return `(tier or None, endpoint)` for a request's `model`.

    Raises
    ------
    RoutingError
        `model` names neither a tier nor an endpoint, names an endpoint
        that does not embed, or a tier that reaches no embedding
        endpoint or more than one.
    """
    registry = host.endpoints
    if registry.has_tier(model):
        found = [name for name in reachable_leaves(registry, model) if can_embed(host, name)]
        if not found:
            raise RoutingError(
                f"tier {model!r} reaches no embedding endpoint "
                "(one whose capabilities say embeddings: true)"
            )
        if len(found) > 1:
            raise RoutingError(
                f"tier {model!r} reaches {len(found)} embedding endpoints "
                f"({', '.join(sorted(found))}); vectors of different models are not "
                "comparable, so a tier used for embeddings must reach exactly one. "
                "Name the endpoint instead."
            )
        return model, found[0]
    if model in registry.names():
        if not can_embed(host, model):
            raise RoutingError(
                f"endpoint {model!r} is not an embedding model: its capabilities "
                "do not say embeddings: true"
            )
        return None, model
    raise RoutingError(f"model {model!r} names no configured tier or endpoint")


def _scope(host, tier, declared_class, decision, attributes, principal):
    """`(effective class, routing policy)`, selected as `/v1/compare` selects them."""
    if host.policy_routing is None:
        return host._request_class(declared_class, decision), None
    entry = host.policy_routing.config.entry
    sel = host.policy_routing.select(
        None if tier in entry else tier, declared_class, decision, None, attributes, principal
    )
    return sel.effective, sel.policy


async def embed(
    host,
    request: EmbeddingRequest,
    *,
    declared_class: str | None = None,
    principal=None,
    attributes=None,
    request_id: str | None = None,
):
    """Embed `request.input` on the endpoint its `model` names, under every check.

    Returns the upstream's `EmbeddingResponse`, its `_hidden_params`
    carrying `routellm_path` and `routellm_endpoint` as a chat answer's do.

    Raises
    ------
    RoutingError
        A model that cannot embed, or token input under a decision step.
    PolicyDenied
        The class may not enter the tier, or may not reach the endpoint.
    EndpointsCooling
        Every key of the endpoint is cooling after a rate limit.
    EmbeddingIncomplete
        A request in parts (`EmbeddingRequest.in_parts`) whose later part
        failed after earlier ones were served; it carries both.
    Exception
        The last upstream error once the endpoint's keys are exhausted.
    """
    if principal is not None:
        current_principal.set(principal)
    resolved_access = host._resolve_access(principal) if hasattr(host, "_resolve_access") else None
    if resolved_access is not None:
        model_denial = check_addressed_model(resolved_access, request.model)
        if model_denial is not None:
            raise PolicyDenied(f"{model_denial}: model {request.model!r} is not allowed")
    tier, name = embedding_target(host, request.model)
    audit_note(entry_tier=tier)
    if is_tokens(request.input) and host.decision is not None:
        raise RoutingError(
            "token-array input cannot be read by the decision step; send the text instead"
        )

    kwargs: dict[str, Any] = {
        "messages": [{"role": "user", "content": embedding_prompt(request.input)}]
    }
    if request.user:
        kwargs["user"] = request.user
    decision = await host._decide(kwargs, declared_class, None)
    effective, route_policy = _scope(host, tier, declared_class, decision, attributes, principal)
    audit_note(effective_class=effective, policy=route_policy)
    telemetry.note(request_id=request_id, entry_tier=tier, effective_class=effective)

    if host.policy is not None and (tier is not None or effective is None):
        check_entry_tier(host.policy, tier, effective)
    denial = host._aux_denial(name, effective, route_policy, access=resolved_access)
    if denial is not None:
        raise PolicyDenied(f"{denial}: {name!r} may not receive this request")

    reqs = SimpleNamespace(data_class=effective, route_policy=route_policy, access=resolved_access)
    labels = attempt_labels(host.endpoints, [])
    parts = request.parts
    if parts is None:
        res, ep, key, walk = await _call_endpoint(
            host, name, request.input, request.dimensions, request.native, request, reqs, labels
        )
        return _attach(host, res, tier, ep, key, walk, labels)
    # One call per part, in order, on the same endpoint. Every part's
    # provider fields are checked before the first call sends anything.
    served: list[Any] = []
    walks: list[dict[str, Any]] = []
    for part in parts:
        inputs = [request.input[i] for i in part.indices]
        try:
            res, ep, key, walk = await _call_endpoint(
                host,
                name,
                inputs,
                part.dimensions,
                part.native,
                request,
                reqs,
                labels,
                check=() if served else [p.native for p in parts],
            )
        except Exception as e:
            if not served:
                raise
            merged = _attach(host, merge(served, parts), tier, ep, key, walks, labels)
            raise EmbeddingIncomplete(e, merged) from e
        served.append(res)
        walks.extend(walk)
    res = _attach(host, merge(served, parts), tier, ep, key, walks, labels)
    res._hidden_params["routellm_path"][0]["parts"] = len(parts)
    return res


async def _call_endpoint(
    host, name, inputs, dimensions, native_params, request, reqs, labels, check=()
):
    """One upstream call on endpoint `name`, through its keys and retries.

    Returns `(response, endpoint, key, walk)`, `walk` being the attempts
    that failed before it. `check` holds other parts' provider fields,
    refused here too before anything is sent.
    """
    # Never `encoding_format`: the answer is asked for as floats and
    # encoded here, so a client gets base64 whatever the upstream offers.
    params = {k: v for k, v in (("dimensions", dimensions), ("user", request.user)) if v}
    walk: list[dict[str, Any]] = []
    last_err: Exception | None = None
    tries = Attempts()
    key_allowed = host._key_allowed(reqs) if hasattr(host, "_key_allowed") else None
    for ep, key in attempts(host, [name], walk, labels, key_allowed=key_allowed):
        model, api_base, api_key, extra = host._endpoint_call_params(ep, reqs, None, None, key)
        refusal = ollama_embedding_refusal(ep, model, extra.get("custom_llm_provider"))
        if refusal is not None:
            # A configuration the load could not tell was for embeddings:
            # the same on every key, so the caller's 400, never a strike.
            audit_note(walk=walk)
            raise RoutingError(f"{refusal} Nothing was sent upstream.")
        try:
            native = native_kwargs(native_params, ep, model)
            for other in check:
                native_kwargs(other, ep, model)
        except RoutingError:
            audit_note(walk=walk)
            raise

        async def _call(
            extra_headers=None, model=model, base=api_base, cred=api_key, extra=extra, native=native
        ):
            call = {**extra, **params, **native, "model": model}
            call.pop("extra_headers", None)
            host._no_inner_retries(call)
            # Only the resilience layer retries, as on chat: an SDK retry
            # would reach the key again and hold the request for the wait.
            call["max_retries"] = NO_RETRIES
            return await aembedding(
                input=inputs,
                api_base=base,
                api_key=cred,
                extra_headers=outbound_headers(
                    telemetry.inject(), extra.get("extra_headers"), extra_headers
                ),
                **call,
            )

        async def _open(_call=_call, ep=ep):
            return await host._request_with_payment(_call, endpoint=ep)

        try:
            res = await host.resilience.wrap_acompletion(
                slot(ep, key),
                tries.observe(
                    _open,
                    endpoint=ep,
                    key=key,
                    span=telemetry.attempt(
                        host=host,
                        model=model,
                        streaming=False,
                        messages=None,
                        reqs=reqs,
                        labels=labels(ep, key),
                        operation=OPERATION,
                    ),
                ),
                timeout_ms=host.endpoints.resolve(ep).timeout_ms,
            )
        except UnsupportedParamsError:
            # litellm refuses a parameter it does not know the model to
            # take before any request is sent; the type says so, and no
            # other key or retry would change it.
            audit_note(walk=walk)
            raise RoutingError(_unsupported(params, ep, model)) from None
        except Exception as e:
            e = payment_refusal(e) or e
            logger.warning(f"Embedding endpoint {ep} failed: {e!s}")
            walk.append(
                {
                    "endpoint": ep,
                    **labels(ep, key),
                    "outcome": "failed",
                    "error": type(e).__name__,
                    **failure_fields(e),
                }
            )
            last_err = e
            continue
        res.usage = upstream_usage(res, model)
        return res, ep, key, walk

    audit_note(walk=walk)
    host._raise_exhausted([name], last_err, [])
    raise RuntimeError(f"no call was made to embedding endpoint {name!r}")


def _unsupported(params: dict[str, Any], endpoint: str, model: str) -> str:
    """The 400 message for a parameter litellm will not send to `model`."""
    names = sorted(params) or ["a parameter"]
    what = names[0] if len(names) == 1 else "one of " + ", ".join(names)
    return (
        f"{what} is not supported for endpoint {endpoint!r} (model {model!r}): litellm "
        "does not know this model to take it, so nothing was sent upstream. Drop it "
        "from the request, or list it in the endpoint's extra.allowed_openai_params."
    )


def _attach(host, res, tier, used, key, walk, labels):
    """Put the path and the endpoint on `res`, as `Controller._attach_path` does for chat."""
    entry: dict[str, Any] = {"tier": tier}
    if host.egress_gates is not None:
        passed = host.egress_gates.passed(used)
        if passed:
            entry["egress_gate"] = {"passed": passed}
    if key is not None:
        entry["key"] = key
    if walk:
        entry["walk"] = [*walk, {"endpoint": used, **labels(used, key), "outcome": "served"}]
    path = [entry]
    telemetry.routed(path, used, res, host)
    res._hidden_params["routellm_path"] = path
    res._hidden_params["routellm_endpoint"] = used
    attach_credential_hidden_params(res, host.endpoints, used, key)
    return res


def _vector(value: Any, encoding_format: str | None) -> Any:
    """One embedding in the encoding the client asked for (floats by default)."""
    if encoding_format == "base64":
        if isinstance(value, str):
            return value
        return base64.b64encode(struct.pack(f"<{len(value)}f", *value)).decode("ascii")
    if isinstance(value, str):
        raw = base64.b64decode(value)
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    return list(value)


def embedding_body(res: Any, encoding_format: str | None) -> dict[str, Any]:
    """The OpenAI embeddings response for `res`: `data`, `model`, `usage`."""
    data = []
    for i, item in enumerate(res.data or []):
        get = item.get if isinstance(item, dict) else lambda k, d=None, o=item: getattr(o, k, d)
        data.append(
            {
                "object": "embedding",
                "index": get("index", i),
                "embedding": _vector(get("embedding"), encoding_format),
            }
        )
    usage = getattr(res, "usage", None)
    prompt = getattr(usage, "prompt_tokens", None) or 0
    total = getattr(usage, "total_tokens", None) or prompt
    return {
        "object": "list",
        "data": data,
        "model": res.model,
        "usage": {"prompt_tokens": prompt, "total_tokens": total},
    }
