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
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal

from litellm import UnsupportedParamsError, aembedding, get_llm_provider
from pydantic import BaseModel, Field, PrivateAttr, field_validator

from routellm import telemetry
from routellm.attempts import Attempts
from routellm.audit import note as audit_note
from routellm.auth import current_principal
from routellm.capabilities import side_capabilities
from routellm.class_tiers import check_entry_tier, reachable_leaves
from routellm.controller import RoutingError, outbound_headers
from routellm.failures import failure_fields, payment_refusal
from routellm.policy import PolicyDenied
from routellm.target_walk import attempt_labels, attempts
from routellm.targets import slot

logger = logging.getLogger(__name__)

__all__ = [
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


@dataclass(frozen=True)
class NativeParams:
    """A provider's own embedding parameters, which `/v1/embeddings` has no field for.

    A dialect route sets them with `EmbeddingRequest.carrying`; a client of
    `/v1/embeddings` cannot. They are litellm keyword arguments and reach
    an upstream whose litellm provider is one of `providers` only. For
    any other upstream, a `required` one (it changes the vector) refuses
    the request with a 400 naming the client's field (`fields` maps the
    litellm name to it), before anything is sent; an `optional` one (it
    only matters for an input over the model's limit, which every
    upstream handles its own way) is dropped.
    """

    label: str
    providers: frozenset[str]
    required: Mapping[str, Any] = field(default_factory=dict)
    optional: Mapping[str, Any] = field(default_factory=dict)
    fields: Mapping[str, str] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.required or self.optional)


class EmbeddingRequest(BaseModel):
    """The OpenAI embeddings request. Other fields are ignored, never forwarded."""

    model: str
    input: str | list[str] | list[int] | list[list[int]]
    encoding_format: Literal["float", "base64"] | None = None
    dimensions: int | None = Field(default=None, gt=0)
    user: str | None = None
    # Set by a dialect route only, never from a request body.
    _native: NativeParams | None = PrivateAttr(default=None)

    def carrying(self, native: NativeParams | None) -> "EmbeddingRequest":
        """This request, with a dialect's provider parameters (see `NativeParams`)."""
        self._native = native or None
        return self

    @property
    def native(self) -> NativeParams | None:
        return self._native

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
    Exception
        The last upstream error once the endpoint's keys are exhausted.
    """
    if principal is not None:
        current_principal.set(principal)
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
    denial = host._aux_denial(name, effective, route_policy)
    if denial is not None:
        raise PolicyDenied(f"{denial}: {name!r} may not receive this request")

    # Never `encoding_format`: the answer is asked for as floats and
    # encoded here, so a client gets base64 whatever the upstream offers.
    params = {k: v for k, v in (("dimensions", request.dimensions), ("user", request.user)) if v}
    reqs = SimpleNamespace(data_class=effective, route_policy=route_policy)
    labels = attempt_labels(host.endpoints, [])
    walk: list[dict[str, Any]] = []
    last_err: Exception | None = None
    tries = Attempts()
    for ep, key in attempts(host, [name], walk, labels):
        model, api_base, api_key, extra = host._endpoint_call_params(ep, reqs, None, None, key)
        try:
            native = native_kwargs(request.native, ep, model)
        except RoutingError:
            audit_note(walk=walk)
            raise

        async def _call(
            extra_headers=None, model=model, base=api_base, cred=api_key, extra=extra, native=native
        ):
            call = {**extra, **params, **native}
            call.pop("extra_headers", None)
            host._no_inner_retries(call)
            # Only the resilience layer retries, as on chat: an SDK retry
            # would reach the key again and hold the request for the wait.
            call["max_retries"] = NO_RETRIES
            return await aembedding(
                model=model,
                input=request.input,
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
        return _attach(host, res, tier, ep, key, walk, labels)

    audit_note(walk=walk)
    host._raise_exhausted([name], last_err, [])
    raise RuntimeError(f"no call was made to embedding endpoint {name!r}")


def provider_of(model: str) -> str | None:
    """The litellm provider of `model` (`cohere`, `gemini`, `openai`, ...), or None."""
    try:
        return get_llm_provider(model)[1]
    except Exception:
        return None


def upstream_usage(res: Any, model: str) -> Any:
    """`res.usage` when it is the count the upstream reported; None when litellm made it up.

    litellm fills an embedding's usage with its own count of the input
    where the upstream's answer gave none it reads. Recorded as is, that
    count would be priced, charged and audited as if the provider had
    reported it. Verified on litellm 1.106.4 through 1.106.12:

    * `gemini`: the `batchEmbedContents` answer's `usageMetadata` is
      never read; usage is always litellm's count.
    * `cohere`: `meta.billed_units` is read when present, and then
      `prompt_tokens_details` is set; without it the count is litellm's
      and the details are left unset.

    `routellm/tests/test_embeddings_litellm_usage.py` fails when either
    changes. A usage dropped here is recorded as not reported: null
    tokens and cost in the audit event, an unpriced request on the ledger
    and the quota, no usage in a dialect answer that can leave it out.
    """
    usage = getattr(res, "usage", None)
    provider = provider_of(model)
    if provider == "gemini":
        return None
    if provider == "cohere" and getattr(usage, "prompt_tokens_details", None) is None:
        return None
    return usage


def native_kwargs(native: NativeParams | None, endpoint: str, model: str) -> dict[str, Any]:
    """The litellm arguments `native` adds for `model`, or a refusal.

    Raises
    ------
    RoutingError
        `native` has a `required` parameter and `model` is not of its
        provider: the parameter would be dropped and the vector would
        not be the one asked for.
    """
    if not native:
        return {}
    if provider_of(model) in native.providers:
        return {**native.optional, **native.required}
    if not native.required:
        return {}
    names = sorted(native.fields.get(k, k) for k in native.required)
    if len(names) == 1:
        what, pronoun = f"{names[0]} is a {native.label} embedding parameter that changes", "it"
    else:
        what = f"{', '.join(names)} are {native.label} embedding parameters that change"
        pronoun = "them"
    raise RoutingError(
        f"{what} the vector, and endpoint {endpoint!r} (model {model!r}) is not a "
        f"{native.label} model, so it cannot honour {pronoun}; nothing was sent upstream. "
        f"Drop {pronoun}, or name a {native.label} embedding endpoint."
    )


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
