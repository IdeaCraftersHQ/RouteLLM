"""A provider's own embedding fields on a dialect route, and the usage litellm reports.

`NativeParams` carries the fields of a provider's embeddings API that
`/v1/embeddings` has no field for (Cohere `input_type`, Gemini
`taskType`, ...); `native_kwargs` decides, per upstream, whether they are
sent or the request is refused. `upstream_usage` keeps litellm's own
token count from being recorded as the upstream's.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from litellm import get_llm_provider

from routellm.controller import RoutingError

__all__ = ["NativeParams", "family_of", "native_kwargs", "provider_of", "upstream_usage"]

#: The family of a Cohere embedding model hosted on Bedrock.
BEDROCK_COHERE = "bedrock_cohere"


@dataclass(frozen=True)
class NativeParams:
    """A provider's own embedding parameters, which `/v1/embeddings` has no field for.

    A dialect route sets them with `EmbeddingRequest.carrying`; a client of
    `/v1/embeddings` cannot. They are litellm keyword arguments and reach
    an upstream whose family (`family_of`) is one of `providers` only, and
    a parameter named in `only` to the families listed there. For
    any other upstream, a `required` one (it changes the vector) refuses
    the request with a 400 naming the client's field (`fields` maps the
    litellm name to it), before anything is sent; an `optional` one (it
    only matters for an input over the model's limit, which every
    upstream handles its own way) is dropped. `needs` names the
    parameters an upstream of `providers` cannot go without: when one is
    not in `required`, litellm would pick a value on the client's behalf,
    so the request is refused for such an upstream instead. A `required`
    parameter `only` keeps from an upstream of `providers` refuses the
    request too; an `optional` one is dropped.
    """

    label: str
    providers: frozenset[str]
    required: Mapping[str, Any] = field(default_factory=dict)
    optional: Mapping[str, Any] = field(default_factory=dict)
    fields: Mapping[str, str] = field(default_factory=dict)
    needs: tuple[str, ...] = ()
    only: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def carried(self, name: str, family: str | None) -> bool:
        return family in self.only.get(name, self.providers)

    def __bool__(self) -> bool:
        return bool(self.required or self.optional or self.needs)


def provider_of(model: str) -> str | None:
    """The litellm provider of `model` (`cohere`, `gemini`, `openai`, ...), or None."""
    try:
        return get_llm_provider(model)[1]
    except Exception:
        return None


def family_of(model: str) -> str | None:
    """Whose embedding fields `model` takes: its litellm provider, or `BEDROCK_COHERE`.

    A Cohere embedding model on Bedrock (`bedrock/cohere.embed-...`, with
    or without a region prefix) is litellm provider `bedrock`, but litellm
    sends it Cohere's own body: `input_type`, `truncate` and
    `output_dimension` arrive unchanged, `max_tokens` does not arrive
    (verified on litellm 1.106.x with a fake upstream).
    """
    provider = provider_of(model)
    if provider == "bedrock" and "cohere.embed" in model.lower():
        return BEDROCK_COHERE
    return provider


def upstream_usage(res: Any, model: str) -> Any:
    """`res.usage` when it is the count the upstream reported; None when litellm made it up.

    litellm fills an embedding's usage with its own count of the input
    where the upstream's answer gave none it reads. Recorded as is, that
    count would be priced, charged and audited as if the provider had
    reported it. Verified on litellm 1.106.4 through 1.106.12:

    * `gemini`: the `batchEmbedContents` answer's `usageMetadata` is
      never read; usage is always litellm's count.
    * `cohere`, and a Cohere model on Bedrock: `meta.billed_units` is
      read when present, and then `prompt_tokens_details` is set; without
      it the count is litellm's and the details are left unset.

    `routellm/tests/test_embeddings_litellm_usage.py` fails when either
    changes. A usage dropped here is recorded as not reported: null
    tokens and cost in the audit event, an unpriced request on the ledger
    and the quota, no usage in a dialect answer that can leave it out.
    """
    usage = getattr(res, "usage", None)
    family = family_of(model)
    if family == "gemini":
        return None
    cohere = family in ("cohere", BEDROCK_COHERE)
    if cohere and getattr(usage, "prompt_tokens_details", None) is None:
        return None
    return usage


def native_kwargs(native: NativeParams | None, endpoint: str, model: str) -> dict[str, Any]:
    """The litellm arguments `native` adds for `model`, or a refusal.

    Raises
    ------
    RoutingError
        `model` is not of `native`'s providers and `native` has a
        `required` parameter (it would be dropped and the vector would
        not be the one asked for), or `model` is of them and a parameter
        it `needs` is missing (litellm would choose it).
    """
    if not native:
        return {}
    family = family_of(model)
    if family in native.providers:
        missing = [k for k in native.needs if k not in native.required]
        if missing:
            raise RoutingError(_missing(native, missing, endpoint, model))
        lost = [k for k in native.required if not native.carried(k, family)]
        if lost:
            raise RoutingError(_not_carried(native, lost, endpoint, model))
        optional = {k: v for k, v in native.optional.items() if native.carried(k, family)}
        return {**optional, **native.required}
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


def _missing(native: NativeParams, missing: list[str], endpoint: str, model: str) -> str:
    names = ", ".join(native.fields.get(k, k) for k in missing)
    return (
        f"{names} is required: endpoint {endpoint!r} (model {model!r}) is a {native.label} "
        f"model, which needs it, and without it litellm would choose a value on the "
        f"client's behalf; nothing was sent upstream. Send {names}."
    )


def _not_carried(native: NativeParams, lost: list[str], endpoint: str, model: str) -> str:
    names = ", ".join(sorted(native.fields.get(k, k) for k in lost))
    return (
        f"{names} changes the vector, and litellm does not send it to endpoint "
        f"{endpoint!r} (model {model!r}), a {native.label} model hosted elsewhere; nothing "
        f"was sent upstream. Drop it, or name an endpoint on {native.label}'s own API."
    )
