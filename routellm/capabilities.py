"""Typed capabilities per endpoint, merged from config and catalog.

Routing picks on difficulty and policy; this module adds *fitness*. An
endpoint's capabilities answer "can this one take an image?" as a typed
value rather than as a hand-written tag a router cannot read.

Three sources, highest precedence first::

    endpoints:
      local_server:
        model: openai/qwen3-coder
        api_base: http://127.0.0.1:11800/v1
        capabilities:
          vision: false
          tools: true
          structured_output: true
          reasoning: false
          context: 262144
          max_output: 32768
          modalities_in: [text]
        strict: false

1. the explicit `capabilities:` block on the endpoint,
2. the deprecated capability tags (`tools`, `vision`, `long_context`),
3. the models.dev record the pairing path already fetches.

`None` is the unknown marker on every field. "Known false" is `False`,
"not known" is `None`; there is no separate sentinel and no separate
`unknown` field.

This module deliberately does NOT import `routellm.endpoints` at module
level: `endpoints.py` imports `Capabilities` from here, so the reverse
import would close a cycle. `Endpoint` arrives as a typed argument
under `TYPE_CHECKING` only.
"""

import logging
from typing import TYPE_CHECKING, Optional

from pydantic import BaseModel, model_validator

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from routellm.endpoints import Endpoint
    from routellm.pairing import ModelRecord
    from routellm.requirements import Requirements

logger = logging.getLogger(__name__)

__all__ = [
    "CAPABILITY_KEYS",
    "DECLARED_ONLY",
    "LONG_CONTEXT_TOKENS",
    "RANGE_KEYS",
    "Capabilities",
    "CapabilityQuery",
    "build_tier_index",
    "capabilities_for",
    "catalog_records",
    "from_tags",
    "matches",
    "merge",
    "parse_capability_terms",
    "satisfies",
    "side_capabilities",
    "union",
    "usable_sibling",
]

#: Context window the deprecated `long_context` tag stands for. It is a
#: FLOOR an operator asserts, not a measurement: a tag says "at least
#: this much", and the real number belongs in `capabilities.context`.
LONG_CONTEXT_TOKENS = 200_000

#: Deprecated tag -> the capability field it populates, and its value.
_TAG_ALIASES: dict[str, tuple[str, object]] = {
    "tools": ("tools", True),
    "vision": ("vision", True),
    "long_context": ("context", LONG_CONTEXT_TOKENS),
}

#: Aliases already warned about, one warning per alias per process.
_warned: set[str] = set()

#: Every capability field, in the order the matrix and merge read them.
_FIELDS = (
    "vision",
    "audio",
    "tools",
    "structured_output",
    "reasoning",
    "open_weights",
    "context",
    "max_output",
    "modalities_in",
)

#: Every field `merge` carries. Non-chat modality flags (`embeddings`,
#: `image_generation`, `audio_transcription`, `audio_speech`, `ocr`) are
#: merged but never reported unknown: an endpoint that omits them is
#: assumed to be a chat model, and listing the gap on every one of them
#: would be noise.
_MERGED = (
    *_FIELDS,
    "embeddings",
    "image_generation",
    "audio_transcription",
    "audio_speech",
    "ocr",
)


class Capabilities(BaseModel):
    """What one endpoint can do, with `None` meaning "not known".

    Every field is optional and tri-state: `True` and `False` are both
    knowledge, `None` is its absence. Nothing here is inferred from
    anything else; a field is filled only by a source that states it.

    Attributes
    ----------
    vision : bool, optional
        Whether the endpoint accepts image parts in message content.
    audio : bool, optional
        Whether it accepts audio input parts. Read off `modalities_in`
        (`audio` listed or not) when not stated directly.
    tools : bool, optional
        Whether it accepts tool/function definitions. The catalog
        spells this `tool_call`; both names mean the same thing.
    structured_output : bool, optional
        Whether it honours a `response_format` schema.
    reasoning : bool, optional
        Whether it is a reasoning model.
    open_weights : bool, optional
        Whether its weights are published.
    context : int, optional
        Context window in tokens.
    max_output : int, optional
        Maximum output tokens in one response.
    modalities_in : list[str], optional
        Input modalities the endpoint accepts, e.g. `["text", "image"]`.
    embeddings : bool, optional
        Whether it is an embedding model `POST /v1/embeddings` may call.
        Only the explicit block states it; the catalog does not, and it
        is never listed by `unknown_fields`.
    """

    vision: bool | None = None
    audio: bool | None = None
    tools: bool | None = None
    structured_output: bool | None = None
    reasoning: bool | None = None
    open_weights: bool | None = None
    context: int | None = None
    max_output: int | None = None
    modalities_in: list[str] | None = None
    embeddings: bool | None = None
    image_generation: bool | None = None
    audio_transcription: bool | None = None
    audio_speech: bool | None = None
    ocr: bool | None = None

    @model_validator(mode="after")
    def _audio_from_modalities(self) -> "Capabilities":
        """Fill `audio` from `modalities_in` when it was not stated."""
        if self.audio is None and self.modalities_in is not None:
            self.audio = "audio" in self.modalities_in
        return self

    def unknown_fields(self) -> list[str]:
        """Return the capability names this record cannot answer.

        Returns
        -------
        list[str]
            Field names whose value is `None`, in declaration order.
            The `--capabilities` matrix prints exactly these under its
            "Unknown:" block.
        """
        return [name for name in _FIELDS if getattr(self, name) is None]


def merge(
    explicit: Capabilities | None,
    record: Optional["ModelRecord"],
    tag_derived: Capabilities | None,
) -> Capabilities:
    """Merge the three capability sources, field by field.

    Per field the first non-None of `explicit`, `tag_derived`, `record`
    wins. Tags sit BETWEEN the explicit block and the catalog because a
    hand-written capability tag on a catalogued model is almost always
    a correction to a catalog the operator found wrong; an operator who
    wants to override a tag has the explicit block above it.

    Parameters
    ----------
    explicit : Capabilities, optional
        The endpoint's own `capabilities:` block.
    record : ModelRecord, optional
        Its models.dev record, None when the model maps to no entry.
    tag_derived : Capabilities, optional
        What `from_tags` read out of the deprecated aliases.

    Returns
    -------
    Capabilities
        The merged record, `None` wherever no source knew.
    """
    from_record = _from_record(record)

    values = {}
    for name in _MERGED:
        for source in (explicit, tag_derived, from_record):
            if source is None:
                continue
            value = getattr(source, name)
            if value is not None:
                values[name] = value
                break

    return Capabilities(**values)


def _from_record(record: Optional["ModelRecord"]) -> Capabilities | None:
    """Flatten a catalog record into capabilities, or None when absent.

    The catalog states `tool_call`, `reasoning`, `structured_output`,
    `open_weights`, `context`, `max_output` and `modalities.input`; it
    says nothing about vision directly, which is read off
    `modalities_in` instead.
    """
    if record is None:
        return None

    modalities = list(record.modalities_in or [])
    return Capabilities(
        vision=("image" in modalities) if modalities else None,
        audio=("audio" in modalities) if modalities else None,
        tools=bool(record.tool_call),
        structured_output=bool(record.structured_output),
        reasoning=bool(record.reasoning),
        open_weights=bool(record.open_weights),
        context=record.context,
        max_output=record.max_output,
        modalities_in=modalities or None,
    )


def from_tags(tags: list[str]) -> Capabilities:
    """Read the deprecated capability tags into a typed record.

    `tools` means `tools=True`, `vision` means `vision=True`, and
    `long_context` means `context=LONG_CONTEXT_TOKENS`, a floor rather
    than a measurement. Every other tag is ignored here: tags still
    carry governance, performance and expertise meaning and stay
    selectable with `tag:`.

    Each distinct alias logs ONE DeprecationWarning per process, via a
    module-level warned set, so a registry with twenty tagged endpoints
    does not print twenty lines.

    Parameters
    ----------
    tags : list[str]
        The endpoint's own tags, untouched by this call.

    Returns
    -------
    Capabilities
        Only the fields the aliases state; everything else stays None.
    """
    values: dict[str, object] = {}

    for tag in tags:
        alias = _TAG_ALIASES.get(tag)
        if alias is None:
            continue

        field, value = alias
        values.setdefault(field, value)

        if tag not in _warned:
            _warned.add(tag)
            logger.warning(
                "endpoint tag %r is deprecated; write capabilities: "
                "{%s: %s} instead. It will stop populating capabilities "
                "in the next release.",
                tag,
                field,
                "true" if value is True else value,
            )

    return Capabilities(**values)


def capabilities_for(endpoint: "Endpoint", record: Optional["ModelRecord"]) -> Capabilities:
    """Return one endpoint's merged capabilities.

    The composition of `from_tags` over the endpoint's tags and `merge`
    over its explicit block, those tags, and its catalog record.

    Parameters
    ----------
    endpoint : Endpoint
        The configured or anonymous endpoint.
    record : ModelRecord, optional
        Its models.dev record, None when the model maps to no entry.

    Returns
    -------
    Capabilities
        The merged record, `None` wherever no source knew.
    """
    explicit = getattr(endpoint, "capabilities", None)
    tag_derived = from_tags(getattr(endpoint, "tags", None) or [])
    caps = merge(explicit, record, tag_derived)
    return _apply_transport_limits(caps, getattr(endpoint, "model", None))


#: litellm provider prefixes whose transport drops audio parts. The
#: native Ollama paths read only text and `image_url`; `ollama_chat`
#: additionally raises while counting tokens over an `input_audio`
#: part. An OpenAI-compatible transport (`openai/` with the server's
#: `/v1` base) carries the part through untouched.
_NO_AUDIO_TRANSPORTS = ("ollama/", "ollama_chat/")


def _apply_transport_limits(caps: Capabilities, model: str | None) -> Capabilities:
    """Return `caps` with `audio` forced off for a transport that drops it."""
    if not isinstance(model, str) or not model.startswith(_NO_AUDIO_TRANSPORTS):
        return caps

    if caps.audio:
        logger.warning(
            "endpoint model %s: audio declared, but this transport drops "
            "audio parts; treating it as not audio capable. Use an "
            "OpenAI-compatible route (openai/<model> with the server's "
            "/v1 api_base) for audio.",
            model,
        )
    return caps.model_copy(update={"audio": False})


# ---------------------------------------------------------------------------
# Selector grammar
# ---------------------------------------------------------------------------

#: Boolean capability terms a selector may carry, e.g. `vision:true`.
#: `tools` is an alias of the catalog's `tool_call`; both spellings are
#: answered from `Capabilities.tools`, which already merged the catalog.
CAPABILITY_KEYS = {
    "vision",
    "audio",
    "tools",
    "structured_output",
    "reasoning",
    "open_weights",
    "embeddings",
}

#: Terms only an endpoint's own `capabilities:` block answers, where
#: unset means false rather than unknown: an endpoint that does not say
#: it embeds is a chat model. They never fail for want of knowledge,
#: never need the catalog, and are never reported at risk.
DECLARED_ONLY = frozenset({"embeddings"})

#: Numeric capability terms, spelled `>=N` or `<=N` only.
RANGE_KEYS = {"context", "max_output"}

#: The catalog spelling routellm accepts as an alias of `tools`.
_TOOL_CALL_ALIAS = "tool_call"

_TRUE = {"true", "yes", "1"}
_FALSE = {"false", "no", "0"}


class CapabilityQuery(BaseModel):
    """The capability half of a `select` expression, already parsed.

    Attributes
    ----------
    booleans : dict[str, bool]
        Capability field name to the value the term demands.
    ranges : dict[str, tuple[str, int]]
        Capability field name to an `(op, value)` pair, `op` being
        `">="` or `"<="`.
    modalities_in : list[str]
        Input modalities every candidate must accept, from `input:`.
    """

    booleans: dict[str, bool] = {}
    ranges: dict[str, tuple[str, int]] = {}
    modalities_in: list[str] = []

    def is_empty(self) -> bool:
        """Return whether this query constrains nothing at all."""
        return not (self.booleans or self.ranges or self.modalities_in)

    def keys(self) -> list[str]:
        """Return every capability field this query reads."""
        names = list(self.booleans) + list(self.ranges)
        if self.modalities_in:
            names.append("modalities_in")
        return names


def parse_capability_terms(terms: list[str]) -> CapabilityQuery:
    """Parse routellm's own `key:value` capability terms.

    `hop.aim.parse_query` accepts none of these keys, so they are split
    out of a `select` expression before aim ever sees it. Accepted
    spellings::

        vision:true  tools:false  structured_output:true
        reasoning:true  open_weights:true  embeddings:true
        context:>=200000  max_output:<=8192
        input:image

    Parameters
    ----------
    terms : list[str]
        The capability terms, each already `key:value`.

    Returns
    -------
    CapabilityQuery
        The parsed constraints.

    Raises
    ------
    ValueError
        If a boolean term carries a non-boolean value, a range term
        omits its comparison operator, or a key is not a capability.
    """
    booleans: dict[str, bool] = {}
    ranges: dict[str, tuple[str, int]] = {}
    modalities: list[str] = []

    for term in terms:
        key, _, value = term.partition(":")

        if key == _TOOL_CALL_ALIAS:
            key = "tools"

        if key in CAPABILITY_KEYS:
            booleans[key] = _as_bool(key, value)
        elif key in RANGE_KEYS:
            ranges[key] = _as_range(key, value)
        elif key == "input":
            modalities.append(value)
        else:  # pragma: no cover - the splitter never routes anything else
            raise ValueError(f"Selector term {term!r} is not a capability term.")

    return CapabilityQuery(booleans=booleans, ranges=ranges, modalities_in=modalities)


def _as_bool(key: str, value: str) -> bool:
    """Return a boolean term's value, or raise naming the term."""
    lowered = value.strip().lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ValueError(
        f"Selector term {key}:{value!r} needs a boolean value; write {key}:true or {key}:false."
    )


def _as_range(key: str, value: str) -> tuple[str, int]:
    """Return a range term's `(op, number)`, or raise naming the term.

    A bare `context:200000` is rejected rather than read as equality:
    "exactly this context window" is never what an operator means, and
    silently treating it as `>=` would hide the typo.
    """
    text = value.strip()
    for op in (">=", "<="):
        if text.startswith(op):
            number = text[len(op) :].strip()
            try:
                return op, int(number)
            except ValueError:
                raise ValueError(
                    f"Selector term {key}:{value!r} needs an integer after "
                    f"{op}; write {key}:{op}200000."
                ) from None

    raise ValueError(
        f"Selector term {key}:{value!r} needs a comparison: write "
        f"{key}:>={text or 'N'} or {key}:<={text or 'N'}. A bare "
        f"{key}:N would mean an exact window, which is never the intent."
    )


def matches(caps: Capabilities, query: CapabilityQuery) -> bool:
    """Return whether an endpoint's capabilities satisfy a selector query.

    UNKNOWN FAILS THE TERM here. A candidate whose `vision` is `None`
    does not satisfy `vision:true`. This is the OPPOSITE of the
    request-time default in `satisfies`, deliberately: startup is where
    an operator can see the gap and fix it, `--capabilities` prints
    exactly which endpoint is unknown on which key, and silently
    selecting a model that might not do the job is worse than a clear
    "no candidate matched".

    A `DECLARED_ONLY` term is the exception: unset there is false, so
    `embeddings:false` holds for every endpoint that does not declare
    `embeddings: true`.

    Parameters
    ----------
    caps : Capabilities
        The candidate's merged capabilities.
    query : CapabilityQuery
        The parsed capability terms, all ANDed.

    Returns
    -------
    bool
        Whether every term holds.
    """
    for name, wanted in query.booleans.items():
        value = getattr(caps, name)
        if name in DECLARED_ONLY:
            value = value is True
        if value is not wanted:
            return False

    for name, (op, bound) in query.ranges.items():
        value = getattr(caps, name)
        if value is None:
            return False
        if op == ">=" and value < bound:
            return False
        if op == "<=" and value > bound:
            return False

    if query.modalities_in:
        available = caps.modalities_in
        if available is None:
            return False
        if not set(query.modalities_in).issubset(set(available)):
            return False

    return True


# ---------------------------------------------------------------------------
# Request-time fitness
# ---------------------------------------------------------------------------

#: Requirements in the order `satisfies` checks them, so the name it
#: reports for a side that fails several is stable.
_REQUIREMENT_ORDER = ("vision", "audio", "video", "tools", "structured_output", "context")

#: (endpoint, requirement) pairs whose unknown assumption has been
#: logged. One INFO line per pair per process.
_assumed: set[tuple[str, str]] = set()


def satisfies(
    caps: Capabilities,
    reqs: "Requirements",
    strict: bool,
    name: str = "",
) -> str | None:
    """Return the first requirement a side cannot serve, or None.

    UNKNOWN AT REQUEST TIME serves the request: a `None` capability
    satisfies the requirement unless `strict` is True. This is the
    OPPOSITE of `matches` at selection time, deliberately. Default
    `strict=False` means today's configs, which know nothing about any
    local endpoint, keep routing exactly as they do now; an operator
    who would rather refuse than surprise sets `strict: true` on that
    endpoint. Both behaviours are documented side by side in the
    README.

    `context` is judged only when BOTH `reqs.context_needed` and
    `caps.context` are set: the count is an estimate, and it never
    refuses a request whose endpoint declares no context window.

    Parameters
    ----------
    caps : Capabilities
        The side's merged capabilities.
    reqs : Requirements
        What the request needs.
    strict : bool
        Whether an unknown capability refuses instead of serving.
    name : str, optional
        The side's name, used only in the assumption log line.

    Returns
    -------
    str or None
        The name of the first failed requirement, one of "vision",
        "audio", "tools", "structured_output", "context", or None when the side
        can serve the request.
    """
    for requirement in _REQUIREMENT_ORDER:
        if requirement == "context":
            needed = reqs.context_needed
            window = caps.context
            if needed is not None and window is not None and needed > window:
                return "context"
            continue

        if not getattr(reqs, requirement):
            continue

        if requirement == "video":
            # Listed in `modalities_in` or refused: a leaf that does not
            # say it takes video would drop the part silently.
            if "video" in (caps.modalities_in or []):
                continue
            return requirement

        value = getattr(caps, requirement)
        if value is True:
            continue
        if value is False:
            return requirement

        # Unknown. Audio is fail-closed whatever `strict` says: a leaf
        # that does not declare it would drop the part silently.
        if strict or requirement == "audio":
            return requirement
        _log_assumption(name, requirement)

    return None


def _log_assumption(name: str, requirement: str) -> None:
    """Log, once per (endpoint, requirement), that unknown meant yes."""
    key = (name, requirement)
    if key in _assumed:
        return

    _assumed.add(key)
    logger.info(
        "endpoint %s: %s unknown, assuming it is supported; set "
        "capabilities.%s or strict: true to change that.",
        name or "<unnamed>",
        requirement,
        requirement,
    )


def union(parts: list[Capabilities]) -> Capabilities:
    """Return the optimistic union of several capability records.

    A tier satisfies a requirement if ANY reachable leaf does, so a
    boolean is True when any part says True, False when every part that
    knows says False, and None when no part knows. The numeric fields
    take the largest known value, and `modalities_in` the union of
    every stated list.

    Parameters
    ----------
    parts : list[Capabilities]
        The reachable leaves' capabilities.

    Returns
    -------
    Capabilities
        The union, `None` on every key no part could answer.
    """
    if not parts:
        return Capabilities()

    values: dict[str, object] = {}

    for name in (
        "vision",
        "audio",
        "tools",
        "structured_output",
        "reasoning",
        "open_weights",
        "embeddings",
        "image_generation",
        "audio_transcription",
        "audio_speech",
        "ocr",
    ):
        known = [getattr(part, name) for part in parts if getattr(part, name) is not None]
        if known:
            values[name] = any(known)

    for name in ("context", "max_output"):
        known = [getattr(part, name) for part in parts if getattr(part, name) is not None]
        if known:
            values[name] = max(known)

    modalities: list[str] = []
    for part in parts:
        for modality in part.modalities_in or []:
            if modality not in modalities:
                modalities.append(modality)
    if modalities:
        values["modalities_in"] = modalities

    return Capabilities(**values)


def build_tier_index(
    registry, records: dict[str, "ModelRecord"] | None = None
) -> dict[str, Capabilities]:
    """Return each tier's union over every leaf reachable from it.

    Computed once, bottom-up over the tier graph. Depth is already
    capped at `MAX_TIER_DEPTH` and `_validate_tiers` has already proven
    the graph acyclic, so a plain recursion terminates; there is
    deliberately no second cycle check here.

    Call this AFTER selectors are resolved and the registry has been
    revalidated, so every tier side is a name rather than a policy.

    Parameters
    ----------
    registry : EndpointRegistry
        Registry whose tiers and endpoints are folded.
    records : dict[str, ModelRecord], optional
        Catalog record per endpoint name, when one is available.

    Returns
    -------
    dict[str, Capabilities]
        One entry per tier name.
    """
    records = records or {}
    index: dict[str, Capabilities] = {}

    def _walk(name: str) -> Capabilities:
        if registry.has_group(name):
            return union([_walk(member) for member in registry.group_members(name)])
        if not registry.has_tier(name):
            return capabilities_for(registry.resolve(name), records.get(name))

        cached = index.get(name)
        if cached is not None:
            return cached

        tier = registry.get_tier(name)
        merged = union([_walk(str(tier.strong)), _walk(str(tier.weak))])
        index[name] = merged
        return merged

    for tier_name in registry.tier_names():
        _walk(tier_name)

    return index


def side_capabilities(
    name: str,
    registry,
    tier_index: dict[str, Capabilities],
    records: dict[str, "ModelRecord"] | None = None,
) -> Capabilities:
    """Return the capabilities of one tier side, tier or endpoint.

    A tier name reads the prebuilt index; anything else is resolved as
    an endpoint and merged on the spot.

    Parameters
    ----------
    name : str
        The side, a tier name or an endpoint name.
    registry : EndpointRegistry
        Registry holding both.
    tier_index : dict[str, Capabilities]
        The index `build_tier_index` returned.
    records : dict[str, ModelRecord], optional
        Catalog record per endpoint name.

    Returns
    -------
    Capabilities
        The side's capabilities, optimistic for a tier or a group.
    """
    if registry.has_tier(name):
        return tier_index.get(name, Capabilities())
    if registry.has_group(name):
        return union(
            [
                side_capabilities(member, registry, tier_index, records)
                for member in registry.group_members(name)
            ]
        )

    return capabilities_for(registry.resolve(name), (records or {}).get(name))


def catalog_records(registry, *, offline: bool = False) -> dict[str, "ModelRecord"]:
    """Return the catalog record per endpoint, empty when unavailable.

    Capabilities are an enrichment over what an endpoint already
    declares, so a missing or unreachable catalog degrades to explicit
    blocks rather than failing controller construction. Never raises.

    Parameters
    ----------
    registry : EndpointRegistry
        Registry whose endpoints are looked up.
    offline : bool, optional
        Never fetch the catalog; read the snapshot as it is, whatever its
        age. With none on disk the result is empty. Default False.

    Returns
    -------
    dict[str, ModelRecord]
        Endpoint name to its models.dev record.
    """
    if not registry.names():
        return {}

    try:
        from routellm.pairing import records_for_registry

        return records_for_registry(registry, offline=offline)
    except Exception as exc:
        logger.debug("no catalog records for the capability index: %s", exc)
        return {}


def usable_sibling(
    sibling: str | None,
    reqs: "Requirements",
    check,
) -> bool:
    """Return whether a fallback sibling can serve this request.

    A fallback to a model that cannot take the request is worse than no
    fallback at all: it turns one provider error into two. An empty
    `Requirements` keeps every sibling, which is what makes a plain
    request's fallback chain identical to what it was.

    Parameters
    ----------
    sibling : str, optional
        The candidate fallback, None when there is none.
    reqs : Requirements
        What the request needs.
    check : callable
        `(side, requirements) -> failed requirement name or None`.

    Returns
    -------
    bool
        Whether the sibling stays in the chain.
    """
    if sibling is None or reqs is None or reqs.is_empty():
        return True

    failed = check(sibling, reqs)
    if failed is None:
        return True

    logger.info(
        "fallback %s dropped: it cannot serve this request (%s)",
        sibling,
        failed,
    )
    return False
