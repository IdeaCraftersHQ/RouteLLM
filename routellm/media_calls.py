"""Shared non-chat execution engine for image, audio, and OCR routes.

Enforces the same gateway gates as chat and embeddings: addressed-model
check, target resolution, optional decision step, data-class entry-tier
and reach/jurisdiction checks, egress gates, hierarchical `access:`
filtering (providers, credentials, models, `price_over`, multi-key walk
filtering), local-only enforcement for `redact`/`block` classes on raw
binary/document routes, per-key cooldown/breaker/retries, unit/token
pricing, and credential facts.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import litellm
from litellm import UnsupportedParamsError

from routellm import telemetry
from routellm.access_gate import check_addressed_model
from routellm.attempts import Attempts
from routellm.audit import note as audit_note
from routellm.auth import current_principal
from routellm.capabilities import side_capabilities
from routellm.class_tiers import check_entry_tier, reachable_leaves
from routellm.controller import RoutingError, outbound_headers
from routellm.cost import cache_usage, price_tokens, price_units, usage_tokens
from routellm.credentials import endpoint_credential_facts
from routellm.failures import failure_fields, payment_refusal
from routellm.policy import PolicyDenied
from routellm.target_walk import attempt_labels, attempts
from routellm.targets import slot
from routellm.usage_estimate import response_text

logger = logging.getLogger(__name__)

__all__ = [
    "MediaContext",
    "MediaResult",
    "apply_media_params",
    "resolve_media_target",
    "run_media_call",
]

_BINARY_LOCAL_TREATMENTS = frozenset({"redact", "block"})


@dataclass(frozen=True)
class MediaContext:
    """Request-scoped governance context passed into modality runners."""

    declared_class: str | None = None
    principal: Any = None
    attributes: Any = None
    request_id: str | None = None


@dataclass
class MediaResult:
    """Outcome of one served non-chat upstream call, audit- and ledger-ready."""

    response: Any
    endpoint: str
    key: str | None
    provider: str
    credential: str
    path: list[dict[str, Any]]
    tokens_in: int | None
    tokens_out: int | None
    cost_usd: float | None
    usage: Any = None
    _hidden_params: dict[str, Any] = field(default_factory=dict)
    #: Set when the gateway counted the tokens itself (`access.on_missing_usage`).
    estimator: str | None = None


def apply_media_params(
    resolved: Any | None, client_params: Mapping[str, Any], standard_keys: Collection[str]
) -> dict[str, Any]:
    """Layer `resolved.params` and `resolved.final_params` onto `client_params`."""
    out = dict(client_params)
    if resolved is None or not resolved.params:
        return out
    std_over, _ = resolved.apply_params(client_params, standard_keys)
    for key, value in std_over.items():
        out[key] = copy.deepcopy(value)
    return out


def _supports(host: Any, name: str, capability: str) -> bool | None:
    caps = side_capabilities(name, host.endpoints, host._tier_caps, host._catalog_records)
    return getattr(caps, capability, None)


def _filter_capable(host: Any, names: list[str], capability: str) -> list[str]:
    explicit = [n for n in names if _supports(host, n, capability) is True]
    return (
        explicit if explicit else [n for n in names if _supports(host, n, capability) is not False]
    )


def resolve_media_target(host: Any, model: str, capability: str) -> tuple[str | None, list[str]]:
    """Resolve `model` (endpoint, tier, or group) to `(tier or None, candidate_endpoints)`."""
    registry = host.endpoints
    if registry.has_tier(model):
        candidates = _filter_capable(host, list(reachable_leaves(registry, model)), capability)
        if not candidates:
            raise RoutingError(f"tier {model!r} reaches no endpoint supporting {capability}")
        return model, candidates
    if registry.has_group(model):
        candidates = _filter_capable(host, list(registry.group_members(model)), capability)
        if not candidates:
            raise RoutingError(f"group {model!r} has no endpoint supporting {capability}")
        return None, candidates
    if model in registry.names():
        if _supports(host, model, capability) is False:
            raise RoutingError(f"endpoint {model!r} does not support {capability}")
        return None, [model]
    raise RoutingError(f"model {model!r} names no configured tier or endpoint")


def _scope(host: Any, tier: str | None, ctx: MediaContext, decision: Any):
    if host.policy_routing is None:
        return host._request_class(ctx.declared_class, decision), None
    entry = host.policy_routing.config.entry
    sel = host.policy_routing.select(
        None if tier in entry else tier,
        ctx.declared_class,
        decision,
        None,
        ctx.attributes,
        ctx.principal,
    )
    return sel.effective, sel.policy


def _binary_local_denial(
    policy: Any, registry: Any, name: str, data_class: str | None
) -> str | None:
    """Enforce local-only reach on raw binary/document routes for `redact`/`block` classes."""
    if policy is None or data_class is None:
        return None
    spec = policy.classes.get(data_class)
    if spec is None or spec.treatment not in _BINARY_LOCAL_TREATMENTS:
        return None
    leaves = (
        list(reachable_leaves(registry, name)) if registry.has_tier(name) else registry.expand(name)
    )
    for leaf in leaves:
        try:
            reach = registry.resolve(leaf).reach
        except Exception:
            return f"{spec.treatment}:{data_class}:aux_not_local"
        if not reach or not set(reach) <= {"local"}:
            return f"{spec.treatment}:{data_class}:aux_not_local"
    return None


def _media_denial(
    host: Any,
    name: str,
    effective: str | None,
    route_policy: str | None,
    resolved_access: Any | None,
    *,
    binary_local_only: bool,
) -> str | None:
    denial = host._aux_denial(name, effective, route_policy, access=resolved_access)
    if denial is None and binary_local_only:
        denial = _binary_local_denial(host.policy, host.endpoints, name, effective)
    return denial


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _int_opt(val: Any) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _extract_tokens(res: Any) -> tuple[Any, int | None, int | None]:
    usage = _field(res, "usage")
    if usage is None:
        return None, None, None
    tokens_in, tokens_out = usage_tokens(usage)
    if tokens_in is None:
        tokens_in = _int_opt(_field(usage, "input_tokens"))
    if tokens_out is None:
        tokens_out = _int_opt(_field(usage, "output_tokens"))
    return usage, tokens_in, tokens_out


def _compute_cost(
    host: Any,
    endpoint: str,
    usage: Any,
    tokens_in: int | None,
    tokens_out: int | None,
    unit_counts: Mapping[str, int | float] | None,
) -> float | None:
    if unit_counts:
        positive = {k: v for k, v in unit_counts.items() if v and v > 0}
        if positive:
            unit_cost = price_units(endpoint, host.endpoints, **positive)
            if unit_cost is not None:
                return unit_cost
    return price_tokens(
        endpoint,
        tokens_in,
        tokens_out,
        host.endpoints,
        host._catalog_records,
        cache=cache_usage(usage),
    )


def _credential_facts(registry: Any, endpoint_name: str, key_name: str | None) -> tuple[str, str]:
    if registry is None or endpoint_name not in registry.names():
        return "", ""
    endpoint = registry.get(endpoint_name)
    key_obj = endpoint.key_named(key_name) if (key_name is not None and endpoint.keys) else None
    facts = endpoint_credential_facts(endpoint, key_obj)
    return facts.provider or "", facts.credential or ""


def _finish_result(
    host: Any,
    res: Any,
    tier: str | None,
    ep: str,
    key: str | None,
    walk: list[dict[str, Any]],
    labels: Callable[[str, str | None], dict],
    units_fn: Callable[[Any], dict[str, int | float]] | None,
    input_text: str | None = None,
) -> MediaResult:
    entry: dict[str, Any] = {"tier": tier}
    if host.egress_gates is not None and (passed := host.egress_gates.passed(ep)):
        entry["egress_gate"] = {"passed": passed}
    if key is not None:
        entry["key"] = key
    if walk:
        entry["walk"] = [*walk, {"endpoint": ep, **labels(ep, key), "outcome": "served"}]
    path = [entry]
    provider, credential = _credential_facts(host.endpoints, ep, key)
    usage, tokens_in, tokens_out = _extract_tokens(res)
    cost_usd = _compute_cost(
        host, ep, usage, tokens_in, tokens_out, units_fn(res) if units_fn else None
    )
    estimator = None
    estimation = getattr(host, "usage_estimation", None)
    if estimation is not None and cost_usd is None:
        # No unit price counted it and the upstream reported no usage: what the
        # policy says (a route with a text answer counts it, any other prices
        # the input alone).
        settled = estimation.settle(
            host,
            ep,
            tokens_in,
            tokens_out,
            input_text=input_text,
            output_text=response_text(res),
            cache=cache_usage(usage),
        )
        if settled is not None:
            tokens_in, tokens_out = settled.tokens_in, settled.tokens_out
            cost_usd, estimator = settled.cost_usd, settled.estimator
    hidden = {
        "routellm_path": path,
        "routellm_endpoint": ep,
        "routellm_provider": provider,
        "routellm_credential": credential,
    }
    if hasattr(res, "_hidden_params") and isinstance(res._hidden_params, dict):
        res._hidden_params.update(hidden)
    telemetry.routed(path, ep, res, host)
    return MediaResult(
        response=res,
        endpoint=ep,
        key=key,
        provider=provider,
        credential=credential,
        path=path,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=cost_usd,
        usage=usage,
        _hidden_params=hidden,
        estimator=estimator,
    )


async def run_media_call(
    host: Any,
    spec: tuple[str, str, str, bool],
    model: str,
    payload: Mapping[str, Any],
    ctx: MediaContext,
    *,
    prompt_text: str | None = None,
    units_fn: Callable[[Any], dict[str, int | float]] | None = None,
) -> MediaResult:
    """Execute one non-chat call through the full gateway gate, walk, and pricing chain."""
    operation, capability, litellm_fn, binary_local_only = spec
    if ctx.principal is not None:
        current_principal.set(ctx.principal)
    resolved_access = (
        host._resolve_access(ctx.principal) if hasattr(host, "_resolve_access") else None
    )
    if resolved_access is not None and (denial := check_addressed_model(resolved_access, model)):
        raise PolicyDenied(f"{denial}: model {model!r} is not allowed")

    tier, candidates = resolve_media_target(host, model, capability)
    audit_note(entry_tier=tier)
    decision = (
        await host._decide(
            {"messages": [{"role": "user", "content": prompt_text}]}, ctx.declared_class, None
        )
        if prompt_text is not None
        else None
    )
    effective, route_policy = _scope(host, tier, ctx, decision)
    audit_note(effective_class=effective, policy=route_policy)
    telemetry.note(request_id=ctx.request_id, entry_tier=tier, effective_class=effective)

    if host.policy is not None and (tier is not None or effective is None):
        check_entry_tier(host.policy, tier, effective)

    admitted, first_denied = [], None
    for name in candidates:
        denial = _media_denial(
            host,
            name,
            effective,
            route_policy,
            resolved_access,
            binary_local_only=binary_local_only,
        )
        if denial is None:
            admitted.append(name)
        elif first_denied is None:
            first_denied = (name, denial)
    if not admitted:
        ep_name, reason = first_denied or (model, "policy:denied")
        raise PolicyDenied(f"{reason}: {ep_name!r} may not receive this request")

    reqs = SimpleNamespace(data_class=effective, route_policy=route_policy, access=resolved_access)
    labels = attempt_labels(host.endpoints, [])
    walk: list[dict[str, Any]] = []
    last_err: Exception | None = None
    tries = Attempts()
    key_allowed = host._key_allowed(reqs) if hasattr(host, "_key_allowed") else None
    upstream_fn = getattr(litellm, litellm_fn)

    for ep, key in attempts(host, admitted, walk, labels, key_allowed=key_allowed):
        ep_model, api_base, api_key, extra = host._endpoint_call_params(ep, reqs, None, None, key)

        async def _call(
            extra_headers=None, ep_model=ep_model, base=api_base, cred=api_key, extra=extra
        ):
            call = {**extra, **payload}
            ep_headers = call.pop("extra_headers", None)
            host._no_inner_retries(call)
            headers = outbound_headers(telemetry.inject(), ep_headers, extra_headers)
            return await upstream_fn(
                model=ep_model, api_base=base, api_key=cred, extra_headers=headers, **call
            )

        async def _open(_call=_call, ep=ep):
            return await host._request_with_payment(_call, endpoint=ep)

        try:
            span = telemetry.attempt(
                host=host,
                model=ep_model,
                streaming=False,
                messages=None,
                reqs=reqs,
                labels=labels(ep, key),
                operation=operation,
            )
            res = await host.resilience.wrap_acompletion(
                slot(ep, key),
                tries.observe(_open, endpoint=ep, key=key, span=span),
                timeout_ms=host.endpoints.resolve(ep).timeout_ms,
            )
        except UnsupportedParamsError as exc:
            audit_note(walk=walk)
            raise RoutingError(
                f"unsupported parameter for endpoint {ep!r} (model {ep_model!r}): {exc}"
            ) from None
        except Exception as exc:
            exc = payment_refusal(exc) or exc
            logger.warning("%s endpoint %s failed: %s", operation, ep, exc)
            walk.append(
                {
                    "endpoint": ep,
                    **labels(ep, key),
                    "outcome": "failed",
                    "error": type(exc).__name__,
                    **failure_fields(exc),
                }
            )
            last_err = exc
            continue

        return _finish_result(host, res, tier, ep, key, walk, labels, units_fn, prompt_text)

    audit_note(walk=walk)
    host._raise_exhausted(admitted, last_err, [])
    raise RuntimeError(f"no call was made for {operation} model {model!r}")
