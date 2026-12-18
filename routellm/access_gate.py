"""Per-request access-layer gating, parameter layering, token estimation, and spend helpers.

Centralizes the glue between `routellm.access` (`AccessResolver`, `ResolvedAccess`),
`routellm.quota`, `routellm.controller`, `routellm.embedding_call`, `routellm.comparison`,
and `routellm.openai_server` so each host module stays small and focused.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from collections.abc import Callable, Mapping
from typing import Any

from routellm.access import ResolvedAccess, current_access
from routellm.class_tiers import reachable_leaves
from routellm.cost import unit_price
from routellm.credentials import endpoint_credential_facts
from routellm.quota import compare_usage
from routellm.quota_store import period_key
from routellm.targets import EndpointKey

__all__ = [
    "PATH_HEADER",
    "STANDARD_CHAT_PARAMS",
    "apply_access_params",
    "attach_credential_hidden_params",
    "check_addressed_model",
    "endpoint_access_denial",
    "estimate_request_tokens",
    "make_key_allowed",
    "path_header",
    "record_compare_spend",
    "resolve_request_access",
]

logger = logging.getLogger(__name__)

#: Response header carrying the compact JSON routing decision path on routed HTTP endpoints.
PATH_HEADER = "x-routellm-path"


def path_header(path: Any) -> dict[str, str]:
    """Return `{x-routellm-path: <compact JSON>}` when `path` is non-empty."""
    return {PATH_HEADER: json.dumps(path, separators=(",", ":"))} if path else {}


#: Standard OpenAI/chat kwargs passed at top level; all other `access.params` go to `extra_body`.
STANDARD_CHAT_PARAMS: frozenset[str] = frozenset(
    {
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "top_p",
        "seed",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "user",
        "top_k",
        "n",
        "reasoning_effort",
        "parallel_tool_calls",
        "response_format",
        "logit_bias",
        "logprobs",
        "top_logprobs",
    }
)


def resolve_request_access(
    access_resolver: Any | None,
    principal: Any | None,
    http_request: Any | None = None,
) -> ResolvedAccess | None:
    """Resolve `ResolvedAccess` for `principal` and bind it to request state and context."""
    resolved = access_resolver.resolve(principal) if access_resolver is not None else None
    key_models = getattr(principal, "allowed_models", None)
    if key_models is not None:
        resolved = replace(resolved or ResolvedAccess(), addressed_models=frozenset(key_models))
    if http_request is not None:
        http_request.state.access = resolved
    current_access.set(resolved)
    return resolved


def _addressed_candidates(model: str) -> tuple[str, ...]:
    names: list[str] = [model]
    if ":" in model:
        tier = model.partition(":")[0]
        if tier and tier not in names:
            names.append(tier)
    elif model.startswith("router-"):
        remainder = model[len("router-") :]
        tail = remainder.rsplit("-", 1)[-1]
        is_threshold = False
        try:
            val = float(tail)
            is_threshold = 0.0 <= val <= 1.0
        except ValueError:
            is_threshold = False
        derived = "default" if is_threshold else remainder
        if derived and derived not in names:
            names.append(derived)
    return tuple(names)


def check_addressed_model(resolved: ResolvedAccess | None, model: str | None) -> str | None:
    """Return `'access:model'` when `resolved` denies the addressed `model`, else None."""
    if resolved is None or not model:
        return None
    if resolved.addressed_models is not None and not (
        set(_addressed_candidates(model)) & resolved.addressed_models
    ):
        return "access:key_model"
    if not resolved.models.admits_any(_addressed_candidates(model)):
        return "access:model"
    return None


def estimate_request_tokens(payload: Any) -> int:
    """Fast, conservative prompt token estimate for TPM admission (never raises)."""
    if payload is None:
        return 0
    if isinstance(payload, str):
        return (len(payload) + 3) // 4 if payload else 0
    if not isinstance(payload, list) or not payload:
        return 0
    first = payload[0]
    if isinstance(first, int) and not isinstance(first, bool):
        return len(payload)
    if isinstance(first, list) and first and isinstance(first[0], int):
        return sum(len(row) for row in payload if isinstance(row, list))
    if isinstance(first, str):
        return sum((len(s) + 3) // 4 for s in payload if isinstance(s, str) and s)

    chars = 0
    for item in payload:
        if not isinstance(item, Mapping):
            chars += len(str(item))
            continue
        content = item.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                    chars += len(part["text"])
        elif content is not None:
            chars += len(str(content))
    return (chars + 3) // 4 if chars else 0


def _single_endpoint_denial(
    resolved: ResolvedAccess,
    registry: Any,
    catalog_records: Mapping[str, Any] | None,
    name: str,
    key: EndpointKey | None = None,
) -> str | None:
    if name not in registry.names():
        return resolved.admits_endpoint(name, model_id=name)
    endpoint = registry.get(name)
    rates = unit_price(name, registry, catalog_records)
    is_free = bool(endpoint.free)

    if key is not None:
        facts = endpoint_credential_facts(endpoint, key)
        return resolved.admits_endpoint(
            name,
            provider=facts.provider,
            credential=facts.credential,
            credential_aliases=facts.aliases,
            model_id=endpoint.model,
            rates=rates,
            is_free=is_free,
        )

    if endpoint.keys:
        reasons = [
            _single_endpoint_denial(resolved, registry, catalog_records, name, key=k)
            for k in endpoint.keys
        ]
        return None if None in reasons else reasons[0]

    facts = endpoint_credential_facts(endpoint, None)
    return resolved.admits_endpoint(
        name,
        provider=facts.provider,
        credential=facts.credential,
        credential_aliases=facts.aliases,
        model_id=endpoint.model,
        rates=rates,
        is_free=is_free,
    )


def endpoint_access_denial(
    resolved: ResolvedAccess | None,
    registry: Any,
    catalog_records: Mapping[str, Any] | None,
    name: str,
    key: EndpointKey | None = None,
) -> str | None:
    """Return an `access:*` denial reason for endpoint/tier/group `name`, or None if admitted."""
    if resolved is None:
        return None
    if key is not None:
        return _single_endpoint_denial(resolved, registry, catalog_records, name, key=key)
    if registry.has_tier(name):
        leaves = list(reachable_leaves(registry, name))
        if not leaves:
            return None
        reasons = [
            _single_endpoint_denial(resolved, registry, catalog_records, leaf) for leaf in leaves
        ]
        return None if None in reasons else reasons[0]
    members = registry.group_members(name)
    if members:
        reasons = [_single_endpoint_denial(resolved, registry, catalog_records, m) for m in members]
        return None if None in reasons else reasons[0]
    return _single_endpoint_denial(resolved, registry, catalog_records, name)


def make_key_allowed(
    resolved: ResolvedAccess | None,
    registry: Any,
    catalog_records: Mapping[str, Any] | None,
) -> Callable[[str, EndpointKey], bool] | None:
    """Return a `target_walk` `key_allowed(ep, key)` predicate for `resolved`, or None."""
    if resolved is None:
        return None

    def _allowed(ep_name: str, key: EndpointKey) -> bool:
        return (
            _single_endpoint_denial(resolved, registry, catalog_records, ep_name, key=key) is None
        )

    return _allowed


def apply_access_params(
    resolved: ResolvedAccess | None,
    request_body: Mapping[str, Any],
    forwarded: dict[str, Any],
) -> dict[str, Any]:
    """Return `forwarded` with `resolved.params` and `resolved.final_params` applied."""
    if resolved is None or not resolved.params:
        return forwarded
    std_over, extra_over = resolved.apply_params(request_body, STANDARD_CHAT_PARAMS)
    if not std_over and not extra_over:
        return forwarded
    out = dict(forwarded)
    out.update(std_over)
    if extra_over:
        existing = out.get("extra_body")
        merged = dict(existing) if isinstance(existing, Mapping) else {}
        merged.update(extra_over)
        out["extra_body"] = merged
    return out


def attach_credential_hidden_params(
    res: Any,
    registry: Any,
    endpoint_name: str | None,
    key_name: str | None = None,
) -> None:
    """Record canonical `routellm_provider` and `routellm_credential` on `res._hidden_params`."""
    if not endpoint_name or registry is None or endpoint_name not in registry.names():
        return
    try:
        endpoint = registry.get(endpoint_name)
        key_obj = endpoint.key_named(key_name) if (key_name is not None and endpoint.keys) else None
        facts = endpoint_credential_facts(endpoint, key_obj)
        res._hidden_params["routellm_provider"] = facts.provider or ""
        res._hidden_params["routellm_credential"] = facts.credential or ""
    except (AttributeError, KeyError, TypeError):
        return


def record_compare_spend(
    quota: Any,
    endpoints: Any,
    principal: Any,
    body: Mapping[str, Any],
    *,
    resolved_access: Any = None,
    reserved_tokens: int = 0,
    admit_minute: int | None = None,
) -> None:
    """Charge a `/v1/compare` response to quota counters and per-model `spend_ledger` rows."""
    tokens_in, tokens_out, total_cost = compare_usage(body)
    quota.charge(
        principal,
        tokens_in,
        tokens_out,
        total_cost,
        resolved_access=resolved_access,
        reserved_tokens=reserved_tokens,
        admit_minute=admit_minute,
        record_spend=False,
    )
    if not (quota.track_spend or resolved_access is not None):
        return
    principal_name = (
        principal if isinstance(principal, str) else getattr(principal, "principal", None)
    )
    if not principal_name:
        return
    groups = () if isinstance(principal, str) else tuple(getattr(principal, "groups", ()) or ())
    kind = "" if isinstance(principal, str) else (getattr(principal, "kind", None) or "")
    period = period_key("month", quota.clock())
    for result in body.get("results") or ():
        if result.get("error") is not None:
            continue
        ep_name = result.get("endpoint")
        metrics = result.get("metrics") or {}
        provider, credential = "", ""
        if ep_name and endpoints is not None and ep_name in endpoints.names():
            facts = endpoint_credential_facts(endpoints.get(ep_name), None)
            provider, credential = facts.provider or "", facts.credential or ""
        try:
            quota.store.record_spend(
                period=period,
                principal=principal_name,
                kind=kind,
                groups=groups,
                provider=provider,
                credential=credential,
                endpoint=ep_name or "",
                tokens_in=metrics.get("prompt_tokens"),
                tokens_out=metrics.get("completion_tokens"),
                cost_usd=metrics.get("cost_usd"),
            )
        except Exception as exc:
            logger.error("compare spend_ledger write failed for %s: %s", principal_name, exc)
