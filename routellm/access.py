"""Hierarchical access layer resolver (`default` -> `groups|fallback` -> `user|service`).

Resolves a caller's effective access view from `AccessConfig`: allow/deny
rules across providers, credentials, models and classes, `deny.price_over`
ceilings, `params` with `group_order` and `final` locks, budgets, and rate
limits. Data-class ceilings (`ClassPolicy`) always dominate and are never
widened by `ResolvedAccess`.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Collection, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from routellm.access_config import (
    PRICE_CEILING_FIELDS,
    RULE_DIMENSIONS,
    AccessConfig,
    BudgetSpec,
    LayerSpec,
    PriceCeiling,
    RateLimitSpec,
    parse_access,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AccessResolver",
    "ResolvedAccess",
    "RuleState",
    "build_access",
    "check_class_ceiling",
    "current_access",
    "warn_undefined_groups",
]

_WILDCARD = "*"


@dataclass(frozen=True)
class RuleState:
    """Resolved allow/deny state for one dimension (`providers`, `credentials`, etc.)."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    final_allow: frozenset[str] = frozenset()
    final_deny: frozenset[str] = frozenset()

    def admits(self, value: str) -> bool:
        """Return whether a single value is admitted."""
        return self.admits_any((value,))

    def admits_any(self, candidates: Iterable[str]) -> bool:
        """Evaluate multiple aliases of one resource (e.g. tier, endpoint, model id)."""
        items = tuple(c for c in candidates if c)
        if any(c in self.final_deny for c in items):
            return False
        if any(c in self.final_allow for c in items):
            return True
        if _WILDCARD in self.final_deny:
            return False
        if _WILDCARD in self.final_allow:
            return True
        if any(c in self.deny for c in items):
            return False
        if any(c in self.allow for c in items):
            return True
        return _WILDCARD not in self.deny


def _merge_rule_peers(layers: list[LayerSpec], dim: str) -> RuleState:
    """Horizontally merge peer layers: allow beats non-final deny; final deny beats all."""
    raw_allow: set[str] = set()
    raw_deny: set[str] = set()
    final_allow: set[str] = set()
    final_deny: set[str] = set()
    allow_key, deny_key = f"allow.{dim}", f"deny.{dim}"

    for layer in layers:
        paths = layer.final_paths
        la, ld = set(layer.allow.names(dim)), set(layer.deny.names(dim))
        raw_allow.update(la)
        raw_deny.update(ld)
        final_allow.update(la if allow_key in paths else layer.allow.final_names(dim))
        final_deny.update(ld if deny_key in paths else layer.deny.final_names(dim))

    if _WILDCARD in final_deny:
        return RuleState(
            deny=frozenset(raw_deny | final_deny),
            final_deny=frozenset(final_deny),
        )

    eff_allow = raw_allow - final_deny
    eff_final_allow = final_allow - final_deny
    eff_deny = set(final_deny) if _WILDCARD in eff_allow else (raw_deny - eff_allow) | final_deny
    return RuleState(
        allow=frozenset(eff_allow),
        deny=frozenset(eff_deny),
        final_allow=frozenset(eff_final_allow),
        final_deny=frozenset(final_deny),
    )


def _apply_rule_tier(upper: RuleState, lower: RuleState) -> RuleState:
    """Vertically apply `lower` over `upper`, honoring upper `final` locks."""
    if _WILDCARD in upper.final_deny:
        eff_allow: set[str] = set()
        eff_fa: set[str] = set()
    else:
        eff_allow = set(lower.allow - upper.final_deny)
        eff_fa = set(lower.final_allow - upper.final_deny)

    if _WILDCARD in upper.final_allow:
        eff_deny: set[str] = set()
        eff_fd: set[str] = set()
    else:
        eff_deny = set(lower.deny - upper.final_allow)
        eff_fd = set(lower.final_deny - upper.final_allow)

    surviving_allow = (
        set(upper.allow & upper.final_allow)
        if _WILDCARD in eff_deny
        else set(upper.allow - eff_deny)
    )
    surviving_deny = (
        set(upper.deny & upper.final_deny)
        if _WILDCARD in eff_allow
        else set(upper.deny - eff_allow)
    )
    return RuleState(
        allow=frozenset(surviving_allow | eff_allow),
        deny=frozenset(surviving_deny | eff_deny),
        final_allow=frozenset(upper.final_allow | eff_fa),
        final_deny=frozenset(upper.final_deny | eff_fd),
    )


def _apply_price_peers(
    limits: dict[str, float], finals: dict[str, float], layers: list[LayerSpec]
) -> None:
    """Merge peer `deny.price_over` (final `min`; non-final `max` when all constrain) vertically."""
    for name in PRICE_CEILING_FIELDS:
        final_vals: list[float] = []
        nonfinal_vals: list[float] = []
        all_set = True
        for layer in layers:
            ceiling = layer.deny.price_over
            val = getattr(ceiling, name) if ceiling is not None else None
            if val is None:
                all_set = False
                continue
            (final_vals if "deny.price_over" in layer.final_paths else nonfinal_vals).append(val)

        if final_vals:
            incoming, is_final = min(final_vals), True
        elif all_set and nonfinal_vals:
            incoming, is_final = max(nonfinal_vals), False
        else:
            continue

        if name in finals:
            finals[name] = limits[name] = min(finals[name], incoming)
        else:
            limits[name] = incoming
            if is_final:
                finals[name] = incoming


def _apply_params_peers(
    params: dict[str, Any], final_params: set[str], layers: list[LayerSpec]
) -> None:
    """Merge ordered peer `params` (first in order wins; final beats non-final) vertically."""
    tier_params: dict[str, Any] = {}
    tier_final: set[str] = set()
    for layer in layers:
        for key in layer.final_param_keys:
            if key not in tier_final:
                tier_final.add(key)
                if key in layer.params:
                    tier_params[key] = copy.deepcopy(layer.params[key])
    for layer in layers:
        for key, val in layer.params.items():
            if key not in tier_params and key not in tier_final:
                tier_params[key] = copy.deepcopy(val)

    for key, val in tier_params.items():
        if key in final_params:
            continue
        params[key] = val
        if key in tier_final:
            final_params.add(key)
    for key in tier_final:
        if key in params:
            final_params.add(key)


def _normalize_budget(layer: LayerSpec | None) -> BudgetSpec | None:
    if layer is None or layer.budget is None:
        return None
    if not layer.budget.final and "budget" in layer.final_paths:
        return layer.budget.model_copy(update={"final": True})
    return layer.budget


def _clamp_opt(upper: Any, lower: Any) -> Any:
    if upper is not None and lower is not None:
        return min(upper, lower)
    return upper if upper is not None else lower


def _apply_budget_tier(base: BudgetSpec | None, layer: LayerSpec | None) -> BudgetSpec | None:
    """Vertically apply `layer.budget` over `base`, clamping when `base.final` is True."""
    incoming = _normalize_budget(layer)
    if incoming is None:
        return base
    if base is None or not base.final:
        return incoming
    period = "day" if (base.period == "day" or incoming.period == "day") else "month"
    return BudgetSpec(
        usd=_clamp_opt(base.usd, incoming.usd),
        requests=_clamp_opt(base.requests, incoming.requests),
        tokens=_clamp_opt(base.tokens, incoming.tokens),
        period=period,
        final=True,
    )


def _apply_rate_limit_peers(
    values: dict[str, int], finals: dict[str, int], layers: list[LayerSpec]
) -> None:
    """Merge peer `rate_limit` (non-final `max`, final `min`) and apply vertically."""
    for name in ("rpm", "tpm"):
        final_vals: list[int] = []
        nonfinal_vals: list[int] = []
        for layer in layers:
            rl = layer.rate_limit
            val = getattr(rl, name) if rl is not None else None
            if val is None:
                continue
            is_final = rl.final or ("rate_limit" in layer.final_paths)  # type: ignore[union-attr]
            (final_vals if is_final else nonfinal_vals).append(val)

        if final_vals:
            incoming, is_final = min(final_vals), True
        elif nonfinal_vals:
            incoming, is_final = max(nonfinal_vals), False
        else:
            continue

        if name in finals:
            finals[name] = values[name] = min(finals[name], incoming)
        else:
            values[name] = incoming
            if is_final:
                finals[name] = incoming


def _rate_value(rates: Any, field_name: str) -> float | None:
    raw = rates.get(field_name) if isinstance(rates, Mapping) else getattr(rates, field_name, None)
    if raw is not None:
        return float(raw)
    if field_name == "total":
        inp, out = _rate_value(rates, "input"), _rate_value(rates, "output")
        if inp is not None and out is not None:
            return inp + out
    return None


def _price_exceeds(ceiling: PriceCeiling, rates: Any | None, *, is_free: bool) -> bool:
    for name in PRICE_CEILING_FIELDS:
        cap = getattr(ceiling, name)
        if cap is None or is_free:
            continue
        if rates is None:
            return True
        actual = _rate_value(rates, name)
        if actual is None or actual > cap:
            return True
    return False


@dataclass(frozen=True)
class ResolvedAccess:
    """Effective access policy resolved for one caller."""

    providers: RuleState = RuleState()
    credentials: RuleState = RuleState()
    models: RuleState = RuleState()
    classes: RuleState = RuleState()
    price_over: PriceCeiling | None = None
    params: dict[str, Any] = field(default_factory=dict)
    final_params: frozenset[str] = frozenset()
    group_budgets: tuple[tuple[str, BudgetSpec], ...] = ()
    own_budget: BudgetSpec | None = None
    rate_limit: RateLimitSpec | None = None
    matched_groups: tuple[str, ...] = ()
    used_fallback: bool = False
    #: Names a key of its own limits the caller to (tier or endpoint); None limits nothing.
    addressed_models: frozenset[str] | None = None

    @property
    def requires_priced_endpoints(self) -> bool:
        """Whether a budget in effect counts spend only, so unpriceable traffic escapes it.

        A budget with `usd` and no `requests` cannot count a request the
        gateway cannot price; such a caller is held to priced endpoints.
        """
        budgets = (self.own_budget, *(spec for _, spec in self.group_budgets))
        return any(b is not None and b.usd is not None and b.requests is None for b in budgets)

    def admits_class(self, data_class: str) -> bool:
        """Return whether `data_class` is admitted by the access layer."""
        return self.classes.admits(data_class)

    def admits_model(
        self,
        addressed: str | None,
        endpoint_name: str | None = None,
        model_id: str | None = None,
    ) -> bool:
        """Return whether the addressed tier/model, endpoint, and model id pass model rules."""
        return self.models.admits_any(c for c in (addressed, endpoint_name, model_id) if c)

    def admits_endpoint(
        self,
        endpoint_name: str,
        *,
        provider: str | None = None,
        credential: str | None = None,
        credential_aliases: Collection[str] = (),
        model_id: str | None = None,
        rates: Any | None = None,
        is_free: bool = False,
    ) -> str | None:
        """Return a denial reason (`access:*`) or None if the endpoint is admitted."""
        if not self.providers.admits_any((provider,) if provider else ()):
            return "access:provider"
        if not self.credentials.admits_any(c for c in (credential, *credential_aliases) if c):
            return "access:credential"
        if not self.admits_model(None, endpoint_name=endpoint_name, model_id=model_id):
            return "access:model"
        if self.price_over is not None and _price_exceeds(self.price_over, rates, is_free=is_free):
            return "access:price"
        if rates is None and not is_free and self.requires_priced_endpoints:
            return "access:budget_unpriced"
        return None

    def apply_params(
        self,
        request_body: Mapping[str, Any],
        standard_keys: Collection[str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Compute `(standard_overrides, extra_body_overrides)` for `request_body`."""
        standard_set = set(standard_keys)
        extra_in = request_body.get("extra_body")
        extra_map = extra_in if isinstance(extra_in, Mapping) else {}
        standard_overrides: dict[str, Any] = {}
        extra_body_overrides: dict[str, Any] = {}

        for key, value in self.params.items():
            is_final = key in self.final_params
            if key in standard_set:
                client_set = key in request_body and request_body[key] is not None
                if is_final or not client_set:
                    standard_overrides[key] = copy.deepcopy(value)
            else:
                client_set = (key in request_body and request_body[key] is not None) or (
                    key in extra_map and extra_map[key] is not None
                )
                if is_final or not client_set:
                    extra_body_overrides[key] = copy.deepcopy(value)
        return standard_overrides, extra_body_overrides


class AccessResolver:
    """Resolves `AccessConfig` into a `ResolvedAccess` for any caller principal."""

    def __init__(self, config: AccessConfig) -> None:
        self.config = config
        self._group_order_idx = {name: i for i, name in enumerate(config.group_order)}
        self._group_decl_idx = {name: i for i, name in enumerate(config.groups)}

    def _ordered_groups(self, caller_groups: Iterable[str]) -> tuple[str, ...]:
        matched = {g for g in caller_groups if g in self.config.groups}
        fallback_rank = len(self._group_order_idx)

        def _sort_key(group: str) -> tuple[int, int]:
            return (self._group_order_idx.get(group, fallback_rank), self._group_decl_idx[group])

        return tuple(sorted(matched, key=_sort_key))

    def _identity_layer(self, name: str | None, kind: str | None) -> LayerSpec | None:
        if name is None:
            return None
        if kind == "service":
            return self.config.services.get(name)
        if kind == "user":
            return self.config.users.get(name)
        return None

    def resolve(self, principal: Any | None) -> ResolvedAccess:
        """Resolve the 3-tier access view for `principal` (or anonymous when None)."""
        name = getattr(principal, "principal", None)
        kind = getattr(principal, "kind", None)
        matched_groups = self._ordered_groups(tuple(getattr(principal, "groups", ()) or ()))

        tier1 = self.config.default
        tier2_peers = [self.config.groups[g] for g in matched_groups]
        tier2_fallback = self.config.fallback if not tier2_peers else None
        tier3 = self._identity_layer(name, kind)

        rules: dict[str, RuleState] = {dim: RuleState() for dim in RULE_DIMENSIONS}
        price_limits: dict[str, float] = {}
        price_finals: dict[str, float] = {}
        params: dict[str, Any] = {}
        final_params: set[str] = set()
        rl_values: dict[str, int] = {}
        rl_finals: dict[str, int] = {}

        def _apply_tier(layers: list[LayerSpec]) -> None:
            if not layers:
                return
            for dim in RULE_DIMENSIONS:
                rules[dim] = _apply_rule_tier(rules[dim], _merge_rule_peers(layers, dim))
            _apply_price_peers(price_limits, price_finals, layers)
            _apply_params_peers(params, final_params, layers)
            _apply_rate_limit_peers(rl_values, rl_finals, layers)

        # Tier 1: default
        _apply_tier([tier1] if tier1 is not None else [])
        own_budget = _normalize_budget(tier1)

        # Tier 2: groups (horizontal peer merge) or fallback
        group_budgets: list[tuple[str, BudgetSpec]] = []
        if tier2_peers:
            _apply_tier(tier2_peers)
            for g_name in matched_groups:
                gb = _normalize_budget(self.config.groups[g_name])
                if gb is not None:
                    group_budgets.append((g_name, gb))
        elif tier2_fallback is not None:
            _apply_tier([tier2_fallback])
            own_budget = _apply_budget_tier(own_budget, tier2_fallback)

        # Tier 3: user or service
        _apply_tier([tier3] if tier3 is not None else [])
        own_budget = _apply_budget_tier(own_budget, tier3)

        price_over = PriceCeiling(**price_limits) if price_limits else None
        rate_limit = (
            RateLimitSpec(
                rpm=rl_values.get("rpm"),
                tpm=rl_values.get("tpm"),
                final=bool(rl_finals),
            )
            if rl_values
            else None
        )
        return ResolvedAccess(
            providers=rules["providers"],
            credentials=rules["credentials"],
            models=rules["models"],
            classes=rules["classes"],
            price_over=price_over,
            params=params,
            final_params=frozenset(final_params),
            group_budgets=tuple(group_budgets),
            own_budget=own_budget,
            rate_limit=rate_limit,
            matched_groups=matched_groups,
            used_fallback=tier2_fallback is not None,
        )


def build_access(file_config: dict[str, Any] | None) -> AccessResolver | None:
    """Build an `AccessResolver` from `file_config['access']`, or None when absent."""
    if file_config is None or file_config.get("access") is None:
        return None
    return AccessResolver(parse_access(file_config["access"], source="access:"))


def warn_undefined_groups(resolver: AccessResolver | None, auth: Any | None) -> None:
    """Warn once per group a key or OIDC mapping names that `access.groups` does not define.

    A group no layer defines configures nothing, so the resolver ignores
    it: a caller whose groups match no defined layer resolves as one with
    no group (`default` -> `fallback` -> identity layer), and one with
    some defined and some undefined groups uses only the defined ones.
    Every group a static key, a trusted-proxy client,
    `auth.oidc.group_ids` or `auth.oidc.user_groups` names is checked
    against the keys of `access.groups` (an empty layer, `name: {}`,
    declares a group that only carries membership). Without `access:`
    nothing is checked.
    """
    if resolver is None or auth is None:
        return
    refs_of = getattr(auth, "group_references", None)
    if refs_of is None:
        return
    defined = resolver.config.groups
    known = ", ".join(sorted(defined)) or "none"
    for where, group in refs_of():
        if group not in defined:
            logger.warning(
                "access: group `%s` (%s) is not defined under access.groups "
                "and is ignored (defined: %s)",
                group,
                where,
                known,
            )


def check_class_ceiling(class_policy: Any, endpoint: Any) -> str | None:
    """Enforce `ClassPolicy` reach, jurisdiction, and vault ceilings on `endpoint`."""
    if class_policy is None:
        return None
    if getattr(class_policy, "refuses_all", False):
        return "policy:vault"
    allowed_reach = set(getattr(class_policy, "reach", ()) or ())
    ep_reach = set(getattr(endpoint, "reach", ()) or ())
    if not ep_reach or not (ep_reach <= allowed_reach):
        return "policy:reach"
    allowed_jur = set(getattr(class_policy, "jur", ()) or ())
    ep_jur = getattr(endpoint, "jur", None)
    if allowed_jur and ep_jur not in allowed_jur:
        return "policy:jur"
    return None


#: Resolved access view for the active request; None when `access:` is unconfigured.
current_access: ContextVar[ResolvedAccess | None] = ContextVar("current_access", default=None)
