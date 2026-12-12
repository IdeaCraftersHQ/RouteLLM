"""Strict configuration schema for hierarchical `access:` layers.

Layers resolve in three tiers (`default` -> `groups` or `fallback` -> `user`
or `service`). This module validates the YAML/dict shape at load time; merge
and per-request evaluation live in `routellm.access`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from routellm.config import ConfigError
from routellm.usage_estimate import UsageEstimatorSpec

__all__ = [
    "PRICE_CEILING_FIELDS",
    "RULE_DIMENSIONS",
    "STATIC_FINAL_PATHS",
    "AccessConfig",
    "AccessError",
    "BudgetSpec",
    "DenyRuleSet",
    "LayerSpec",
    "PriceCeiling",
    "RateLimitSpec",
    "RuleItem",
    "RuleSet",
    "parse_access",
]

RULE_DIMENSIONS: tuple[str, ...] = ("providers", "credentials", "models", "classes")

PRICE_CEILING_FIELDS: tuple[str, ...] = (
    "input",
    "output",
    "total",
    "per_image",
    "per_second",
    "per_1m_chars",
    "per_page",
)

STATIC_FINAL_PATHS: frozenset[str] = frozenset(
    {
        "allow.providers",
        "allow.credentials",
        "allow.models",
        "allow.classes",
        "deny.providers",
        "deny.credentials",
        "deny.models",
        "deny.classes",
        "deny.price_over",
        "params",
        "budget",
        "rate_limit",
    }
)


class AccessError(ConfigError):
    """Raised when an `access:` configuration section is invalid."""


def _require_nonneg_finite(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"must be a number, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError("must be finite")
    if num < 0:
        raise ValueError("must be non-negative")
    return num


_NonNegFloat = Annotated[float, BeforeValidator(_require_nonneg_finite)]


def _check_non_empty_list(values: list[Any], field_name: str) -> list[Any]:
    for item in values:
        name = item if isinstance(item, str) else item.id
        if not name.strip():
            raise ValueError(f"{field_name}: empty entry")
    return values


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PriceCeiling(_Strict):
    """Maximum unit price an endpoint may carry before `deny.price_over` blocks it."""

    input: _NonNegFloat | None = None
    output: _NonNegFloat | None = None
    total: _NonNegFloat | None = None
    per_image: _NonNegFloat | None = None
    per_second: _NonNegFloat | None = None
    per_1m_chars: _NonNegFloat | None = None
    per_page: _NonNegFloat | None = None

    @model_validator(mode="after")
    def _at_least_one(self) -> PriceCeiling:
        if all(getattr(self, name) is None for name in PRICE_CEILING_FIELDS):
            fields = ", ".join(PRICE_CEILING_FIELDS)
            raise ValueError(f"price_over: set at least one of {fields}")
        return self


class RuleItem(_Strict):
    """One list entry that carries its own lock: `{id: openrouter/evals, final: true}`."""

    id: StrictStr
    final: StrictBool = False


_RuleEntry = StrictStr | RuleItem


class RuleSet(_Strict):
    """Allow lists across the four access dimensions.

    An entry is a plain name or `{id: <name>, final: true}`; the latter locks
    that one entry against lower layers while the other entries stay overridable.
    """

    providers: list[_RuleEntry] = Field(default_factory=list)
    credentials: list[_RuleEntry] = Field(default_factory=list)
    models: list[_RuleEntry] = Field(default_factory=list)
    classes: list[_RuleEntry] = Field(default_factory=list)

    @field_validator("providers", "credentials", "models", "classes")
    @classmethod
    def _non_empty(cls, value: list[Any], info: Any) -> list[Any]:
        return _check_non_empty_list(value, info.field_name)

    def names(self, dim: str) -> list[str]:
        """Every entry of `dim` by name, locked or not."""
        return [e if isinstance(e, str) else e.id for e in getattr(self, dim)]

    def final_names(self, dim: str) -> frozenset[str]:
        """The entries of `dim` that lock themselves with `final: true`."""
        return frozenset(e.id for e in getattr(self, dim) if not isinstance(e, str) and e.final)


class DenyRuleSet(RuleSet):
    """Deny lists across the four dimensions, plus an optional `price_over` ceiling."""

    price_over: PriceCeiling | None = None


class BudgetSpec(_Strict):
    """Spend, request, or token budget for one period."""

    usd: _NonNegFloat | None = None
    requests: StrictInt | None = Field(default=None, ge=1)
    tokens: StrictInt | None = Field(default=None, ge=1)
    period: Literal["month", "day"] = "month"
    final: StrictBool = False

    @model_validator(mode="after")
    def _at_least_one(self) -> BudgetSpec:
        if self.usd is None and self.requests is None and self.tokens is None:
            raise ValueError("budget: set at least one of usd, requests, tokens")
        return self


class RateLimitSpec(_Strict):
    """Requests-per-minute and/or tokens-per-minute ceiling."""

    rpm: StrictInt | None = Field(default=None, ge=1)
    tpm: StrictInt | None = Field(default=None, ge=1)
    final: StrictBool = False

    @model_validator(mode="after")
    def _at_least_one(self) -> RateLimitSpec:
        if self.rpm is None and self.tpm is None:
            raise ValueError("rate_limit: set at least one of rpm, tpm")
        return self


def _is_valid_final_entry(entry: str) -> bool:
    if entry in STATIC_FINAL_PATHS:
        return True
    if entry.startswith("params."):
        key = entry.removeprefix("params.")
        return bool(key and key.strip())
    return False


class LayerSpec(_Strict):
    """One layer in the access hierarchy (`default`, `fallback`, group, user, or service)."""

    allow: RuleSet = Field(default_factory=RuleSet)
    deny: DenyRuleSet = Field(default_factory=DenyRuleSet)
    params: dict[str, Any] = Field(default_factory=dict)
    budget: BudgetSpec | None = None
    rate_limit: RateLimitSpec | None = None
    final: StrictBool | list[StrictStr] = False

    @model_validator(mode="after")
    def _validate_final(self) -> LayerSpec:
        if isinstance(self.final, list):
            for entry in self.final:
                if not _is_valid_final_entry(entry):
                    raise ValueError(f"final: unknown path {entry!r}")
        return self

    @property
    def final_paths(self) -> frozenset[str]:
        """Effective set of final paths locked by this layer."""
        paths: set[str] = set()
        if self.final is True:
            for dim in RULE_DIMENSIONS:
                if self.allow.names(dim):
                    paths.add(f"allow.{dim}")
                if self.deny.names(dim):
                    paths.add(f"deny.{dim}")
            if self.deny.price_over is not None:
                paths.add("deny.price_over")
            if self.params:
                paths.add("params")
            if self.budget is not None:
                paths.add("budget")
            if self.rate_limit is not None:
                paths.add("rate_limit")
        elif isinstance(self.final, list):
            paths.update(self.final)

        if self.budget is not None and self.budget.final:
            paths.add("budget")
        if self.rate_limit is not None and self.rate_limit.final:
            paths.add("rate_limit")
        return frozenset(paths)

    @property
    def final_param_keys(self) -> frozenset[str]:
        """Parameter keys locked by this layer (`params` or `params.<key>`)."""
        paths = self.final_paths
        keys: set[str] = set(self.params) if "params" in paths else set()
        for path in paths:
            if path.startswith("params."):
                keys.add(path.removeprefix("params."))
        return frozenset(keys)


class AccessConfig(_Strict):
    """Top-level `access:` configuration.

    `on_missing_usage` and `usage_estimator` say what a priced endpoint's
    answer with no usage costs; see `routellm.usage_estimate`.
    """

    on_missing_usage: Literal["estimate", "block", "allow"] = "estimate"
    usage_estimator: UsageEstimatorSpec = Field(default_factory=UsageEstimatorSpec)
    default: LayerSpec | None = None
    fallback: LayerSpec | None = None
    group_order: list[StrictStr] = Field(default_factory=list)
    groups: dict[str, LayerSpec] = Field(default_factory=dict)
    users: dict[str, LayerSpec] = Field(default_factory=dict)
    services: dict[str, LayerSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_structure(self) -> AccessConfig:
        seen: set[str] = set()
        for name in self.group_order:
            if not name.strip():
                raise ValueError("group_order: empty group name")
            if name in seen:
                raise ValueError(f"group_order: duplicate group {name!r}")
            seen.add(name)
        unknown = [name for name in self.group_order if name not in self.groups]
        if unknown:
            listed = ", ".join(repr(n) for n in unknown)
            defined = ", ".join(sorted(self.groups)) or "none"
            raise ValueError(f"group_order: {listed} not defined under groups (defined: {defined})")
        for section_name, mapping in (
            ("groups", self.groups),
            ("users", self.users),
            ("services", self.services),
        ):
            for key in mapping:
                if not key or not key.strip():
                    raise ValueError(f"{section_name}: empty entry name")
        overlap = sorted(set(self.users) & set(self.services))
        if overlap:
            names = ", ".join(repr(n) for n in overlap)
            raise ValueError(f"users and services share names: {names}")
        return self


def _format_errors(source: str, exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return f"{source} " + "; ".join(parts)


def parse_access(raw: Any, source: str = "access:") -> AccessConfig:
    """Parse and strictly validate a raw `access:` mapping.

    Raises
    ------
    AccessError
        On any shape error, unknown key, invalid `final` path, duplicate
        `group_order` entry, or overlapping user/service name.
    """
    if not isinstance(raw, Mapping):
        raise AccessError(f"{source} must be a mapping, got {type(raw).__name__}")
    try:
        return AccessConfig.model_validate(dict(raw))
    except ValidationError as exc:
        raise AccessError(_format_errors(source, exc)) from exc
