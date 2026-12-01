"""The `traffic:` and `canary:` config sections.

```yaml
traffic:
  rules:                      # first match wins; none matching: the tier tree
    - name: code              # optional; recorded as `traffic_rule` on the path
      pattern: "refactor|unit test"   # regex, case-insensitive, on the prompt text
      max_tokens: 4096        # bounds on the request's own `max_tokens`
      strong: cloud_strong    # registry endpoints, not tiers or groups
      weak: local_fast

canary:
  enabled: true
  endpoint: cloud_candidate   # a registry endpoint
  weight: 0.05                # share of requests sent to it first, 0 to 1
```

Both sections are validated against the registry at startup: an unknown
key, a name that is not a registry endpoint, a bad regex or an
out-of-range number refuses to start, naming the rule and the key. A
rule's pair and the canary then go through the same checks as a tier's
sides: the controller's startup walk (`class_tiers.check_class_tiers`,
`strict.check_strict_registry`) and, per request, `Controller._can_serve`
for class, egress gate and capabilities.

A rule names endpoints rather than tiers because its pair is routed
flat: the router picks one side, and a tier there would not be walked.
"""

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from routellm.config import ConfigError
from routellm.quality import CanaryConfig
from routellm.traffic import TrafficManager, TrafficRule


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(None, min_length=1)
    pattern: str | None = Field(None, min_length=1)
    min_tokens: int | None = Field(None, ge=0)
    max_tokens: int | None = Field(None, ge=0)
    strong: str
    weak: str


class _Traffic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rules: list[Any] = Field(default_factory=list)


class _Canary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    endpoint: str | None = Field(None, min_length=1)
    weight: float = Field(0.05, ge=0.0, le=1.0)


def _problems(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc']) or '<section>'}: {err['msg']}"
        for err in exc.errors()
    )


def _section(file_config: dict | None, name: str) -> dict[str, Any] | None:
    raw = (file_config or {}).get(name)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"`{name}:` must be a mapping, got {type(raw).__name__}")
    return raw


def _endpoint(registry, name: str, where: str) -> None:
    """Raise unless `name` is a registry endpoint."""
    if name in registry.names():
        return
    if registry.has_tier(name):
        kind = "a tier; name an endpoint"
    elif registry.has_group(name):
        kind = "a group; name an endpoint"
    else:
        kind = "not a registry endpoint"
    known = ", ".join(registry.names()) or "<none>"
    raise ConfigError(f"{where}: {name!r} is {kind}. Configured endpoints: {known}")


def build_traffic_manager(file_config: dict | None, registry) -> TrafficManager | None:
    """Return the traffic rules the `traffic:` section declares, else None.

    Raises
    ------
    ConfigError
        The section or a rule carries an unknown key; a rule's `strong`
        or `weak` is not a registry endpoint; its `pattern` does not
        compile; `min_tokens` exceeds `max_tokens`; two rules share a
        name. The message names the rule (`traffic.rules[<i>]`, plus
        its name when it has one) and the key.
    """
    raw = _section(file_config, "traffic")
    if raw is None:
        return None
    try:
        section = _Traffic(**raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid `traffic:` section: {_problems(exc)}") from exc

    rules: list[TrafficRule] = []
    seen: set[str] = set()
    for index, entry in enumerate(section.rules):
        where = f"`traffic.rules[{index}]`"
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            where += f" ({entry['name']!r})"
        if not isinstance(entry, dict):
            raise ConfigError(f"{where} must be a mapping, got {type(entry).__name__}")
        try:
            rule = _Rule(**entry)
        except ValidationError as exc:
            raise ConfigError(f"{where}: {_problems(exc)}") from exc
        if rule.name is not None:
            if rule.name in seen:
                raise ConfigError(f"{where}: name: {rule.name!r} is used by an earlier rule")
            seen.add(rule.name)
        if rule.pattern is not None:
            try:
                re.compile(rule.pattern, re.IGNORECASE)
            except re.error as exc:
                raise ConfigError(f"{where}: pattern: invalid regex: {exc}") from None
        if (
            rule.min_tokens is not None
            and rule.max_tokens is not None
            and rule.min_tokens > rule.max_tokens
        ):
            raise ConfigError(
                f"{where}: min_tokens: {rule.min_tokens} exceeds max_tokens {rule.max_tokens}"
            )
        _endpoint(registry, rule.strong, f"{where}: strong")
        _endpoint(registry, rule.weak, f"{where}: weak")
        rules.append(
            TrafficRule(
                name=rule.name,
                pattern=rule.pattern,
                min_tokens=rule.min_tokens,
                max_tokens=rule.max_tokens,
                strong_model=rule.strong,
                weak_model=rule.weak,
            )
        )
    return TrafficManager(rules=rules)


def build_canary_config(file_config: dict | None, registry) -> CanaryConfig | None:
    """Return the canary the `canary:` section declares, else None.

    A section with `enabled: false` still has its keys and its endpoint
    checked, so a disabled canary cannot hide a typo until it is turned
    on; it returns None.

    Raises
    ------
    ConfigError
        An unknown key; `weight` outside 0 to 1; `endpoint` missing
        while enabled, or not a registry endpoint.
    """
    raw = _section(file_config, "canary")
    if raw is None:
        return None
    try:
        section = _Canary(**raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid `canary:` section: {_problems(exc)}") from exc
    if section.endpoint is None:
        if section.enabled:
            raise ConfigError("`canary.endpoint`: required when the canary is enabled")
        return None
    _endpoint(registry, section.endpoint, "`canary.endpoint`")
    if not section.enabled:
        return None
    return CanaryConfig(enabled=True, canary_model=section.endpoint, weight=section.weight)
