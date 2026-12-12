"""What a decision replay reads besides router scores: config, frozen state.

The replay builds a `Controller` from a config and asks it for the shipped
decision. This module holds the parts around that: reading the config and
hashing its bytes, finding the router names the tier tree reaches, listing
the config sections the replay does not carry, reporting the frozen files
(quality sidecar, models.dev snapshot).
"""

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from routellm import pairing
from routellm.config import LoadedConfig, path_resolver
from routellm.endpoints import EndpointRegistry
from routellm.routing import resolve_level

__all__ = [
    "MODEL_CALLING",
    "ReplayConfig",
    "ReplayError",
    "UnscorableRouter",
    "config_from_loaded",
    "config_from_mapping",
    "frozen_sources",
    "not_replayed",
    "router_levels",
    "sha256_hex",
    "with_threshold",
]

#: Sections that put a model call in front of the tier walk when enabled.
MODEL_CALLING = ("intents",)

#: Sections that are on whenever they are present, unless `enabled: false`.
_PRESENT_MEANS_ON = (
    "intents",
    "decision",
    "policy",
    "policy_routing",
    "egress_gates",
    "access",
    "transforms",
    "redact",
    "resilience",
)

#: Sections that are off unless `enabled: true`.
_OFF_UNLESS_ENABLED = ("cache", "comparison", "session_affinity", "canary", "quota")


class ReplayError(ValueError):
    """A replay that cannot run, or cannot run faithfully, with the reason."""


class UnscorableRouter(ReplayError):
    """Routers with no recorded score on any prompt, with the levels that use them."""

    def __init__(self, routers: Mapping[str, tuple[str, ...]]):
        self.routers = dict(routers)
        used = "; ".join(f"{n} (level {', '.join(t)})" for n, t in self.routers.items())
        super().__init__(
            f"no recorded score for router(s): {used}. "
            "Record scores for them or allow partial replay"
        )


@dataclass(frozen=True)
class ReplayConfig:
    """A resolved config and the bytes its hash covers.

    `raw` is the canonical JSON of `data`. `path` is the file the registry
    resolves relative paths against and `resolve_path` the loader's resolver
    (each value against the layer file that set it); `sources` names the layer
    files that were merged.
    """

    data: dict[str, Any]
    raw: bytes
    path: Path | None = None
    resolve_path: Callable[[str, Any], Path] | None = None
    sources: tuple[str, ...] = ()

    @property
    def sha256(self) -> str:
        return sha256_hex(self.raw)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def config_from_mapping(data: Mapping[str, Any]) -> ReplayConfig:
    """A config given as data; its bytes are its canonical JSON."""
    raw = json.dumps(data, sort_keys=True, default=str).encode()
    return ReplayConfig(dict(data), raw, None)


def config_from_loaded(loaded: LoadedConfig) -> ReplayConfig:
    """The config the repo's loader resolved: what a server would run.

    The hash covers the resolved mapping, not any file; the merged layer
    files are named in `sources` and the last one anchors relative paths,
    as `routellm.compare` does.
    """
    base = config_from_mapping(loaded.data or {})
    return ReplayConfig(
        base.data,
        base.raw,
        loaded.layers[-1].path if loaded.layers else None,
        loaded.resolve_path,
        tuple(str(layer.path) for layer in loaded.layers),
    )


def with_threshold(data: Mapping[str, Any], threshold: float) -> dict[str, Any]:
    """A copy of `data` with every tier's threshold replaced by `threshold`."""
    if not 0 <= threshold <= 1:
        raise ReplayError(f"threshold {threshold!r} is outside [0, 1]")
    tiers = {
        name: {**tier, "threshold": threshold} if isinstance(tier, Mapping) else tier
        for name, tier in (data.get("tiers") or {}).items()
    }
    return {**data, "tiers": tiers}


def _on(section: Any, *, default: bool) -> bool:
    if not section:
        return False
    if isinstance(section, Mapping) and "enabled" in section:
        return section["enabled"] is True
    return default


def not_replayed(data: Mapping[str, Any]) -> tuple[str, ...]:
    """`NOT REPLAYED: <name>` for each enabled section the replay does not carry."""
    names = [
        name
        for name in (*_PRESENT_MEANS_ON, *_OFF_UNLESS_ENABLED)
        if _on(data.get(name), default=name in _PRESENT_MEANS_ON)
    ]
    endpoints = data.get("endpoints") or {}
    if any(isinstance(e, Mapping) and e.get("pay") for e in endpoints.values()):
        names.append("payment")
    return tuple(f"NOT REPLAYED: {name}" for name in names)


def model_calling(data: Mapping[str, Any]) -> list[str]:
    """Enabled sections that would call a model before the walk."""
    return [name for name in MODEL_CALLING if _on(data.get(name), default=True)]


def router_levels(
    registry: EndpointRegistry,
    entry: str,
    default_router: str | None,
    default_threshold: float,
) -> dict[str, tuple[str, ...]]:
    """Router name to the tiers that run it, over the tree under `entry`.

    Resolved as the walk resolves it: a tier's own router, else the level
    above, else the controller default.
    """
    if not registry.has_tier(entry):
        known = ", ".join(registry.tier_names()) or "<none>"
        raise ReplayError(f"unknown entry tier {entry!r}. Configured tiers: {known}")
    levels: dict[str, list[str]] = {}

    def visit(name: str, inherited: dict[str, Any], above: frozenset[str]) -> None:
        tier = registry.get_tier(name)
        level = resolve_level(tier.router, tier.threshold, inherited)
        if level["router"] is None:
            raise ReplayError(f"tier {name!r} resolves no router: name one or set a default")
        users = levels.setdefault(level["router"], [])
        if name not in users:
            users.append(name)
        child = {
            **inherited,
            "parent_router": level["router"],
            "parent_threshold": level["threshold"],
        }
        for side in (tier.strong, tier.weak):
            if isinstance(side, str) and registry.has_tier(side) and side not in above:
                visit(side, child, above | {name})

    visit(
        entry,
        {"default_router": default_router, "default_threshold": default_threshold},
        frozenset(),
    )
    return {router: tuple(tiers) for router, tiers in levels.items()}


def frozen_sources(
    data: Mapping[str, Any],
    config_path: Path | None,
    resolve_path: Callable[[str, Any], Path] | None = None,
) -> tuple[dict[str, str] | None, dict[str, Any] | None, float | None]:
    """The quality sidecar and models.dev snapshot the config reads, as files.

    Returns the sidecar's path and SHA-256, the snapshot's path and fetch
    time, and the snapshot's age in seconds (outside the determinism
    record: it changes between runs).
    """
    sidecar = None
    value = data.get("quality_from")
    if value:
        path = Path(path_resolver(config_path, resolve_path)("quality_from", value)).resolve()
        sidecar = {"path": str(path), "sha256": sha256_hex(path.read_bytes())}
    snapshot, age = None, None
    path = pairing.snapshot_path()
    stored = pairing.read_snapshot(path)
    if stored is not None:
        snapshot = {"path": str(path), "fetched_at": stored[0]}
        age = time.time() - stored[0]
    return sidecar, snapshot, age
