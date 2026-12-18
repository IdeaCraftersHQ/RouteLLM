"""Server settings read from the merged config file.

Top-level sections configure what the server builds around the
router: `cache:` (the response cache), `resilience:` (retries,
timeouts, circuit breaker), `embeddings:` (which registry endpoint
embeds prompts), `transforms:` (request transforms), `metrics:`
(the Prometheus endpoint), `quota:` (where per-principal quota
counters are kept) and `state:` (the store runtime state is kept in).
`traffic:` and `canary:` are built against the registry by
`routellm.traffic_config`. All are optional. An absent `cache:` means
no cache at all; an absent `resilience:` keeps the `ResilienceConfig`
defaults.

Unknown keys are refused rather than ignored: a mistyped `ttl:` that
silently kept the default would leave the operator believing a limit is
in force.
"""

import difflib
import os
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from routellm.access import build_access
from routellm.caching import CacheConfig
from routellm.comparison import ComparisonConfig
from routellm.config import ConfigError, require_shape
from routellm.metrics import MetricsConfig
from routellm.quality import CanaryConfig, FineTuneConfig, QualityManager
from routellm.quota import QuotaConfig
from routellm.resilience import ResilienceConfig
from routellm.session_affinity import SessionAffinityConfig
from routellm.state import StateConfig
from routellm.telemetry import TelemetryConfig
from routellm.transform import load_transforms

SERVER_SECTIONS = (
    "cache",
    "resilience",
    "comparison",
    "traces",
    "auth",
    "key_authority",
    "access",
    "credentials",
    "embeddings",
    "transforms",
    "redact",
    "session_affinity",
    "metrics",
    "telemetry",
    "quota",
    "state",
    "traffic",
    "canary",
)

#: Top-level sections other modules own: the registry (`endpoints`, `tiers`,
#: `groups`, `areas`, the `governance` family, the media sections), the intent
#: middleware, the policy and its audit trail, and the quality sidecar.
CORE_SECTIONS = (
    "endpoints",
    "tiers",
    "groups",
    "intents",
    "decision",
    "quality_from",
    "quality_from_override",
    "strict_registry",
    "policy",
    "policy_routing",
    "egress_gates",
    "audit",
    "governance",
    "tag_namespaces",
    "areas",
    "transcriber",
    "video",
    "audio_tokens_per_second",
)

__all__ = [
    "CORE_SECTIONS",
    "SERVER_SECTIONS",
    "build_access",
    "build_cache_config",
    "build_comparison_config",
    "build_embedding_endpoint",
    "build_metrics_config",
    "build_quality_manager",
    "build_quota_config",
    "build_resilience_config",
    "build_session_affinity_config",
    "build_state_config",
    "build_telemetry_config",
    "build_transforms",
    "check_top_level_sections",
]


class _StrictCache(CacheConfig):
    model_config = ConfigDict(extra="forbid")


class _StrictTraces(FineTuneConfig):
    model_config = ConfigDict(extra="forbid")


class _StrictResilience(ResilienceConfig):
    model_config = ConfigDict(extra="forbid")


def check_top_level_sections(
    file_config: dict | None, origins: Mapping[str, Any] | None = None
) -> None:
    """Refuse a top-level section no part of the server reads.

    A top-level key is either a section the server or the registry owns
    (`CORE_SECTIONS`, `SERVER_SECTIONS`) or the name of a registered
    router, whose mapping is that router's own configuration (`mf:`,
    `sw_ranking:`, an extension's entry-point name; the shipped routers are
    valid even when their optional dependencies are not installed). Anything else, such
    as a mistyped `acces:`, would be dropped without a word, leaving the
    operator believing a policy is in force.

    Parameters
    ----------
    file_config : dict, optional
        The merged config.
    origins : mapping, optional
        The file each top-level key came from, named in the message.

    Raises
    ------
    ConfigError
        Naming each unknown key, the file that set it, and the closest
        known section.
    """
    from routellm.controller import GPT_4_AUGMENTED_CONFIG
    from routellm.routers.routers import ROUTER_CLS

    # The built-in defaults name the shipped routers whether or not their
    # optional dependencies are installed, so those names stay valid.
    known = {*CORE_SECTIONS, *SERVER_SECTIONS, *ROUTER_CLS, *GPT_4_AUGMENTED_CONFIG}
    unknown = sorted(str(k) for k in (file_config or {}) if k not in known)
    if not unknown:
        return
    parts = []
    for key in unknown:
        where = (origins or {}).get(key)
        hint = difflib.get_close_matches(key, sorted(known), n=1)
        part = f"`{key}:`"
        if where is not None:
            part += f" (in {where})"
        if hint:
            part += f", did you mean `{hint[0]}:`?"
        parts.append(part)
    raise ConfigError(
        "unknown top-level config section(s): "
        + "; ".join(parts)
        + ". A top-level key is a server section or the name of a registered router; "
        "see config.example.yaml"
    )


def _section(file_config: dict | None, name: str) -> dict[str, Any]:
    raw = (file_config or {}).get(name)
    if raw is None:
        return {}
    return require_shape(raw, f"{name}:")


def _validate(model: type[BaseModel], name: str, raw: dict[str, Any]):
    try:
        return model(**raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<section>'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ConfigError(f"invalid `{name}:` section: {problems}") from exc


def build_cache_config(
    file_config: dict | None, config_path: str | None, resolve_path=None
) -> CacheConfig:
    """Return the cache settings; disabled unless the config enables it.

    Parameters
    ----------
    file_config : dict, optional
        The merged config.
    config_path : str, optional
        The file the config was read from. A relative `db_path` is
        resolved against its directory, never the process CWD, so a
        server started from elsewhere keeps its cache beside its config.
    """
    raw = dict(_section(file_config, "cache"))
    raw.setdefault("enabled", False)
    config = _validate(_StrictCache, "cache", raw)
    from routellm.config import path_resolver

    path = path_resolver(config_path, resolve_path)("cache.db_path", config.db_path)
    return CacheConfig(**{**config.model_dump(), "db_path": os.fspath(path)})


def build_embedding_endpoint(file_config: dict | None) -> str | None:
    """Return the `embeddings.endpoint` name, else None (the endpoint named `embedding`)."""
    raw = _section(file_config, "embeddings")
    unknown = sorted(set(raw) - {"endpoint"})
    if unknown:
        raise ConfigError(f"invalid `embeddings:` section: unknown key(s) {', '.join(unknown)}")
    name = raw.get("endpoint")
    if name is not None and (not isinstance(name, str) or not name):
        raise ConfigError("`embeddings.endpoint` must name a registry endpoint")
    return name


def build_transforms(
    file_config: dict | None, config_path: str | None = None, resolve_path=None
) -> list:
    """Return the request transforms, in order: the redactor, then `transforms:`.

    The redactor is built from a `redact:` section (see
    `routellm.redact.config`) and runs first, so a later transform sees
    placeholders, never the values. Each `transforms:` entry is
    `module:attr`, an entry point name in the `routellm.transforms`
    group, or a mapping with `use:` and `options:`. Neither present:
    none, and the request path is untouched.
    """
    from routellm.redact.config import build_redact_transform

    redactor = build_redact_transform((file_config or {}).get("redact"), config_path, resolve_path)
    chain = load_transforms((file_config or {}).get("transforms"))
    return [redactor, *chain] if redactor is not None else chain


def build_resilience_config(file_config: dict | None) -> ResilienceConfig:
    """Return the resilience settings, field names as in `ResilienceConfig`."""
    config = _validate(_StrictResilience, "resilience", _section(file_config, "resilience"))
    return ResilienceConfig(**config.model_dump())


def build_comparison_config(file_config: dict | None) -> ComparisonConfig:
    """Return the comparison settings; disabled unless the config enables it.

    The model refuses unknown keys itself, so a mistyped `rate:` is an
    error rather than a limit that quietly never applied.
    """
    return _validate(ComparisonConfig, "comparison", _section(file_config, "comparison"))


def build_session_affinity_config(file_config: dict | None) -> SessionAffinityConfig:
    """Return the session affinity settings; disabled unless the config enables it."""
    return _validate(
        SessionAffinityConfig, "session_affinity", _section(file_config, "session_affinity")
    )


def build_metrics_config(file_config: dict | None) -> MetricsConfig:
    """Return the metrics settings; disabled unless the config enables it."""
    return _validate(MetricsConfig, "metrics", _section(file_config, "metrics"))


def build_quota_config(file_config: dict | None) -> QuotaConfig:
    """Return the quota store settings; no path unless the config sets one."""
    return _validate(QuotaConfig, "quota", _section(file_config, "quota"))


def build_state_config(file_config: dict | None) -> StateConfig:
    """Return the state store settings; the memory backend unless the config names another."""
    return _validate(StateConfig, "state", _section(file_config, "state"))


def build_telemetry_config(file_config: dict | None) -> TelemetryConfig:
    """Return the tracing settings; off unless the config enables them."""
    return _validate(TelemetryConfig, "telemetry", _section(file_config, "telemetry"))


def build_quality_manager(
    file_config: dict | None,
    config_path: str | None,
    resolve_path=None,
    canary_config: CanaryConfig | None = None,
) -> QualityManager | None:
    """Return the trace recorder and canary the config asks for, else None.

    Traces are off unless the `traces:` section enables them. The keys are those
    of `FineTuneConfig` (`enabled`, `trace_dir`, `max_files`,
    `max_bytes`). A relative `trace_dir` resolves against the config
    file's directory, never the process CWD.

    Parameters
    ----------
    file_config : dict, optional
        The merged config.
    config_path : str, optional
        The file the config was read from.
    canary_config : CanaryConfig, optional
        The `canary:` section, built by `traffic_config.build_canary_config`.

    Returns
    -------
    QualityManager or None
        None leaves the controller its default, which records nothing
        and has no canary.
    """
    raw = _section(file_config, "traces")
    config = _validate(_StrictTraces, "traces", dict(raw))
    if not config.enabled:
        return QualityManager(canary_config=canary_config) if canary_config else None
    from routellm.config import path_resolver

    path = path_resolver(config_path, resolve_path)("traces.trace_dir", config.trace_dir)
    values = {**config.model_dump(), "trace_dir": os.fspath(path)}
    return QualityManager(canary_config=canary_config, fine_tune_config=FineTuneConfig(**values))
