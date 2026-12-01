"""Optional test groups: skip when the piece is absent, fail when required.

A test that needs something optional (an extra, a binary, a model) skips
when it is missing, naming what to install. A CI job meant to run such a
group lists it in `ROUTELLM_REQUIRE` (comma-separated group names); for a
listed group the same absence fails the test instead, so the job cannot
pass by skipping. `ROUTELLM_REQUIRE_XRR=1` is an alias for listing `xrr`.

Use `importorskip(module, group)` inside a test or fixture, `absent(group,
reason)` where the check is not an import, or mark a test
`@pytest.mark.needs("<group>")` (the `pairing` and `redact` markers are the
same as `needs("pairing")` and `needs("redact")`).
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from collections.abc import Callable
from types import ModuleType
from typing import NoReturn

import pytest

ENV = "ROUTELLM_REQUIRE"
ENV_XRR = "ROUTELLM_REQUIRE_XRR"

#: Group name -> what to install to run it.
GROUPS: dict[str, str] = {
    "xrr": "the xrr binary, see DEVELOPING.md, 'Cassette tests'",
    "pairing": "pip install -e '.[pairing]'",
    "metrics": "pip install -e '.[metrics]'",
    "telemetry": "pip install -e '.[telemetry]'",
    "adapters": "pip install -e '.[adapter-sdks]'",
    "redact": "pip install -e '.[redact]' plus the spaCy models in docs/redact.md",
    "redact-encrypt": "pip install -e '.[redact-encrypt]'",
    "fit": "pip install -e '.[fit]'",
    "ml": "pip install -e '.[ml]'",
    "state": "pip install -e '.[state]'",
}


def _has(*modules: str) -> Callable[[], bool]:
    def probe() -> bool:
        try:
            return all(importlib.util.find_spec(m) is not None for m in modules)
        except (ImportError, ValueError):
            return False

    return probe


def _pairing() -> bool:
    try:
        from hop import aim  # noqa: F401
    except ImportError:
        return False
    return True


def _redact() -> bool:
    """The `redact` extra and both default spaCy models are present."""
    try:
        import presidio_analyzer  # noqa: F401
        import spacy.util
    except ImportError:
        return False
    from routellm.redact.presidio_adapter import DEFAULT_MODELS

    return all(spacy.util.is_package(m) for m in DEFAULT_MODELS.values())


#: Group name -> probe, for the groups a marker can name.
PROBES: dict[str, Callable[[], bool]] = {
    "pairing": _pairing,
    "metrics": _has("prometheus_client"),
    "telemetry": _has("opentelemetry.sdk"),
    "adapters": _has("anthropic", "cohere", "google.genai", "ollama"),
    "redact": _redact,
    "redact-encrypt": _has("cryptography"),
    "fit": _has("fit"),
    "ml": _has("torch"),
    "state": _has("hop_top_kit.kv"),
}


def requested() -> dict[str, str]:
    """Required group -> the setting that requires it. Unknown names raise."""
    out: dict[str, str] = {}
    for raw in os.environ.get(ENV, "").split(","):
        name = raw.strip()
        if name:
            out[name] = f"{ENV} includes {name!r}"
    if os.environ.get(ENV_XRR) == "1":
        out.setdefault("xrr", f"{ENV_XRR}=1")
    unknown = sorted(set(out) - GROUPS.keys())
    if unknown:
        raise pytest.UsageError(
            f"{ENV}: unknown group(s) {', '.join(unknown)}; known: {', '.join(GROUPS)}"
        )
    return out


def absent(group: str, reason: str) -> NoReturn:
    """Skip, naming what to install; fail instead when `group` is required."""
    message = f"{reason}; to run it: {GROUPS[group]}"
    why = requested().get(group)
    if why:
        pytest.fail(f"{message} (required: {why})", pytrace=False)
    # Reported at the test, as `pytest.importorskip` is, not at this line.
    raise pytest.skip.Exception(message, allow_module_level=True, _use_item_location=True)


def importorskip(module: str, group: str, reason: str | None = None) -> ModuleType:
    """`pytest.importorskip` that fails when `group` is required."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        absent(group, reason or f"needs {module} ({exc})")


def check(group: str) -> None:
    """Skip or fail unless `group`'s probe finds its piece."""
    if not PROBES[group]():
        absent(group, f"needs the optional '{group}' group")
