"""Build the classifier from the merged config and the endpoint registry."""

from typing import Any

from routellm.decision.classifier import DecisionClassifier
from routellm.decision.config import DecisionConfig
from routellm.decision.llm import create as create_llm
from routellm.decision.plugins import PROVIDER_GROUP, load_entry_point
from routellm.decision.recognizers import SecretsRecognizer, build_recognizer
from routellm.secret_scan import build_scanner

__all__ = ["build_decision", "check_secret_redaction"]

BUILTIN_PROVIDERS = {"llm": create_llm}


def build_decision(file_config: dict | None, registry: Any) -> DecisionClassifier | None:
    """Return the classifier for the `decision:` section, or None without one.

    Raises
    ------
    ValueError
        If the section is malformed, the endpoint is unknown or a tier,
        lacks a `require_tags` tag, or the provider is unknown.
    """
    spec = (file_config or {}).get("decision")
    if not spec:
        return None
    try:
        config = DecisionConfig.model_validate(spec)
    except ValueError as exc:
        raise ValueError(f"decision: {exc}") from exc

    name = config.endpoint
    if registry.has_tier(name):
        raise ValueError(
            f"decision.endpoint: {name!r} is a tier; name a registry endpoint instead."
        )
    if name not in registry.names():
        known = ", ".join(registry.names()) or "<none>"
        raise ValueError(
            f"decision.endpoint: {name!r} is not a registry endpoint. Configured endpoints: {known}"
        )
    missing = [t for t in config.require_tags if t not in registry.get(name).tags]
    if missing:
        raise ValueError(
            f"decision.endpoint {name!r} lacks required tag(s) {', '.join(map(repr, missing))} "
            f"(decision.require_tags); it carries {registry.get(name).tags or 'none'}."
        )

    factory = BUILTIN_PROVIDERS.get(config.provider) or load_entry_point(
        PROVIDER_GROUP, config.provider
    )
    if factory is None:
        raise ValueError(
            f"decision.provider: unknown {config.provider!r} "
            f"(built in: {', '.join(BUILTIN_PROVIDERS)}; others register under {PROVIDER_GROUP})"
        )
    return DecisionClassifier(
        config,
        recognizers=[build_recognizer(r) for r in config.recognizers],
        provider_factory=factory,
    )


def check_secret_redaction(classifier: Any, policy: Any, redact: Any) -> None:
    """Refuse a secret the decision step finds but the redactor would not.

    A `secrets` recognizer whose class has treatment `redact` and may
    leave the host sends its requests out redacted; each matcher it runs
    must then be one `redact.secrets` runs too (same name, same
    definition), or the credential that raised the class goes out as
    written. A config with no `redact:` section is refused elsewhere.

    Raises
    ------
    ValueError
        Naming the recognizer, the class and the matchers not redacted.
    """
    if classifier is None or policy is None or not isinstance(redact, dict):
        return
    redacted = None
    for rec in classifier.recognizers:
        if not isinstance(rec, SecretsRecognizer):
            continue
        rule = policy.classes.get(rec.data_class)
        if rule is None or rule.treatment != "redact" or set(rule.reach) <= {"local"}:
            continue
        if redacted is None:
            scanner = build_scanner(redact.get("secrets"), "redact.secrets")
            redacted = {m.name: m.signature() for m in scanner.matchers}
        missing = [m.name for m in rec.scanner.matchers if redacted.get(m.name) != m.signature()]
        if missing:
            raise ValueError(
                f"decision recognizer {rec.name!r} raises redact class {rec.data_class!r}, which "
                f"may leave the host, but redact.secrets does not redact {', '.join(missing)}; "
                "give `redact.secrets` the same `disable` and `matchers`"
            )
