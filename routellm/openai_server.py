"""A server that provides OpenAI-compatible RESTful APIs.

Chat Completions (https://platform.openai.com/docs/api-reference/chat) and
Embeddings (https://platform.openai.com/docs/api-reference/embeddings).
"""

import argparse
import asyncio
import contextlib
import functools
import json
import logging
import math
import os
import shlex
import sys
import tempfile
import time
from collections.abc import AsyncGenerator, Callable
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import fastapi
import shortuuid
import uvicorn
from fastapi import Request
from fastapi.concurrency import asynccontextmanager
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from routellm import cache_sweep, telemetry
from routellm.access import current_access, warn_undefined_groups
from routellm.access_gate import (
    apply_access_params,
    check_addressed_model,
    estimate_request_tokens,
    path_header,
    record_compare_spend,
    resolve_request_access,
)
from routellm.adapters import mount_adapters
from routellm.audit import Auditor, build_audit
from routellm.audit_http import Trail, settle
from routellm.auth import (
    ClientNotListed,
    PrincipalResolver,
    bearer_token,
    build_auth,
    current_principal,
)
from routellm.auth_oidc import GroupsOverflowError
from routellm.capabilities import Capabilities, side_capabilities, union
from routellm.chat_request import ChatCompletionRequest
from routellm.comparison import COMPARE_HEADER
from routellm.concurrency import EndpointsSaturated
from routellm.config import ConfigError, layer_summary, load_config, require_shape
from routellm.config_digest import config_digest
from routellm.controller import HOP_HEADER, Controller, RoutingError
from routellm.cost import Ledger, charge_response, stream_charger
from routellm.decision import build_decision
from routellm.decision.build import check_secret_redaction
from routellm.egress_gate import build_egress_gates
from routellm.embedding_call import (
    EmbeddingIncomplete,
    EmbeddingRequest,
    embed,
    embedding_body,
    embedding_prompt,
)
from routellm.endpoints import Endpoint, EndpointRegistry, Tier
from routellm.failures import FirstTokenTimeout
from routellm.hints import TYPESAFE_INSTALL_HINT
from routellm.kv_slots import EXTENSION_PARAMS, QUEUE_WAIT_HEADER, queue_wait_ms, session_of
from routellm.metrics import RequestMetrics, build_metrics, observe_stream_end, unobserved
from routellm.middleware.intent_model_selector import (
    IntentModelMapping,
    IntentModelSelector,
)
from routellm.payment import WALLET_KEY_ENV
from routellm.policy import PolicyDenied, build_policy, check_decision_classes
from routellm.policy_routing import build_policy_routing, current_attributes
from routellm.quota import build_quota
from routellm.reload import (
    RESTART_SECTIONS,
    Reloader,
    ReloadStatus,
    carry_state,
    changed_sections,
    install,
    payment_scope,
)
from routellm.request_class import (
    RequestClassRefusal,
    check_policy_principals,
    current_request_class,
    declare,
)
from routellm.request_fallbacks import FallbackDenied, FallbackInvalid
from routellm.request_fallbacks import requested as requested_fallbacks
from routellm.requirements import _prompt_text
from routellm.resilience import EndpointsCooling
from routellm.routers import embeddings
from routellm.routers.routers import ROUTER_CLS
from routellm.server_config import (
    SERVER_SECTIONS,
    build_access,
    build_cache_config,
    build_comparison_config,
    build_embedding_endpoint,
    build_metrics_config,
    build_quality_manager,
    build_quota_config,
    build_resilience_config,
    build_session_affinity_config,
    build_state_config,
    build_telemetry_config,
    build_transforms,
    check_top_level_sections,
)
from routellm.session_affinity import opted_out
from routellm.state import build_state_store
from routellm.state.base import check_holders
from routellm.stream_guard import StreamFrame, StreamGuard
from routellm.traffic_config import build_canary_config, build_traffic_manager
from routellm.transcription import TranscriptionError
from routellm.transform import TransformError
from routellm.usage_estimate import build_usage_estimation, request_text
from routellm.video import VideoError, has_video
from routellm.warmup import endpoint_models, warm_providers, warm_up

CONTROLLER = None
#: The loaded `policy:` file, or None when the config names none.
POLICY = None
#: The resolved `access:` hierarchy, or None when unconfigured.
ACCESS = None

#: `created` for every listed model: the moment this process came up.
#: The listing is derived from the config, so it never changes while the
#: process lives.
SERVER_START = int(time.time())

#: Endpoint names the implicit `default` tier is built under. Hyphens are
#: reserved for the model-name grammar, so these carry none.
IMPLICIT_STRONG = "implicit_strong"
IMPLICIT_WEAK = "implicit_weak"

#: How to supply something to route into, shared by the two refusals below.
DEFAULT_TIER_HINT = (
    "Define a tier named 'default' under `tiers:` in the config "
    "(config.example.yaml shows one), or pass both --strong-model and "
    "--weak-model."
)

#: Told at startup when there is nothing to route into: no `default`
#: tier in the config and no model flags to derive one from. Every
#: `router-<r>-<thr>` request enters the `default` tier, and no model
#: is ever assumed in its place.
NO_DEFAULT_TIER = (
    "Nothing to route into: the config defines no 'default' tier and "
    "neither --strong-model nor --weak-model was given. " + DEFAULT_TIER_HINT
)


def half_pair(strong_model: str | None, weak_model: str | None) -> str | None:
    """Say which model flag is missing when only one of the two is given.

    One alone cannot form a pair, and no model is ever assumed for the
    other side.

    Returns
    -------
    str or None
        The error naming the missing flag, or None when both or neither
        are given.
    """
    if bool(strong_model) == bool(weak_model):
        return None
    given, missing = (
        ("--strong-model", "--weak-model") if strong_model else ("--weak-model", "--strong-model")
    )
    return (
        f"{given} was given without {missing}: --strong-model and "
        "--weak-model must be given together. " + DEFAULT_TIER_HINT
    )


@dataclass
class ServerSettings:
    """The settings a server app is built from.

    Field names and defaults match the command-line flags, less the ones
    that only concern the process (`--port`, `--workers`,
    `--timeout-worker-healthcheck`, `--verbose`).

    `host` binds nothing here; the runner binds. It is the interface the
    server is told it listens on, so a wider one without `auth:` is
    warned about at startup.
    """

    config: str | None = None
    no_user_config: bool = False
    host: str = "127.0.0.1"
    routers: list[str] = field(default_factory=lambda: ["random"])
    base_url: str | None = None
    api_key: str | None = None
    strong_model: str | None = None
    weak_model: str | None = None
    strict_registry: bool = False
    allow_remote_embeddings: bool = False
    default_threshold: float = 0.5
    payment_provider: str | None = None
    wallet_key_env: str = WALLET_KEY_ENV
    payment_budget: str | None = None
    max_payment: str | None = None
    workers: int = field(default=0, compare=False)

    def __post_init__(self):
        error = half_pair(self.strong_model, self.weak_model)
        if error:
            raise ValueError(error)

    @classmethod
    def from_args(cls, namespace: argparse.Namespace) -> "ServerSettings":
        """The settings a parsed command line describes."""
        return cls(**{f.name: getattr(namespace, f.name) for f in fields(cls)})


#: Settings of the app being served: set by its lifespan, defaults until then.
args = ServerSettings()


def build_registry(
    file_config: dict | None, config_path: str | None = None, resolve_path=None
) -> EndpointRegistry:
    """Build the endpoint registry the server routes against.

    The merged config is the single source for endpoints and tiers, and
    it is discovered rather than named: `--config` is only its highest
    layer. When that config carries no `default` tier and both
    `--strong-model` and `--weak-model` are given, the two are wrapped
    as endpoints and joined into an implicit `default` tier running
    `--routers[0]` at `--default-threshold`, so a flat command line
    still answers a request addressed to `default`.

    A config `default` tier wins, and the flags are then left to the
    flat pair the controller keeps. Neither flag and no config
    `default` derives nothing: no tier is invented, and the lifespan
    refuses to start a server with nothing to route into.

    Parameters
    ----------
    file_config : dict, optional
        The merged config as `load_config` returns it.
    config_path : str, optional
        The file that config was read from. A relative `quality_from:`
        is resolved against its directory, never against the CWD, so a
        server started from elsewhere reads the sidecar the operator
        wrote next to the config.

    Returns
    -------
    EndpointRegistry
        Registry holding the configured endpoints and tiers, plus the
        implicit `default` tier when one was derived.
    """
    registry = EndpointRegistry.from_config(
        file_config or {}, config_path=config_path, resolve_path=resolve_path
    )

    if registry.has_tier("default"):
        logging.info("default tier: from --config")
        if args.strong_model or args.weak_model:
            logging.info(
                "--strong-model/--weak-model ignored for the 'default' tier: "
                "the config defines one. They remain the flat pair."
            )
        return registry

    # Argparse has already rejected exactly one of the two, so either
    # both are set or neither is.
    if not args.strong_model:
        return registry

    added: dict[str, Endpoint] = {}

    # A flag may name a configured endpoint, which already carries its
    # own base URL and credential; only a raw model name needs wrapping.
    sides = {}
    for side, flag, wrapper in (
        ("strong", args.strong_model, IMPLICIT_STRONG),
        ("weak", args.weak_model, IMPLICIT_WEAK),
    ):
        if flag in registry.names():
            sides[side] = flag
            continue
        if registry.strict_registry:
            known = ", ".join(registry.names()) or "<none>"
            raise ValueError(
                f"--{side}-model {flag!r} is not a registry endpoint and "
                f"strict_registry forbids raw model names. Configured "
                f"endpoints: {known}"
            )
        added[wrapper] = Endpoint(name=wrapper, model=flag)
        sides[side] = wrapper

    # Added in place: the registry keeps every setting it was built
    # with, none of which this function has to list.
    default = Tier(
        name="default",
        router=args.routers[0] if args.routers else None,
        threshold=args.default_threshold,
        strong=sides["strong"],
        weak=sides["weak"],
    )
    registry.extend(added, {"default": default})

    logging.info(
        "default tier: implicit, %s/%s at %s over %s",
        args.strong_model,
        args.weak_model,
        args.default_threshold,
        args.routers[0] if args.routers else "<none>",
    )
    return registry


#: Detector backends the `intents:` section may ask for.
INTENT_DETECTORS = ("jev", "litellm")

#: Told to the operator when the typesafe extension is not importable.
#: The install line is shared with the controller, which raises on a
#: tier routing over `jev`.
TYPESAFE_DETECTOR_HINT = (
    f"intents.detector: jev is unavailable. {TYPESAFE_INSTALL_HINT} "
    "Or set intents.detector to litellm."
)


def build_intents(
    file_config: dict | None,
    registry: EndpointRegistry,
) -> IntentModelSelector | None:
    """Build the intent middleware the server routes tiers with.

    Reads the `intents:` key: a `detector` of `jev` or `litellm`, the
    `model` that detector classifies with, a `confidence_floor` the
    Jev detector honours, per-intent `descriptions`, and a `tiers` map
    from intent label to tier name.

    Both detectors need one `IntentModelMapping` per intent, carrying
    its description: the litellm path writes them into its own
    classification prompt, the Jev path turns them into the criteria of
    its single Choice question. The pair on each mapping is never
    consulted: every mapping and the default carry no pair at all, so
    `get_model_pair` returns None and the request walks the tier tree
    the intent chose rather than bypassing it with a flat pair.

    `routellm_typesafe` is imported here rather than at module level,
    so a server whose config names no Jev detector never needs the
    extension installed.

    Parameters
    ----------
    file_config : dict, optional
        The merged config as `load_config` returns it.
    registry : EndpointRegistry
        Registry whose tiers the mapping is checked against.

    Returns
    -------
    IntentModelSelector or None
        The middleware to hand the controller, or None when the config
        carries no `intents:` section.

    Raises
    ------
    ValueError
        If the detector is unknown, the `tiers` mapping is missing or
        empty, or an intent maps to a tier the registry does not carry.
    ImportError
        If `detector: jev` is asked for and the typesafe extension is
        not installed. The message names the install command.
    """
    spec = require_shape((file_config or {}).get("intents") or {}, "intents:")
    if not spec:
        return None

    detector_name = spec.get("detector", "litellm")
    if detector_name not in INTENT_DETECTORS:
        raise ValueError(
            f"Unknown intents.detector: {detector_name}. "
            f"Configured detectors: {', '.join(INTENT_DETECTORS)}"
        )

    intent_tiers = dict(
        require_shape(spec.get("tiers") or {}, "intents.tiers", "a mapping of intent to tier")
    )
    if not intent_tiers:
        raise ValueError(
            "intents: needs a non-empty `tiers` mapping. Without one the "
            "classifier would run on every request and choose nothing."
        )

    for intent, tier in intent_tiers.items():
        if not registry.has_tier(tier):
            known = ", ".join(registry.tier_names()) or "<none>"
            raise ValueError(
                f"Intent {intent!r} maps to unknown tier {tier!r}. Configured tiers: {known}"
            )

    descriptions = dict(spec.get("descriptions") or {})
    model = spec.get("model")

    # No mapping carries a pair: this selector decides a tier and
    # nothing else, and `default_model_pair=None` keeps `get_model_pair`
    # from bypassing the very tree the tier was chosen to enter.
    mappings = [
        IntentModelMapping(
            intent=intent,
            model_pair=None,
            description=descriptions.get(intent, ""),
        )
        for intent in intent_tiers
    ]

    if detector_name == "litellm":
        if not model:
            logging.info(
                "intents.model is unset: intent detection is disabled. Set it to a "
                "registry endpoint name to classify requests."
            )
            return None
        return IntentModelSelector(
            intent_mappings=mappings,
            default_model_pair=None,
            intent_endpoint=_registry_endpoint(registry, model, "intents.model"),
            intent_tiers=intent_tiers,
        )

    # The Jev upstream is a registry endpoint too, so it carries reach
    # and jurisdiction tags like any model call. Checked before the
    # import so a bad config fails the same way with or without the
    # extension installed.
    upstream = _registry_endpoint(registry, spec.get("upstream"), "intents.upstream")

    try:
        from routellm_typesafe.intent_detector import JevIntentDetector
    except ImportError as exc:
        raise ImportError(TYPESAFE_DETECTOR_HINT) from exc

    detector = JevIntentDetector(
        intent_mappings=mappings,
        model=model,
        confidence_floor=spec.get("confidence_floor", 0.5),
        descriptions=descriptions,
        base_url=upstream.api_base,
        upstream=upstream.name,
    )
    return IntentModelSelector(
        intent_mappings=mappings,
        default_model_pair=None,
        intent_detector=detector,
        intent_tiers=intent_tiers,
    )


def _registry_endpoint(registry: EndpointRegistry, name: str | None, key: str):
    """Return the registry endpoint `name`, or raise naming `key`.

    A tier is refused with its own message: classifying needs one
    concrete call target, and a tier is resolved per request.
    """
    if not name:
        raise ValueError(f"{key} must name a registry endpoint; it has no default.")
    if registry.has_tier(name):
        raise ValueError(f"{key}: {name!r} is a tier; name a registry endpoint instead.")
    if name not in registry.names():
        known = ", ".join(registry.names()) or "<none>"
        raise ValueError(
            f"{key}: {name!r} is not a registry endpoint. Configured endpoints: {known}"
        )
    return registry.get(name)


def build_router_config(file_config: dict | None) -> dict | None:
    """Return the router config, with the keys other owners claim removed.

    `endpoints:`, `tiers:` and `groups:` belong to the registry, `intents:` to the
    intent middleware, and `quality_from:` / `quality_from_override:`
    to the sidecar merge. Everything else stays router config. Leaving
    any of them in hands an unknown key to every configured router.

    Parameters
    ----------
    file_config : dict, optional
        The loaded YAML config, or None when `--config` was not given.

    Returns
    -------
    dict or None
        The remaining config, or None when nothing is left, which keeps
        the router defaults.
    """
    router_config = dict(file_config or {})
    for key in (
        "endpoints",
        "tiers",
        "groups",
        "intents",
        "decision",
        "quality_from",
        "quality_from_override",
        "strict_registry",
        "policy",
        "egress_gates",
        "policy_routing",
        *SERVER_SECTIONS,
    ):
        router_config.pop(key, None)
    return router_config or None


def payable_bases_for(endpoints, default_base):
    """Return the base URLs this server's config authorised to charge.

    The scope is read off the registry the server actually routes on,
    so `pay: true` cannot mean one thing to routing and another to the
    wallet. Only endpoints carrying that flag contribute; a config that
    sets it nowhere authorises nothing, and the installed session signs
    no payment at all.

    Parameters
    ----------
    endpoints : EndpointRegistry
        The registry built from the merged config.
    default_base : str or None
        The server's `--base-url`, used by a payable endpoint that
        names no `api_base` of its own.

    Returns
    -------
    list[str]
        The authorised base URLs, empty when no endpoint asked to pay.
    """
    return endpoints.payable_bases(default_base=default_base)


def payment_limits_for(endpoints, max_payment, default_base):
    """Return the per-payment caps this server will enforce.

    Two layers meet here. `--max-payment` is a process-wide ceiling no
    endpoint may exceed, and an endpoint's own `max_payment:` may
    lower it further but never raise it. They are read off the same
    registry the server routes on, so a cap cannot mean one thing to
    routing and another to the wallet.

    Both layers absent leaves the payment library's own per-payment
    default standing. That is deliberately not the same as disabling
    spend controls: an unconfigured deployment keeps a ceiling.

    Parameters
    ----------
    endpoints : EndpointRegistry
        The registry built from the merged config.
    max_payment : str or None
        The `--max-payment` ceiling, as written.
    default_base : str or None
        The server's `--base-url`, used by a payable endpoint that
        names no `api_base` of its own.

    Returns
    -------
    PaymentLimits
        The caps, ready to hand to the session and the controller.
    """
    from routellm.payment.limits import PaymentLimits

    return PaymentLimits(
        global_cap=max_payment,
        per_base=endpoints.payment_caps(default_base=default_base),
    )


def payment_budget_for(payment_budget):
    """Return the cumulative spend ledger this server will enforce.

    A per-payment cap bounds one payment. It says nothing about how
    many payments there are, so any number of requests each under the
    cap spend a multiple of it. `--payment-budget` is the total, and
    one ledger serves both seams a payment can be authorised at.

    What it counts is the *authorised* amount, never a settled one:
    nothing has settled on chain at signing, so a provider that
    challenges but never settles still consumes budget. The count
    therefore under-spends rather than over-spends.

    It is process-wide and held in memory, exactly as `--max-payment`
    is. A restart clears it and the whole budget is available again.

    Parameters
    ----------
    payment_budget : str or None
        The `--payment-budget` total, as written. None means the
        operator set none, which leaves the total unbounded and per-
        payment caps as the only limit. That is not the same as "$0",
        which is a deliberate budget of nothing.

    Returns
    -------
    PaymentBudget or None
        The ledger, or None when no budget was set.
    """
    if payment_budget is None:
        return None

    from routellm.payment.limits import PaymentBudget

    return PaymentBudget(payment_budget)


def state_holders(payment_budget, comparison_config, decision, session_affinity) -> list[str]:
    """Name the state holders this configuration turns on, for `check_holders`.

    Cooldowns and breakers are always on. The rest follow their own
    settings: a payment budget, a comparison or experiment budget, the
    decision step's sticky class floor, session affinity.
    """
    holders = ["cooldowns", "breakers"]
    if payment_budget is not None:
        holders.append("payment_budget")
    if comparison_config.enabled and (
        comparison_config.budget_usd is not None
        or any(e.budget_usd is not None for e in comparison_config.experiments.values())
    ):
        holders.append("comparison_budget")
    if decision is not None and decision.config.sticky.enabled:
        holders.append("sticky_floor")
    if session_affinity.enabled:
        holders.append("sessions")
    return holders


#: Resolver for `auth:`; None leaves the server unauthenticated.
AUTH: PrincipalResolver | None = None
AUDIT: Auditor | None = None

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")

#: Bound on the files one build records for the digest; a resolver kept
#: and called later, per request, never grows the list past it.
MAX_NAMED_FILES = 1024


@dataclass(frozen=True)
class Runtime:
    """Everything the server built from one config, as a request sees it.

    A request takes its runtime once, when it arrives (`runtime`), and
    finishes on it however long it runs: a reload swaps in a new one for
    the requests after it.

    Attributes
    ----------
    controller, policy, auth, audit, quota
        What the request path reads: the router, the loaded `policy:`,
        the key resolver, the auditor and the quota (each None when off).
    embeddings
        Where this config sends prompt embeddings.
    config
        The merged config the runtime was built from.
    fixed
        The sections read only when the app starts (`RESTART_SECTIONS`),
        as the running app has them.
    restart_needed
        Those of them the config changed since: reported, not applied.
    digest
        `config_digest` of what is in force: `config` with the
        restart-only sections as `fixed` has them, the files it names
        that a reload reads again, and the settings; secrets masked.
    payment
        The scope the payment session was installed with.
    state_store
        The process's shared-state store, opened at start and kept by
        every reload.
    """

    controller: Any = None
    policy: Any = None
    auth: PrincipalResolver | None = None
    audit: Auditor | None = None
    quota: Any = None
    access: Any = None
    embeddings: Any = None
    config: dict = field(default_factory=dict)
    fixed: dict = field(default_factory=dict)
    restart_needed: tuple[str, ...] = ()
    digest: str = ""
    payment: tuple = ()
    state_store: Any = None


_REQUEST_RUNTIME: ContextVar[Runtime | None] = ContextVar("routellm_runtime", default=None)


def _live(state=None) -> Runtime:
    """The runtime being served now.

    Read from the module globals, which `_install` sets in one step (and a
    test may set directly), and from the app's state.
    """
    current = getattr(state, "runtime", None) if state is not None else None
    return Runtime(
        controller=CONTROLLER,
        policy=POLICY,
        auth=AUTH,
        audit=AUDIT,
        quota=getattr(state, "quota", None) if state is not None else None,
        access=ACCESS if current is None else current.access,
        embeddings=current.embeddings if current is not None else None,
    )


def runtime(http_request: Request | None = None) -> Runtime:
    """The runtime this request started on; the live one outside a request."""
    taken = _REQUEST_RUNTIME.get()
    if taken is not None:
        return taken
    return _live(http_request.app.state if http_request is not None else None)


class RuntimeSnapshot:
    """ASGI middleware: takes the live runtime once per request and holds it there.

    The globals it reads are swapped by a reload in one step on the event
    loop, and this reads them in one step on the loop, so a request never
    sees half of each config. Its embeddings go where its config says.
    """

    def __init__(self, app, state):
        self.app = app
        self.state = state

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        taken = _live(self.state)
        token = _REQUEST_RUNTIME.set(taken)
        access_token = current_access.set(None)
        try:
            with embeddings.scoped(taken.embeddings):
                await self.app(scope, receive, send)
        finally:
            current_access.reset(access_token)
            _REQUEST_RUNTIME.reset(token)


def build_runtime(
    settings: ServerSettings, previous: Runtime | None = None, opened: list | None = None
) -> Runtime:
    """Build everything the config describes; what a fresh start and a reload both run.

    Every check a start makes is made here, in the same order, so a
    config that would fail to start fails to reload with the same error.
    With `previous` (a reload), what lives for the whole process is
    taken from it rather than opened again: the cache, the payment
    session and budget, and the restart-only sections, whose changes are
    listed in `restart_needed` instead; a router whose build inputs are
    unchanged is taken from it too (`routellm.router_reuse`). Prompt embeddings are configured
    into the `routellm.routers.embeddings` target in scope.

    Raises
    ------
    Exception
        Whatever a failed start raises; nothing global has changed then,
        except at a fresh start, which then fails as it always did.
    """
    # The config is discovered, not named: system, user, project, then
    # ROUTELLM_CONFIG and `--config`, each merged onto the last. The
    # layers that were actually read are logged so a surprising value
    # has a file to blame.
    loaded = load_config(
        explicit=settings.config,
        skip_user=True if settings.no_user_config else None,
    )
    logging.info("config layers %s", layer_summary(loaded))
    # Every file the config names, as it is resolved: those a reload
    # reads again count in the digest (`routellm.config_digest`).
    named_files: list[tuple[str, Path]] = []
    resolve_path = loaded.resolve_path

    def recorded(key: str, value: Any) -> Path:
        path = resolve_path(key, value)
        if len(named_files) < MAX_NAMED_FILES:
            named_files.append((key, path))
        return path

    loaded.resolve_path = recorded

    # `endpoints:` and `tiers:` belong to the registry and `intents:`
    # to the intent middleware; the rest of the merged mapping stays
    # router config, so all three are popped out before the handoff.
    # The winning layer's path resolves a relative `quality_from:`
    # against the file that set it, never against the CWD.
    #
    # The sidecar merge happens inside EndpointRegistry.from_config, so
    # every consumer that builds a registry -- this server and both
    # pairing CLIs -- sees the same measured numbers. Applying it here
    # instead would leave the CLIs explaining a different ordering than
    # the one the server actually routes on.
    file_config = loaded.data
    check_top_level_sections(file_config, getattr(loaded, "origins", None))
    # `--strict-registry` is the flag form of `strict_registry: true`;
    # either turns it on, and the flag cannot turn a config's on off.
    if settings.strict_registry:
        file_config["strict_registry"] = True
    config_origin = str(loaded.layers[-1].path) if loaded.layers else None
    # A policy implies governance and strict_registry, so it loads before
    # the registry is built; a relative path resolves against the file
    # that set it. Any load error stops startup.
    policy = build_policy(file_config, loaded.resolve_path)
    # A loaded policy requires an audit trail: no audit, no startup.
    audit = build_audit(file_config, policy, loaded.resolve_path)
    # Hierarchical access layers (`access:`): strictly validated at startup.
    access = build_access(file_config)
    # None unless policy limits or `access:` require a store.
    quota = build_quota(
        build_quota_config(file_config),
        policy,
        config_origin,
        loaded.resolve_path,
        access=access,
        workers=settings.workers,
    )
    try:
        built = _build_rest(
            settings,
            previous,
            loaded,
            file_config,
            config_origin,
            policy,
            audit,
            quota,
            access,
            opened,
        )
    except BaseException:
        if quota is not None:
            quota.close()
        raise
    if previous is not None and previous.quota is not None and quota is not None:
        # The same counters file stays open once: requests still running
        # on the previous runtime charge the same connection.
        if quota.store.path == previous.quota.store.path:
            quota.store.close()
            quota.store = previous.quota.store
    in_force = {k: v for k, v in built.config.items() if k not in RESTART_SECTIONS}
    in_force.update({k: built.fixed[k].model_dump(mode="json") for k in RESTART_SECTIONS})
    return replace(built, digest=config_digest(in_force, named_files, flags=asdict(settings)))


def _build_rest(
    settings,
    previous,
    loaded,
    file_config,
    config_origin,
    policy,
    audit,
    quota,
    access=None,
    opened=None,
):
    """`build_runtime` from the telemetry section on."""
    fixed = {
        "cache": build_cache_config(file_config, config_origin, loaded.resolve_path),
        "metrics": build_metrics_config(file_config),
        "telemetry": build_telemetry_config(file_config),
        "state": build_state_config(file_config),
    }
    if previous is None:
        telemetry.configure(fixed["telemetry"])
    endpoints = build_registry(file_config, config_origin, loaded.resolve_path)
    intents = build_intents(file_config, endpoints)
    decision = build_decision(file_config, endpoints)
    if policy is not None and decision is not None:
        check_decision_classes(policy, decision.config.data_classes, decision.config.declarable)
        check_secret_redaction(decision, policy, file_config.get("redact"))
    router_config = build_router_config(file_config)

    # Paying a 402 needs the challenge headers, the body and a replay of
    # the request, none of which survive litellm's exception mapper. So
    # the gateway is installed underneath litellm, on its shared async
    # session, and only when a provider and a wallet key are both
    # present -- otherwise litellm keeps its own client untouched.
    #
    # That session is process-global, so the flag alone would make every
    # upstream payable. It is installed after the registry is built
    # precisely so the scope can come from the config: only the base
    # URLs of endpoints carrying `pay: true`, and nothing when none do.
    from routellm.payment.transport import maybe_install_payment_session

    #
    # Authorisation is only half of it. `pay: true` says who may
    # charge, never how much, so the same registry also supplies the
    # per-payment caps -- the `--max-payment` ceiling and each
    # endpoint's own lower one -- and they go to both seams a 402 can
    # be paid at: the session's transport here, and the controller's
    # own retry below.
    limits = payment_limits_for(
        endpoints, max_payment=settings.max_payment, default_base=settings.base_url
    )
    payable = payable_bases_for(endpoints, settings.base_url)
    scope = payment_scope(payable, limits)

    if previous is None:
        # One ledger, built here and handed to both seams. Two would be
        # two budgets, and the process would spend twice what was allowed.
        budget = payment_budget_for(settings.payment_budget)
        gateway = maybe_install_payment_session(
            provider=settings.payment_provider,
            wallet_key=os.environ.get(settings.wallet_key_env or WALLET_KEY_ENV, ""),
            payable_bases=payable,
            limits=limits,
            budget=budget,
        )
    else:
        # The session is process-wide and requests in flight pay through
        # it, so who may charge and how much is fixed while it lives.
        budget = previous.controller.payment_budget
        gateway = previous.controller.payment_gateway
        if gateway is not None and scope != previous.payment:
            raise ConfigError(
                "payments are on and the config changes which endpoints may charge "
                "(`pay:`) or how much (`max_payment:`); that needs a restart"
            )

    auth = build_auth(file_config, config_origin, loaded.resolve_path)
    app_keys = getattr(auth, "app_keys", None)
    if app_keys is not None and audit is not None:
        app_keys.on_event = audit.admin_event
    warn_undefined_groups(access, auth)
    if policy is not None:
        check_policy_principals(policy, auth)
    if auth is None and settings.host not in LOOPBACK_HOSTS:
        logging.warning(
            "listening on %s with no `auth:` configured: anyone who can reach this port can use it",
            settings.host,
        )

    comparison_config = build_comparison_config(file_config)
    session_affinity = build_session_affinity_config(file_config)
    holders = state_holders(budget, comparison_config, decision, session_affinity)
    if previous is None:
        # Built before anything reads it; the check refuses a backend that
        # cannot hold the money or privacy state this config turns on.
        store = build_state_store(
            fixed["state"], config_origin, loaded.resolve_path, holders=holders
        )
        if opened is not None:
            opened.append(store)
    else:
        # One store per process, the one requests in flight use: a reload
        # checks what it turns on against that store's backend.
        store = previous.state_store
        check_holders(holders, store.backend, store.atomic)

    # Both model flags derive a `default` tier when the config has none,
    # so its absence here means neither was given: no model is assumed.
    # Checked last, so a more specific config error above is told first.
    if not endpoints.has_tier("default"):
        raise ValueError(f"{NO_DEFAULT_TIER} Config layers {layer_summary(loaded)}.")

    cache_config, cache = fixed["cache"], None
    if previous is not None:
        # The cache is opened once per process: the new controller is
        # built, and checked, against the one it will actually use.
        cache = previous.controller.cache
        cache_config = cache.config

    controller = Controller(
        routers=settings.routers,
        config=router_config,
        strong_model=settings.strong_model,
        weak_model=settings.weak_model,
        endpoints=endpoints,
        api_base=settings.base_url,
        api_key=settings.api_key,
        progress_bar=True,
        payment_gateway=gateway,
        payment_limits=limits,
        payment_budget=budget,
        default_router=settings.routers[0] if settings.routers else None,
        default_threshold=settings.default_threshold,
        middleware=[intents] if intents else None,
        decision=decision,
        cache_config=cache_config,
        cache=cache,
        resilience_config=build_resilience_config(file_config),
        comparison_config=comparison_config,
        traffic_manager=build_traffic_manager(file_config, endpoints),
        quality_manager=build_quality_manager(
            file_config,
            config_origin,
            loaded.resolve_path,
            canary_config=build_canary_config(file_config, endpoints),
        ),
        strict_registry=endpoints.strict_registry,
        policy=policy,
        egress_gates=build_egress_gates(file_config),
        policy_routing=build_policy_routing(file_config, policy),
        access=access,
        embedding_endpoint=build_embedding_endpoint(file_config),
        allow_remote_embeddings=settings.allow_remote_embeddings,
        transforms=build_transforms(file_config, config_origin, loaded.resolve_path),
        session_affinity=session_affinity,
        state_store=store,
        reuse_routers_of=previous.controller if previous is not None else None,
    )
    # Built here so a tokenizer that cannot load (a missing `tokenizer.json`)
    # stops startup, not the first request that needed it.
    controller.usage_estimation = build_usage_estimation(access, endpoints, loaded.resolve_path)
    if audit is not None:
        audit.resolve = functools.partial(_endpoint_facts, controller)

    restart_needed: tuple[str, ...] = ()
    if previous is not None:
        restart_needed = tuple(k for k in RESTART_SECTIONS if fixed[k] != previous.fixed.get(k))
        fixed = previous.fixed
    return Runtime(
        controller=controller,
        policy=policy,
        auth=auth,
        audit=audit,
        quota=quota,
        access=access,
        embeddings=embeddings.current(),
        config=file_config,
        fixed=fixed,
        restart_needed=restart_needed,
        payment=scope,
        state_store=store,
    )


def _install(app, built: Runtime) -> None:
    """Make `built` the runtime every request from now on starts on.

    One synchronous step on the event loop: no request arriving can see
    part of it. Requests already running keep the runtime they took.
    """
    global CONTROLLER, POLICY, AUTH, AUDIT, ACCESS
    CONTROLLER, POLICY, AUTH, AUDIT, ACCESS = (
        built.controller,
        built.policy,
        built.auth,
        built.audit,
        built.access,
    )
    app.state.quota = built.quota
    app.state.state_store = built.state_store
    app.state.runtime = built
    if built.embeddings is not None:
        embeddings.use_process_wide(built.embeddings)


def _sections_changed(old: Runtime, new: Runtime) -> list[str]:
    """Names of what a reload changes: top-level sections, plus files they name."""
    changed = set(changed_sections(old.config, new.config))
    if new.policy != old.policy:
        changed.add("policy")
    same_keys = getattr(new.auth, "same_keys", None)
    if (new.auth is None) != (old.auth is None) or (
        same_keys is not None and not same_keys(old.auth)
    ):
        changed.add("auth")
    return sorted(changed)


async def reload_config(app) -> bool:
    """Rebuild the config and serve it, or keep serving the old one. True when applied.

    The build runs in a worker thread, so requests keep being served on
    the loop meanwhile; the swap runs on the loop. A rejected config is
    logged with the error a failed start would show, and nothing of it
    is applied.
    """
    previous = app.state.runtime
    settings = app.state.settings
    logger = logging.getLogger("routellm.reload")
    logger.info("config reload: started")

    def build() -> Runtime:
        with embeddings.scoped(embeddings.Target()):
            return build_runtime(settings, previous)

    try:
        built = await asyncio.to_thread(build)
    except Exception as exc:
        logger.error(
            "config reload rejected, still serving the previous config: %s: %s",
            type(exc).__name__,
            exc,
        )
        app.state.reloads.record("rejected")
        return False

    changed = _sections_changed(previous, built)
    carry_state(previous.controller, built.controller)
    metrics = getattr(app.state, "metrics", None)
    if metrics is not None:
        metrics.rebind(built.controller)
    if previous.quota is not None and (
        built.quota is None or built.quota.store is not previous.quota.store
    ):
        # Requests still running may charge it; closed at shutdown.
        app.state.retired.append(previous.quota)
    _install(app, built)
    app.state.reloads.record(
        "restart_required" if built.restart_needed else "applied", digest=built.digest
    )

    logger.info("config reload applied; changed: %s", ", ".join(changed) or "nothing")
    # Families the new config adds are warmed after it is served, in a
    # worker thread: the reload never waits for it, the loop never runs it.
    app.state.provider_warm_up = asyncio.create_task(
        asyncio.to_thread(warm_providers, endpoint_models(built.controller.endpoints))
    )
    if built.restart_needed:
        logger.warning(
            "config reload: %s changed and needs a restart to take effect; "
            "the running settings stay",
            ", ".join(built.restart_needed),
        )
    return True


#: Set by `main` under `--workers`: the file a worker creates when its
#: lifespan fails at startup. uvicorn's parent stops on such a worker but
#: exits 0; the file is how `main` tells that from a clean stop.
STARTUP_FAILURE_ENV = "ROUTELLM_STARTUP_FAILURE_FILE"
#: Exit status of a failed start, the one uvicorn uses for a single process.
STARTUP_FAILURE_EXIT = 3

#: Default for `--timeout-worker-healthcheck`. uvicorn's own default (5 s)
#: is shorter than a worker's start on a busy host: the parent then gives
#: up on a replacement worker and aborts the restart.
WORKER_HEALTHCHECK_TIMEOUT = 30


@asynccontextmanager
async def lifespan(app):
    """Load everything `_serve` loads; record a failed start for `main`."""
    started = False
    try:
        async with _serve(app):
            started = True
            yield
    except BaseException:
        if not started and (marker := os.environ.get(STARTUP_FAILURE_ENV)):
            with contextlib.suppress(OSError):
                Path(marker).touch()
        raise


@asynccontextmanager
async def _serve(app):
    global CONTROLLER, args, AUTH, AUDIT, ACCESS
    args = app.state.settings

    target = embeddings.Target()
    # A store opened by the build is closed here if startup then fails:
    # a file-backed backend holds a handle.
    opened: list = []
    try:
        with embeddings.scoped(target):
            built = build_runtime(args, opened=opened)
        _install(app, built)
        app.state.retired = []
        app.state.ledger = Ledger()
        app.state.reloads = ReloadStatus(built.digest)
        app.state.metrics = build_metrics(
            built.fixed["metrics"], CONTROLLER, ledger=app.state.ledger, reloads=app.state.reloads
        )
    except BaseException:
        for store in opened:
            await store.close()
        app.state.state_store = None
        raise
    reloader = Reloader(lambda: reload_config(app))
    app.state.reloader = reloader
    undo = install(reloader)
    # One per process; the cache, and so its sweeper, outlives a reload.
    app.state.cache_sweeper = cache_sweep.start(built.controller.cache)
    try:
        # litellm's one-time module loading, paid here and not by the
        # first request, whose time-to-first-token cutoff it could trip:
        # the OpenAI path, then each provider family an endpoint uses.
        await warm_up(endpoint_models(built.controller.endpoints))
        yield
    finally:
        if undo is not None:
            undo()
        reloader.cancel()
        await cache_sweep.stop(app.state.cache_sweeper)
        app.state.cache_sweeper = None
        CONTROLLER = None
        AUTH = None
        ACCESS = None
        telemetry.shutdown()
        if AUDIT is not None:
            AUDIT.sink.close()
        AUDIT = None
        if app.state.quota is not None:
            app.state.quota.close()
            app.state.quota = None
        for quota in app.state.retired:
            quota.close()
        app.state.retired = []
        if app.state.state_store is not None:
            await app.state.state_store.close()
            app.state.state_store = None


#: Routes and exception handlers every app built by `create_app` carries.
api = fastapi.APIRouter()
EXCEPTION_HANDLERS: dict[type[Exception], Callable] = {}


def _handles(exc: type[Exception]):
    """Register the decorated function as the handler for `exc`."""

    def register(handler):
        EXCEPTION_HANDLERS[exc] = handler
        return handler

    return register


class Unauthorized(Exception):
    """No bearer key, or one that maps to no principal."""


def require_principal(http_request: Request):
    """Authenticate the caller and expose it as `request.state.principal`.

    A dependency, so it runs before the body is validated. With auth off
    it does nothing and `request.state.principal` is None. The 401 is the
    same for a missing and an unknown key, and never echoes the key.
    """
    return authenticate(http_request, bearer_token(http_request.headers.get("authorization")))


def authenticate(http_request: Request, token: str | None):
    """Resolve `token` to a principal and attach it to the request.

    `require_principal` passes the bearer token; a dialect adapter passes
    whatever credential its dialect carries (an `x-api-key` header, a
    `?key=` parameter). Raises `Unauthorized` when auth is on and the
    token is missing or unknown.
    """
    http_request.state.principal = None
    resolver = runtime(http_request).auth
    if resolver is None:
        return None
    principal = resolver.resolve(token, http_request.headers) if token else None
    if principal is None:
        raise Unauthorized
    http_request.state.principal = principal
    current_principal.set(principal)
    return principal


def _endpoint_facts(controller, name: str) -> tuple[list[str], str | None]:
    """Reach labels and jurisdiction of endpoint `name` under `controller`, for audit events."""
    endpoint = controller.endpoints.resolve(name)
    return sorted(endpoint.reach), endpoint.jur


#: The audited routes, by path, and the `route` their events carry.
AUDITED_ROUTES = {
    "/v1/chat/completions": "chat",
    "/v1/compare": "compare",
    "/v1/embeddings": "embeddings",
}


def _early_trail(request: Request) -> "Trail | None":
    """A trail for a request refused before its handler ran; None off the audited routes."""
    route = AUDITED_ROUTES.get(request.url.path)
    if request.method != "POST" or route is None:
        return None
    return Trail.start(runtime(request).audit, request, None, route)


@_handles(Unauthorized)
async def _unauthorized(request: Request, _exc: Unauthorized) -> JSONResponse:
    response = JSONResponse(
        {"object": "error", "message": "Missing or invalid bearer key"},
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
    )
    return settle(_early_trail(request), response, "refused", 401, "unauthorized")


@_handles(ClientNotListed)
async def _client_not_listed(request: Request, exc: ClientNotListed) -> JSONResponse:
    response = JSONResponse(
        {
            "object": "error",
            "message": f"Header {exc.header} names a client not listed for this key",
        },
        status_code=403,
    )
    return settle(_early_trail(request), response, "refused", 403, "client_not_listed")


@_handles(GroupsOverflowError)
async def _groups_overflow(request: Request, _exc: GroupsOverflowError) -> JSONResponse:
    response = JSONResponse(
        {
            "object": "error",
            "code": "auth_groups_overflow",
            "message": "Caller token signals group claim overflow and has no local group mapping",
        },
        status_code=403,
    )
    return settle(_early_trail(request), response, "refused", 403, "auth:groups_overflow")


@_handles(RequestValidationError)
async def _invalid_request(request: Request, exc: RequestValidationError):
    from fastapi.exception_handlers import request_validation_exception_handler

    response = await request_validation_exception_handler(request, exc)
    return settle(_early_trail(request), response, "refused", 422, "invalid_request")


class ErrorResponse(BaseModel):
    object: str = "error"
    message: str


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0
    completion_tokens: int | None = 0


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Literal["stop", "length"] | None = None


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{shortuuid.random()}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionResponseChoice]
    usage: UsageInfo


def _has_images(messages: Any) -> bool:
    """Whether any message carries an image part."""
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(part, dict) and part.get("type") in ("image_url", "input_image")
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    )


def _has_audio(messages: Any) -> bool:
    """Whether any message carries an audio part."""
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(part, dict) and part.get("type") in ("input_audio", "audio_url")
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    )


def request_summary(request: "ChatCompletionRequest") -> str:
    """One log line describing a request, without any of its content.

    Prompts are the user's data and stay out of the logs: the line holds
    the model name, counts and flags only.
    """
    messages = request.messages
    count = len(messages) if isinstance(messages, list) else 1
    return (
        f"Received request: model={request.model} messages={count} "
        f"tools={bool(request.tools)} images={_has_images(messages)} "
        f"audio={_has_audio(messages)} "
        f"video={has_video(messages)} "
        f"stream={bool(request.stream)}"
    )


def _error_body(request_id: str) -> dict:
    """The only thing a client learns of an upstream failure."""
    return {
        "message": f"Upstream request failed (request id {request_id})",
        "type": "server_error",
        "request_id": request_id,
    }


def _cooling_response(exc: EndpointsCooling, request_id: str) -> JSONResponse:
    """Answer a request whose every candidate is cooling after a rate limit.

    503 with `Retry-After` set to the soonest cooldown end, whole
    seconds rounded up, at least 1. The body is generic; the endpoint
    names and timings stay in the server log under the request id.
    """
    logging.getLogger(__name__).warning(f"Request failed (request id {request_id}): {exc}")
    retry_after = max(1, math.ceil(exc.retry_after))
    return JSONResponse(
        {
            "object": "error",
            "message": f"All upstreams are rate-limited; retry later (request id {request_id})",
            "type": "server_error",
            "request_id": request_id,
        },
        status_code=503,
        headers={"Retry-After": str(retry_after)},
    )


def _saturated_response(exc: EndpointsSaturated, request_id: str) -> JSONResponse:
    """Answer a request whose every candidate was at its concurrency limit.

    503 with `Retry-After`, as a walk of cooling endpoints gets, and
    `"code": "endpoints_saturated"`. The endpoint names stay in the
    server log under the request id.
    """
    logging.getLogger(__name__).warning(f"Request failed (request id {request_id}): {exc}")
    return JSONResponse(
        {
            "object": "error",
            "message": f"All upstreams are at capacity; retry shortly (request id {request_id})",
            "type": "server_error",
            "code": "endpoints_saturated",
            "request_id": request_id,
        },
        status_code=503,
        headers={"Retry-After": str(exc.retry_after)},
    )


def _first_token_response(exc: FirstTokenTimeout, request_id: str) -> JSONResponse:
    """Answer a stream whose last candidate sent no first token in time.

    The status and type of any other exhausted walk (502,
    `server_error`), with the cutoff named in `code` and the message.
    The endpoint and the cutoff value stay in the server log.
    """
    logging.getLogger(__name__).error(f"Request failed (request id {request_id}): {exc}")
    return JSONResponse(
        {
            "object": "error",
            "message": (
                "Upstream sent no first token within the time-to-first-token cutoff "
                f"(request id {request_id})"
            ),
            "type": "server_error",
            "code": "first_token_timeout",
            "request_id": request_id,
        },
        status_code=502,
    )


#: Request header naming the language of any audio in the request.
TRANSCRIBE_LANGUAGE_HEADER = "X-RouteLLM-Transcribe-Language"


def _transcription_failure(exc: TranscriptionError, request_id: str) -> JSONResponse:
    """Answer a failed transcription: a generic message and the request id.

    What the transcriber said stays in the server log under the same id.
    """
    logging.getLogger(__name__).error(
        f"Transcription failed (request id {request_id}): {exc.detail}"
    )
    kind = "invalid_request_error" if exc.status_code < 500 else "server_error"
    return JSONResponse(
        {
            "object": "error",
            "message": f"Audio transcription failed: {exc.public} (request id {request_id})",
            "type": kind,
            "request_id": request_id,
        },
        status_code=exc.status_code,
    )


def _video_failure(exc: VideoError, request_id: str) -> JSONResponse:
    """Answer a failed video preprocessing: a bounded public message and its code.

    What the service said stays in the server log under the same id.
    """
    logging.getLogger(__name__).error(
        f"Video preprocessing failed (request id {request_id}): {exc.detail}"
    )
    kind = "invalid_request_error" if exc.status_code < 500 else "server_error"
    return JSONResponse(
        {
            "object": "error",
            "message": f"Video preprocessing failed: {exc.public[:200]} (request id {request_id})",
            "type": kind,
            "code": exc.code,
            "request_id": request_id,
        },
        status_code=exc.status_code,
    )


async def stream_response(response, request_id: str | None = None, done=None) -> AsyncGenerator:
    """Frame a chunk stream as server-sent events.

    A stream that fails after its first chunk has already sent a 200, so
    the status cannot carry the failure. An `error` event does, and the
    stream then ends without `[DONE]`: a clean terminator would let a
    client take a truncated answer for a complete one.

    The event is generic: a message and a request id. The exception
    itself (which can name the upstream and echo its text) is logged
    server-side under the same id.

    `done(outcome, reason, tokens_in, tokens_out)`, when given, is called
    once as the stream ends: `served`, or `failed` for an upstream error
    or a caller that went away.
    """
    request_id = request_id or shortuuid.uuid()
    guard = StreamGuard(response, request_id, done)
    try:
        async for chunk in response:
            guard.saw(chunk)
            yield f"data: {chunk.model_dump_json()}\n\n"
        guard.ok()
    except Exception as e:
        guard.failed(e)
        yield f"data: {json.dumps({'error': _error_body(request_id)})}\n\n"
        return
    finally:
        await guard.finish()
    yield "data: [DONE]\n\n"


def sse_framing(response, request_id, done, path) -> StreamFrame:
    """The stream framing of `/v1/chat/completions`: server-sent events."""
    return StreamFrame(
        stream_response(response, request_id, done), "text/event-stream", path_header(path)
    )


class LoopDetected(Exception):
    """A request that already carries the hop header."""


def _declare(request: "ChatCompletionRequest", http_request: Request, access_resolved=None):
    """The request's validated declaration, attached to its context; or a refusal."""
    rt = runtime(http_request)
    controller = rt.controller
    classifier = controller.decision.config.data_classes if controller.decision else ()
    principal = http_request.state.principal
    floor = None
    router = controller.policy_routing
    if router is not None:
        # The selected routing policy's floor supplies a class a request
        # did not declare; a policy the caller may not select is refused.
        try:
            floor = router.floor(router.attributes(http_request.headers), principal)
        except PolicyDenied as exc:
            raise RequestClassRefusal(exc.status, str(exc)) from None
    rc = declare(
        http_request.headers,
        request.metadata,
        principal,
        rt.policy,
        classifier,
        floor,
        access_resolved=access_resolved,
    )
    http_request.state.request_class = rc
    current_request_class.set(rc)
    return rc


def _attributes(http_request: Request):
    """The request's routing attributes, attached to its context; None without policy routing.

    Read from headers only and never forwarded: no header is copied upstream.
    """
    router = runtime(http_request).controller.policy_routing
    if router is None:
        return None
    attrs = router.attributes(http_request.headers)
    http_request.state.attributes = attrs
    current_attributes.set(attrs)
    return attrs


def _fallback_refusal(exc: FallbackDenied | FallbackInvalid) -> JSONResponse:
    """A refused request fallback list: 400 malformed or unknown, 403 not allowed."""
    return JSONResponse(ErrorResponse(message=str(exc)).model_dump(), status_code=exc.status)


def _class_refusal(exc: RequestClassRefusal) -> JSONResponse:
    return JSONResponse(ErrorResponse(message=str(exc)).model_dump(), status_code=exc.status)


def _admit(
    http_request: Request,
    trail: "Trail | None",
    request_id: str,
    *,
    resolved_access=None,
    estimated_tokens: int = 0,
):
    """None when the caller's quota admits the request; else the settled refusal."""
    quota = runtime(http_request).quota
    if quota is None:
        return None
    http_request.state.admit_minute = int(quota.clock() // 60)
    http_request.state.reserved_tokens = estimated_tokens
    refusal = quota.admit(
        http_request.state.principal,
        resolved_access=resolved_access,
        estimated_tokens=estimated_tokens,
    )
    if refusal is None:
        return None
    metrics = http_request.app.state.metrics
    if metrics is not None:
        metrics.quota_refusals.labels(reason=refusal.reason.removeprefix("quota:")).inc()
    limited = refusal.status == 429
    response = JSONResponse(
        {
            "object": "error",
            "message": f"{refusal.message} (request id {request_id})",
            "type": "rate_limit_error" if limited else "server_error",
            "code": refusal.reason.replace(":", "_"),
            "request_id": request_id,
        },
        status_code=refusal.status,
        headers={"Retry-After": str(refusal.retry_after)} if refusal.retry_after else None,
    )
    outcome = "refused" if limited else "failed"
    return settle(trail, response, outcome, refusal.status, refusal.reason)


def refuse_loops(http_request: Request) -> None:
    """Refuse a request that has already been through a router.

    A dependency, not a check in the handler, so it runs before the body
    is validated: a loop is refused as a loop, whatever the body is.
    """
    if HOP_HEADER in http_request.headers:
        raise LoopDetected


@_handles(LoopDetected)
async def _loop_detected(request: Request, _exc: LoopDetected) -> JSONResponse:
    response = JSONResponse(
        ErrorResponse(message=f"Loop detected: request already carries {HOP_HEADER}").model_dump(),
        status_code=508,
    )
    return settle(_early_trail(request), response, "refused", 508, "loop_detected")


@api.post(
    "/v1/chat/completions",
    dependencies=[fastapi.Depends(require_principal), fastapi.Depends(refuse_loops)],
)
async def create_chat_completion(request: ChatCompletionRequest, http_request: Request):
    """Route one chat completion and return it in OpenAI's shape.

    The model field carries the routing parameters in any of four
    forms: `<tier>:router-<r>-<thr>`, `router-<r>-<thr>`,
    `router-<tier>`, or a bare `<tier>`. A tiered request walks the
    tier tree, one router call per level.

    Both streamed and non-streamed responses carry the decision path in
    the `x-routellm-path` HTTP header (compact JSON list). A non-streamed
    response also carries the path and the request's cost under a
    top-level `routellm` key, which OpenAI clients ignore; a streamed
    response writes its cost to the audit trail and trace when it ends.
    """
    return await run_chat_completion(request, http_request)


@telemetry.traced_request
async def run_chat_completion(request: ChatCompletionRequest, http_request: Request, framing=None):
    """The pipeline behind `/v1/chat/completions`, callable in process.

    The caller has already authenticated (`request.state.principal` is
    set) and refused loops. Everything else happens here: request class,
    routing, transforms, cache, resilience and the audit trail. Returns an
    OpenAI-shaped response; a refusal or failure is a JSON error body with
    its status.

    `framing(res, request_id, done, path)` frames a streamed answer and
    returns a `StreamFrame`; the default is server-sent events. A dialect
    adapter passes its own, so the stream is built from the same chunks
    and closed and audited the same way.
    """
    request_id = shortuuid.uuid()
    logging.info(f"{request_summary(request)} request_id={request_id}")
    # Taken once: a reload while this request runs does not change it.
    rt = runtime(http_request)
    controller = rt.controller
    trail = Trail.start(
        rt.audit,
        http_request,
        request_id,
        "chat",
        prompt=_prompt_text(request.messages)
        if isinstance(request.messages, list)
        else request.messages,
        streaming=bool(request.stream),
    )

    # Only what the client actually sent is forwarded. `exclude_unset`
    # drops the fields the body never named, `exclude_none` drops the
    # ones it named as null, and `model` and `messages` are passed
    # explicitly because routing rewrites the first and reads the second.
    # `stream` stays in: the server reads it to pick the response shape,
    # but litellm is what has to produce the chunks.
    forwarded = request.model_dump(exclude_unset=True, exclude_none=True)
    for handled in ("model", "messages", "metadata"):
        forwarded.pop(handled, None)
    # Upstream hints are not request params: the controller sends each
    # to the endpoints that take it and drops it for the rest.
    hints = {name: forwarded.pop(name) for name in EXTENSION_PARAMS if name in forwarded}

    resolved_access = resolve_request_access(rt.access, http_request.state.principal, http_request)
    try:
        declared = _declare(request, http_request, access_resolved=resolved_access)
    except RequestClassRefusal as e:
        return settle(trail, _class_refusal(e), "refused", e.status, "class_refused")
    if trail is not None:
        trail.declared(declared)
    if (model_denial := check_addressed_model(resolved_access, request.model)) is not None:
        msg = f"{model_denial}: model {request.model!r} is not allowed"
        response = JSONResponse(ErrorResponse(message=msg).model_dump(), status_code=403)
        return settle(trail, response, "refused", 403, "policy_denied")
    try:
        fallbacks = requested_fallbacks(http_request.headers, request.metadata)
    except FallbackInvalid as e:
        return settle(trail, _fallback_refusal(e), "refused", e.status, "fallback_invalid")
    est_tokens = estimate_request_tokens(request.messages)
    if (
        refused := _admit(
            http_request,
            trail,
            request_id,
            resolved_access=resolved_access,
            estimated_tokens=est_tokens,
        )
    ) is not None:
        return refused
    forwarded = apply_access_params(resolved_access, forwarded, forwarded)

    language = http_request.headers.get(TRANSCRIBE_LANGUAGE_HEADER)

    try:
        res = await controller.acompletion(
            model=request.model,
            messages=request.messages,
            transcribe_language=language,
            request_id=request_id,
            principal=http_request.state.principal,
            declared_class=declared.data_class,
            attributes=_attributes(http_request),
            compare=http_request.headers.get(COMPARE_HEADER),
            hints=hints,
            session=session_of(http_request.headers, request.metadata),
            sticky=not opted_out(http_request.headers),
            fallbacks=fallbacks,
            **forwarded,
        )
    except FallbackDenied as e:
        return settle(trail, _fallback_refusal(e), "refused", e.status, "fallback_denied")
    except FallbackInvalid as e:
        return settle(trail, _fallback_refusal(e), "refused", e.status, "fallback_invalid")
    except PolicyDenied as e:
        response = JSONResponse(ErrorResponse(message=str(e)).model_dump(), status_code=e.status)
        return settle(trail, response, "refused", e.status, "policy_denied")
    except RoutingError as e:
        response = JSONResponse(ErrorResponse(message=str(e)).model_dump(), status_code=400)
        return settle(trail, response, "refused", 400, "routing_error")
    except TranscriptionError as e:
        return settle(
            trail, _transcription_failure(e, request_id), "failed", e.status_code, "transcription"
        )
    except VideoError as e:
        outcome = "refused" if e.status_code < 500 else "failed"
        return settle(trail, _video_failure(e, request_id), outcome, e.status_code, "video")
    except EndpointsCooling as e:
        return settle(trail, _cooling_response(e, request_id), "failed", 503, "endpoints_cooling")
    except EndpointsSaturated as e:
        return settle(
            trail, _saturated_response(e, request_id), "failed", 503, "endpoints_saturated"
        )
    except FirstTokenTimeout as e:
        return settle(
            trail, _first_token_response(e, request_id), "failed", 502, "first_token_timeout"
        )
    except TransformError as e:
        # Nothing was sent upstream. The reason is ours, not an
        # upstream's, so the client may read it; the cause stays here.
        logging.getLogger(__name__).error(
            f"Request refused (request id {request_id}): {e!s}", exc_info=e.__cause__
        )
        response = JSONResponse(
            {
                "object": "error",
                "message": f"Request refused: {e.reason} (request id {request_id})",
                "type": "server_error",
                "code": "transform_failed",
                "request_id": request_id,
            },
            status_code=500,
        )
        return settle(trail, response, "failed", 500, "transform_failed")
    except Exception as e:
        # Whatever an upstream raised can name it and echo its text: the
        # client gets a generic message and an id; the detail stays here.
        logging.getLogger(__name__).error(
            f"Request failed (request id {request_id}): {type(e).__name__}: {e!s}"
        )
        response = JSONResponse({"object": "error", **_error_body(request_id)}, status_code=502)
        return settle(trail, response, "failed", 502, "provider_error")

    logging.info(controller.model_counts)

    hidden = getattr(res, "_hidden_params", None)
    path = hidden.get("routellm_path") if isinstance(hidden, dict) else None
    logging.info(f"Routing path: {path}")

    # The upstream's own queue wait, when it reports one: back to the
    # caller as a header and onto the audit record.
    wait = queue_wait_ms(res)
    wait_headers = {} if wait is None else {QUEUE_WAIT_HEADER: str(wait)}
    if trail is not None:
        trail.record.queue_wait_ms = wait
    principal = getattr(getattr(http_request.state, "principal", None), "principal", None)
    ledger = http_request.app.state.ledger
    if rt.quota is not None:
        ledger = rt.quota.charging(
            ledger,
            principal_obj=http_request.state.principal,
            resolved_access=resolved_access,
            reserved_tokens=getattr(http_request.state, "reserved_tokens", 0),
            admit_minute=getattr(http_request.state, "admit_minute", None),
            endpoints=controller.endpoints,
        )

    if request.stream:
        done = observe_stream_end(
            stream_charger(
                controller,
                res,
                principal,
                trail.stream_done(res) if trail is not None else None,
                ledger=ledger,
                input_text=request_text(request.messages),
                input_body={"messages": request.messages, "tools": request.tools},
            )
        )
        frame = (framing or sse_framing)(res, request_id, done, path)
        stream = StreamingResponse(
            content=frame.content,
            media_type=frame.media_type,
            headers={**frame.headers, **wait_headers},
        )
        # The route is final once the stream is open. The decision is
        # written before the first byte; a failed write refuses the stream.
        settled = settle(trail, stream, "served", 200, phase="decision", res=res)
        if settled is not stream:
            await res.aclose()
        return settled

    cost = charge_response(
        controller,
        res,
        principal,
        ledger=ledger,
        input_text=request_text(request.messages),
        input_body={"messages": request.messages, "tools": request.tools},
    )
    body = res.model_dump()
    if path is not None:
        body["routellm"] = {"path": path, **cost}
    headers = {**path_header(path), **wait_headers}
    return settle(
        trail, JSONResponse(content=body, headers=headers), "served", 200, res=res, **cost
    )


def _compare_prompt(request: "ChatCompletionRequest") -> str | None:
    """The text the audit digest covers: the last message, as the router reads it."""
    if isinstance(request.messages, list):
        return _prompt_text(request.messages)
    return request.messages


class CompareRequest(ChatCompletionRequest):
    """A chat request addressed to several models at once.

    `models` is a list of endpoint names, or the name of a profile or
    experiment. `model` is not used. `tier` applies that tier's privacy:
    a local-only tier may only be compared across `local` endpoints.
    `measure_ttft` streams each model upstream to time its first token;
    the response is still one JSON body.
    """

    model: str | None = None
    models: list[str] | str
    tier: str | None = None
    measure_ttft: bool | None = None


@api.post(
    "/v1/compare",
    dependencies=[fastapi.Depends(require_principal), fastapi.Depends(refuse_loops)],
)
async def create_comparison(request: CompareRequest, http_request: Request):
    """Run one request on every named model and return the results side by side.

    Present only when `comparison.enabled` and `comparison.endpoint`
    are both on. Each result carries the model's output, an `error`
    code when it failed, its metrics (TTFT, latency, tokens per
    second, token counts, cost) and a judge `score` when a judge is
    configured. One model failing never fails the request. Non-
    streaming only.
    """
    request_id = shortuuid.uuid()
    rt = runtime(http_request)
    trail = Trail.start(rt.audit, http_request, request_id, "compare", _compare_prompt(request))
    manager = rt.controller.comparison
    if manager is None or not manager.config.endpoint:
        response = JSONResponse(ErrorResponse(message="Not found").model_dump(), status_code=404)
        return settle(trail, response, "refused", 404, "not_found")

    if request.stream:
        response = JSONResponse(
            ErrorResponse(message="/v1/compare does not stream").model_dump(),
            status_code=400,
        )
        return settle(trail, response, "refused", 400, "compare_stream")

    resolved_access = resolve_request_access(rt.access, http_request.state.principal, http_request)
    try:
        declared = _declare(request, http_request, access_resolved=resolved_access)
    except RequestClassRefusal as e:
        return settle(trail, _class_refusal(e), "refused", e.status, "class_refused")
    if trail is not None:
        trail.declared(declared)
        trail.record.entry_tier = request.tier
        trail.record.targets = (
            [request.models] if isinstance(request.models, str) else list(request.models)
        )
    if (
        request.tier is not None
        and (model_denial := check_addressed_model(resolved_access, request.tier)) is not None
    ):
        msg = f"{model_denial}: model {request.tier!r} is not allowed"
        response = JSONResponse(ErrorResponse(message=msg).model_dump(), status_code=403)
        return settle(trail, response, "refused", 403, "policy_denied")
    est_tokens = estimate_request_tokens(request.messages)
    if (
        refused := _admit(
            http_request,
            trail,
            request_id,
            resolved_access=resolved_access,
            estimated_tokens=est_tokens,
        )
    ) is not None:
        return refused

    forwarded = request.model_dump(exclude_unset=True, exclude_none=True)
    for handled in ("model", "models", "tier", "measure_ttft", "metadata", *EXTENSION_PARAMS):
        forwarded.pop(handled, None)
    forwarded = apply_access_params(resolved_access, forwarded, forwarded)

    try:
        # The class every target is held to: the strictest of the selected
        # routing policy's floor, the declared class and the decision's;
        # and the policy itself, whose tag lists apply to every target.
        data_class, route_policy = await rt.controller.compare_scope(
            forwarded,
            declared.data_class,
            _attributes(http_request),
            http_request.state.principal,
            tier=request.tier,
        )
        if trail is not None:
            trail.record.effective_class, trail.record.policy = data_class, route_policy
        body = await manager.compare(
            request.models,
            forwarded,
            tier=request.tier,
            measure_ttft=request.measure_ttft,
            data_class=data_class,
            route_policy=route_policy,
        )
    except PolicyDenied as e:
        response = JSONResponse(ErrorResponse(message=str(e)).model_dump(), status_code=e.status)
        return settle(trail, response, "refused", e.status, "policy_denied")
    except (RoutingError, ValueError) as e:
        response = JSONResponse(ErrorResponse(message=str(e)).model_dump(), status_code=400)
        return settle(trail, response, "refused", 400, "routing_error")
    except Exception as e:
        logging.getLogger(__name__).error(
            f"Compare failed (request id {request_id}): {type(e).__name__}: {e!s}"
        )
        response = JSONResponse({"object": "error", **_error_body(request_id)}, status_code=502)
        return settle(trail, response, "failed", 502, "provider_error")
    if rt.quota is not None:
        record_compare_spend(
            rt.quota,
            rt.controller.endpoints,
            http_request.state.principal,
            body,
            resolved_access=resolved_access,
            reserved_tokens=getattr(http_request.state, "reserved_tokens", 0),
            admit_minute=getattr(http_request.state, "admit_minute", None),
        )
    return settle(trail, JSONResponse(content=body), "served", 200)


@api.post(
    "/v1/embeddings",
    dependencies=[fastapi.Depends(require_principal), fastapi.Depends(refuse_loops)],
)
async def create_embedding(request: EmbeddingRequest, http_request: Request):
    """Embed the input on the one endpoint its `model` names, in OpenAI's shape.

    `model` is an endpoint whose capabilities say `embeddings: true`, or
    a tier reaching exactly one such endpoint. No router runs. The
    request class, the class's tiers and reach, egress gates, quota,
    keys and retries apply as on chat; nothing is cached and nothing
    streams. The response carries the endpoint and the cost under a
    top-level `routellm` key, as a chat answer does.
    """
    return await run_embedding(request, http_request)


@telemetry.traced_request(operation="embeddings")
async def run_embedding(request: EmbeddingRequest, http_request: Request):
    """The pipeline behind `/v1/embeddings`; the caller has authenticated."""
    request_id = shortuuid.uuid()
    count = len(request.input) if isinstance(request.input, list) else 1
    summary = f"model={request.model} inputs={count} request_id={request_id}"
    logging.info(f"Received embeddings request: {summary}")
    # Taken once: a reload while this request runs does not change it.
    rt = runtime(http_request)
    trail = Trail.start(
        rt.audit, http_request, request_id, "embeddings", prompt=embedding_prompt(request.input)
    )
    resolved_access = resolve_request_access(rt.access, http_request.state.principal, http_request)
    try:
        declared = _declare(
            SimpleNamespace(metadata=None), http_request, access_resolved=resolved_access
        )
    except RequestClassRefusal as e:
        return settle(trail, _class_refusal(e), "refused", e.status, "class_refused")
    if trail is not None:
        trail.declared(declared)
        trail.record.cache = "bypass"
    if (model_denial := check_addressed_model(resolved_access, request.model)) is not None:
        msg = f"{model_denial}: model {request.model!r} is not allowed"
        response = JSONResponse(ErrorResponse(message=msg).model_dump(), status_code=403)
        return settle(trail, response, "refused", 403, "policy_denied")
    est_tokens = estimate_request_tokens(request.input)
    if (
        refused := _admit(
            http_request,
            trail,
            request_id,
            resolved_access=resolved_access,
            estimated_tokens=est_tokens,
        )
    ) is not None:
        return refused

    principal = getattr(getattr(http_request.state, "principal", None), "principal", None)
    ledger = http_request.app.state.ledger
    if rt.quota is not None:
        ledger = rt.quota.charging(
            ledger,
            principal_obj=http_request.state.principal,
            resolved_access=resolved_access,
            reserved_tokens=getattr(http_request.state, "reserved_tokens", 0),
            admit_minute=getattr(http_request.state, "admit_minute", None),
            endpoints=rt.controller.endpoints,
        )
    try:
        res = await embed(
            rt.controller,
            request,
            declared_class=declared.data_class,
            principal=http_request.state.principal,
            attributes=_attributes(http_request),
            request_id=request_id,
        )
    except EmbeddingIncomplete as e:
        # A later part failed: one error for the client, and what the
        # parts already served is real spend, charged and audited.
        spent = charge_response(rt.controller, e.served, principal, ledger=ledger)
        return settle(trail, *_embedding_failure(e.cause, request_id), res=e.served, **spent)
    except Exception as e:
        return settle(trail, *_embedding_failure(e, request_id))

    cost = charge_response(rt.controller, res, principal, ledger=ledger)
    body = embedding_body(res, request.encoding_format)
    path = res._hidden_params["routellm_path"]
    body["routellm"] = {"path": path, **cost}
    return settle(
        trail, JSONResponse(content=body, headers=path_header(path)), "served", 200, res=res, **cost
    )


def _embedding_failure(e: Exception, request_id: str) -> tuple[Any, str, int, str]:
    """`(response, outcome, status, reason)` for an embedding call that raised `e`."""
    if isinstance(e, PolicyDenied):
        response = JSONResponse(ErrorResponse(message=str(e)).model_dump(), status_code=e.status)
        return response, "refused", e.status, "policy_denied"
    if isinstance(e, RoutingError):
        response = JSONResponse(ErrorResponse(message=str(e)).model_dump(), status_code=400)
        return response, "refused", 400, "routing_error"
    if isinstance(e, EndpointsCooling):
        return _cooling_response(e, request_id), "failed", 503, "endpoints_cooling"
    logging.getLogger(__name__).error(
        f"Embedding failed (request id {request_id}): {type(e).__name__}: {e!s}"
    )
    response = JSONResponse({"object": "error", **_error_body(request_id)}, status_code=502)
    return response, "failed", 502, "provider_error"


@api.get("/v1/models", dependencies=[fastapi.Depends(require_principal)])
async def list_models():
    """List every model name this server answers to.

    Two families of id: one per configured tier, addressable bare or
    as `router-<tier>`, and one `router-<name>-<default_threshold>` per
    loaded router. The legacy flat form carries a threshold, and only a
    concrete one is a usable id, so each router is listed at the
    server's `--default-threshold`; any other threshold still routes.

    Returns
    -------
    JSONResponse
        An OpenAI model list, `data` sorted by id.
    """
    controller = runtime().controller
    tier_names = set(controller.endpoints.tier_names())
    ids = set(tier_names)
    ids.update(f"router-{name}-{controller.default_threshold}" for name in controller.routers)

    return JSONResponse(
        content={
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": SERVER_START,
                    "owned_by": "routellm",
                    "routellm": _routellm_extension(controller, model_id, tier_names),
                }
                for model_id in sorted(ids)
            ],
        }
    )


def _routellm_extension(controller: Any, model_id: str, tier_names: set) -> dict:
    """Return the additive `routellm` object for one model entry.

    A tier id carries the union of what every reachable leaf can do,
    read from the controller's cached index, plus the keys no leaf
    knows. A `router-<name>-<thr>` id carries `kind: router`, and the
    flat pair's capabilities when the controller has one.

    The standard OpenAI keys keep their exact values and order; this
    extension is purely additive, and unknown keys are ignored by every
    OpenAI client.

    Parameters
    ----------
    controller : Controller
        The controller the listing is read from.
    model_id : str
        The id this entry lists.
    tier_names : set[str]
        Every configured tier name.

    Returns
    -------
    dict
        The extension object.
    """
    if model_id in tier_names:
        caps = controller._tier_caps.get(model_id, Capabilities())
        return {
            "kind": "tier",
            "capabilities": caps.model_dump(exclude_none=True),
            "unknown": caps.unknown_fields(),
        }

    extension = {"kind": "router"}

    pair = controller.default_model_pair
    if pair is not None:
        caps = union(
            [
                side_capabilities(
                    str(side),
                    controller.endpoints,
                    controller._tier_caps,
                    controller._catalog_records,
                )
                for side in (pair.strong, pair.weak)
                if side is not None
            ]
        )
        extension["capabilities"] = caps.model_dump(exclude_none=True)
        extension["unknown"] = caps.unknown_fields()

    return extension


@api.get("/health")
async def health_check(http_request: Request):
    """Liveness, and what config reloads did: counts, last success, config digest.

    Liveness needs no key. With `auth:` on, the reload record is shown
    only to a caller whose key `/metrics` would accept; any other caller
    (a wrong key, an unlisted client, an OIDC token the resolver refuses
    for any reason) gets the liveness answer alone, always a 200.
    """
    content: dict[str, Any] = {"status": "online"}
    reloads = getattr(http_request.app.state, "reloads", None)
    if reloads is not None:
        try:
            require_principal(http_request)
        except Exception:  # any auth failure: liveness still answers, status only
            return JSONResponse(content=content)
        content["config"] = reloads.report()
    return JSONResponse(content=content)


@api.get("/metrics", include_in_schema=False)
async def prometheus_metrics(http_request: Request):
    """Prometheus scrape, under `auth:` like every route; 404 unless `metrics.enabled`."""
    unobserved()
    exposed = getattr(http_request.app.state, "metrics", None)
    if exposed is None:
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    require_principal(http_request)
    return exposed.response()


parser = argparse.ArgumentParser(description="An OpenAI-compatible API server for LLM routing.")
parser.add_argument(
    "--verbose",
    action="store_true",
)
parser.add_argument("--workers", type=int, default=0)
parser.add_argument(
    "--timeout-worker-healthcheck",
    type=int,
    default=WORKER_HEALTHCHECK_TIMEOUT,
    help=(
        "With --workers: seconds the parent waits for a worker to answer a "
        "health check, and for a replacement worker to finish starting when "
        "the parent restarts them. A worker loads the config and its routers "
        "before it serves, so raise this when routers are slow to load."
    ),
)
parser.add_argument(
    "--config",
    type=str,
    default=None,
    help=(
        "Explicit config file, merged last over the discovered chain "
        "(system, user, project, ROUTELLM_CONFIG). Run "
        "`python -m routellm.config paths` to see the chain."
    ),
)
parser.add_argument(
    "--no-user-config",
    action="store_true",
    help=(
        "Skip the user (XDG) config layer; the system, project, "
        "ROUTELLM_CONFIG and --config layers still apply. Same as "
        "ROUTELLM_NO_USER_CONFIG=1."
    ),
)
parser.add_argument("--port", type=int, default=6060)
parser.add_argument(
    "--host",
    help=(
        "Interface to bind. Defaults to 127.0.0.1: unless the config has an "
        "`auth:` section the server is unauthenticated, so anything wider "
        "exposes it to that network (and logs a warning)."
    ),
    type=str,
    default="127.0.0.1",
)
parser.add_argument(
    "--routers",
    nargs="+",
    type=str,
    default=["random"],
    choices=list(ROUTER_CLS.keys()),
)
parser.add_argument(
    "--base-url",
    help="The base URL used for all LLM requests",
    type=str,
    default=None,
)
parser.add_argument(
    "--api-key",
    help="The API key used for all LLM requests",
    type=str,
    default=None,
)
parser.add_argument(
    "--strong-model",
    help=(
        "Endpoint name from the config, or a raw model name. Pass with "
        "--weak-model to derive a 'default' tier when the config defines none."
    ),
    type=str,
    default=None,
)
parser.add_argument(
    "--weak-model",
    help="Endpoint name from the config, or a raw model name. See --strong-model.",
    type=str,
    default=None,
)
parser.add_argument(
    "--strict-registry",
    action="store_true",
    help=(
        "Refuse every model name that is not a registry endpoint: raw "
        "--strong-model/--weak-model values, the legacy default pair, and "
        "raw targets in traffic rules, canary and load balancers fail at "
        "startup. Same as `strict_registry: true` in the config."
    ),
)
parser.add_argument(
    "--allow-remote-embeddings",
    action="store_true",
    help=(
        "When the `mf` or `sw_ranking` router or the semantic cache is in use "
        "and the config names no embedding endpoint (`embeddings.endpoint`, or "
        "an endpoint called `embedding`), embed through OPENAI_BASE_URL / "
        "OPENAI_API_KEY instead of refusing to start. Logs a WARNING naming "
        "the host; no policy can gate that call."
    ),
)
parser.add_argument(
    "--default-threshold",
    help="Threshold for a tier level that names none and whose request carries none",
    type=float,
    default=0.5,
)
parser.add_argument(
    "--payment-provider",
    default=None,
    choices=["x402"],
    help="Enable payment gateway (e.g. x402)",
)
parser.add_argument(
    "--wallet-key-env",
    default=WALLET_KEY_ENV,
    help=f"Env var holding wallet private key (default {WALLET_KEY_ENV})",
)
parser.add_argument(
    "--payment-budget",
    default=None,
    help=(
        "Total this process may spend across every payment, as money "
        '(e.g. "$1.00"). A per-payment limit bounds one payment; this '
        "bounds their sum. It counts the amount each payment is authorised "
        "to spend, which is conservative: a challenge that never settles "
        "still consumes budget. Held in memory, so a restart clears it. "
        'Unset means no cumulative limit; "$0" means spend nothing.'
    ),
)
parser.add_argument(
    "--max-payment",
    default=None,
    help=(
        'Process-wide ceiling on a single payment, as money (e.g. "$0.01"). '
        "No endpoint may exceed it; an endpoint's own `max_payment:` may only "
        "lower it. Unset keeps the payment library's own default ceiling."
    ),
)


def create_app(settings: ServerSettings | None = None, /, **overrides) -> fastapi.FastAPI:
    """Build the server app from `settings`, with any field overridden by keyword.

    Nothing is loaded until the app's lifespan starts: the config, the
    registry and the controller are built then, from these settings. The
    controller and the other per-request state live at module level, so
    one process serves one app at a time; build several, serve one.

    While it is served from the main thread, SIGHUP reloads the config
    (`reload_config`). Every request takes the state it runs on once,
    when it arrives (`runtime`).

    Raises
    ------
    ValueError
        If only one of `strong_model` and `weak_model` is set. A server
        with nothing to route into (no `default` tier and neither model)
        is refused by the lifespan, at startup, not here.
    """
    settings = replace(settings or ServerSettings(), **overrides)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    app = fastapi.FastAPI(lifespan=lifespan)
    app.state.settings = settings
    app.state.metrics = None
    app.state.quota = None
    app.state.runtime = None
    app.state.reloads = None
    app.state.retired = []
    app.state.state_store = None
    app.state.cache_sweeper = None
    app.add_middleware(RuntimeSnapshot, state=app.state)
    app.add_middleware(RequestMetrics, state=app.state)
    for exc, handler in EXCEPTION_HANDLERS.items():
        app.add_exception_handler(exc, handler)
    app.include_router(api)
    from routellm.app_keys import KeyAuthorityError
    from routellm.key_authority_routes import admin_router, key_authority_error_handler

    app.add_exception_handler(KeyAuthorityError, key_authority_error_handler)
    app.include_router(admin_router)
    from routellm.non_chat_routes import NON_CHAT_AUDITED_ROUTES, non_chat_router

    AUDITED_ROUTES.update(NON_CHAT_AUDITED_ROUTES)
    app.include_router(non_chat_router)
    # Every module of `routellm/adapters/` mounts its dialect's routes here.
    mount_adapters(app, sys.modules[__name__])
    return app


#: Command-line flags `create_app_from_env` reads, as one shell-quoted string.
SERVER_ARGS_ENV = "ROUTELLM_SERVER_ARGS"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the server's flags, exiting with a usage error as argparse does."""
    namespace = parser.parse_args(argv)
    error = half_pair(namespace.strong_model, namespace.weak_model)
    if error:
        parser.error(error)
    return namespace


def create_app_from_env() -> fastapi.FastAPI:
    """Build the app from the flags in `ROUTELLM_SERVER_ARGS`, or the defaults.

    The factory for `uvicorn --factory routellm.openai_server:create_app_from_env`.
    The config itself is discovered as usual (system, user, project,
    `ROUTELLM_CONFIG`). `--port` and `--workers` are ignored: the runner
    binds and forks.
    """
    namespace = parse_args(shlex.split(os.environ.get(SERVER_ARGS_ENV, "")))
    if namespace.verbose:
        logging.basicConfig(level=logging.INFO)
    return create_app(ServerSettings.from_args(namespace))


def main(argv: list[str] | None = None) -> None:
    """`python -m routellm.openai_server`: parse the flags and serve."""
    namespace = parse_args(argv)
    if namespace.verbose:
        logging.basicConfig(level=logging.INFO)
    print("Launching server with routers:", namespace.routers)
    if namespace.workers <= 1:
        # A failed start exits with STARTUP_FAILURE_EXIT from inside uvicorn.
        uvicorn.run(
            create_app(ServerSettings.from_args(namespace)),
            port=namespace.port,
            host=namespace.host,
            workers=namespace.workers,
        )
        return
    # Each worker imports the app in a fresh process, so the flags and
    # the failure marker reach it through the environment.
    os.environ[SERVER_ARGS_ENV] = shlex.join(sys.argv[1:] if argv is None else argv)
    with tempfile.TemporaryDirectory(prefix="routellm-") as scratch:
        marker = Path(scratch) / "startup-failed"
        os.environ[STARTUP_FAILURE_ENV] = str(marker)
        try:
            uvicorn.run(
                "routellm.openai_server:create_app_from_env",
                factory=True,
                port=namespace.port,
                host=namespace.host,
                workers=namespace.workers,
                timeout_worker_healthcheck=namespace.timeout_worker_healthcheck,
            )
        finally:
            os.environ.pop(STARTUP_FAILURE_ENV, None)
        failed = marker.exists()
    if failed:
        sys.exit(STARTUP_FAILURE_EXIT)


if __name__ == "__main__":
    # Serve from the importable module rather than `__main__`, so its
    # module-level state is the one `routellm.openai_server` exposes.
    from routellm.openai_server import main as _main

    _main()
