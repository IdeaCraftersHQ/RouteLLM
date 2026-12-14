"""Prometheus metrics for the server, off unless `metrics.enabled`.

Each app built by `create_app` gets its own `CollectorRegistry`, built at
startup, so two apps in one process (or repeated test runs) never share
a counter. The registry is per process: with several workers, each has
its own and a scrape reaches one of them.

Request series are recorded once per request, when its response has been
sent: `settle` notes the outcome and the routed response (decision path,
endpoint served, cache flag), a stream's end callback corrects the
outcome, `observe_attempt` notes each upstream call retried in place,
and `RequestMetrics` adds the duration and records. Circuit
breakers, cooling endpoints, concurrency slots, session bindings and the
cost ledger are read at scrape time.

Every label value comes from a bounded set: configured tier, endpoint and
router names, the request's validated data class, or a fixed enum. A
value outside its set is `other`, an absent one `none`. No principal,
session id, model string or content is ever a label.

`prometheus_client` is imported only when metrics are enabled.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict

from routellm.config import ConfigError
from routellm.cost import LEDGER, Ledger
from routellm.failures import FailureClass
from routellm.hints import METRICS_INSTALL_HINT
from routellm.kv_slots import queue_wait_ms
from routellm.request_class import current_request_class

__all__ = [
    "Metrics",
    "MetricsConfig",
    "RequestMetrics",
    "build_metrics",
    "observe_attempt",
    "observe_failed_candidate",
    "observe_request_fallback",
    "observe_settled",
    "observe_stream_end",
    "observing",
    "unobserved",
]

NONE, OTHER = "none", "other"
OUTCOMES = frozenset({"served", "refused", "failed"})
STICKY = frozenset({"hit", "miss", "rebound", "off"})
#: How a request's own fallbacks ended: one served, or the walk reached them and none did.
REQUEST_FALLBACK = frozenset({"served", "tried"})
FAILURE_CLASSES = frozenset(c.value for c in FailureClass)

# LLM calls run from well under a second to minutes.
DURATION_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0)
WIN_RATE_BUCKETS = tuple(i / 10 for i in range(1, 11))
QUEUE_WAIT_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


class MetricsConfig(BaseModel):
    """The `metrics:` section.

    Attributes
    ----------
    enabled : bool
        Serve `GET /metrics` and record (default False).
    data_class_label : bool
        Add the request's data class as a label on the request series
        (default False).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    data_class_label: bool = False


@dataclass
class Observation:
    """What one request's `settle` noted, for `RequestMetrics` to record."""

    settled: bool = False
    skip: bool = False
    outcome: str | None = None
    status: int | None = None
    path: Any = None
    endpoint: str | None = None
    cached: bool = False
    queue_wait_ms: int | None = None
    data_class: str | None = None
    #: `(endpoint, failure_class)` of each candidate the walk gave up on.
    failed: list[tuple[str, str]] = field(default_factory=list)
    #: `(endpoint, failure class)` of each upstream call retried in place.
    retries: list[tuple[str, str | None]] = field(default_factory=list)
    #: `served` or `tried` once the walk reached a request fallback; None before.
    request_fallback: str | None = None


_CURRENT: ContextVar[Observation | None] = ContextVar("routellm_metrics", default=None)


def observe_settled(outcome: str, status: int, res: Any = None) -> None:
    """Note how the current request was answered; nothing when metrics are off."""
    obs = _CURRENT.get()
    if obs is None:
        return
    hidden = getattr(res, "_hidden_params", None)
    hidden = hidden if isinstance(hidden, dict) else {}
    declared = current_request_class.get()
    obs.settled = True
    obs.outcome, obs.status = outcome, status
    obs.path = hidden.get("routellm_path")
    obs.endpoint = hidden.get("routellm_endpoint")
    obs.cached = bool(hidden.get("routellm_cached"))
    obs.queue_wait_ms = queue_wait_ms(res) if res is not None else None
    obs.data_class = declared.data_class if declared is not None else None


def observe_failed_candidate(endpoint: str, failure_class: str) -> None:
    """Note a candidate the fallback walk gave up on; nothing when metrics are off."""
    obs = _CURRENT.get()
    if obs is not None:
        obs.failed.append((endpoint, failure_class))


def observe_request_fallback(outcome: str) -> None:
    """Note that the walk reached the request's own fallbacks (`tried`) or one served."""
    obs = _CURRENT.get()
    if obs is not None and outcome in REQUEST_FALLBACK:
        obs.request_fallback = outcome


def observing() -> bool:
    """Whether the current request is being counted (metrics on, inside a request)."""
    return _CURRENT.get() is not None


def observe_attempt(attempt: Any) -> None:
    """Note one upstream attempt (an `attempts.Attempt`); only a retry in place counts."""
    obs = _CURRENT.get()
    if obs is not None and attempt.retry:
        obs.retries.append((attempt.endpoint, attempt.after_class))


def observe_stream_end(done: Callable[..., None]) -> Callable[..., None]:
    """Wrap a stream-end callback so the stream's own outcome is the one recorded."""
    obs = _CURRENT.get()
    if obs is None:
        return done

    def end(outcome, reason, tokens_in, tokens_out, **usage) -> None:
        obs.outcome = outcome
        done(outcome, reason, tokens_in, tokens_out, **usage)

    return end


def unobserved() -> None:
    """Leave the current request out of the request series (the scrape itself)."""
    obs = _CURRENT.get()
    if obs is not None:
        obs.skip = True


class RequestMetrics:
    """ASGI middleware: times each request and records what `settle` noted.

    Reads `state.metrics` per request, so it costs one attribute lookup
    while metrics are off. A request never settled (`/health`,
    `/v1/models`) is not recorded.
    """

    def __init__(self, app, state):
        self.app = app
        self.state = state

    async def __call__(self, scope, receive, send):
        metrics = getattr(self.state, "metrics", None)
        if metrics is None or scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        obs = Observation()
        token = _CURRENT.set(obs)
        started = time.perf_counter()
        try:
            await self.app(scope, receive, send)
        finally:
            _CURRENT.reset(token)
            if obs.settled and not obs.skip:
                metrics.record(obs, time.perf_counter() - started)


def build_metrics(
    config: MetricsConfig, controller: Any, ledger: Ledger = LEDGER, reloads: Any = None
) -> Metrics | None:
    """Return the app's metrics, or None when disabled.

    The cost series read `ledger`; the server passes the app's own. The
    reload series read `reloads` (a `routellm.reload.ReloadStatus`), when given.

    Raises
    ------
    ConfigError
        If enabled and `prometheus_client` is not installed.
    """
    if not config.enabled:
        return None
    try:
        import prometheus_client  # noqa: F401
    except ImportError as exc:
        raise ConfigError(METRICS_INSTALL_HINT) from exc
    return Metrics(config, controller, ledger, reloads)


class Labels:
    """Maps raw names to bounded label values, from the config the app started with."""

    def __init__(self, controller: Any):
        from routellm.routers.routers import ROUTER_CLS

        registry = getattr(controller, "endpoints", None)
        pair = getattr(controller, "default_model_pair", None)
        policy = getattr(controller, "policy", None)
        decision = getattr(controller, "decision", None)
        self.registry = registry
        self.pair = pair
        self.tiers = frozenset(registry.tier_names()) if registry is not None else frozenset()
        self.endpoints = frozenset(registry.names()) if registry is not None else frozenset()
        if pair is not None:
            self.endpoints |= {str(pair.strong), str(pair.weak)}
        self.routers = frozenset(ROUTER_CLS)
        self.classes = frozenset(getattr(policy, "classes", None) or ()) | frozenset(
            getattr(getattr(decision, "config", None), "data_classes", None) or ()
        )

    @staticmethod
    def _bounded(name: Any, known: frozenset[str]) -> str:
        if name is None:
            return NONE
        return name if isinstance(name, str) and name in known else OTHER

    def tier(self, name: Any) -> str:
        return self._bounded(name, self.tiers)

    def endpoint(self, name: Any) -> str:
        return self._bounded(name, self.endpoints)

    def router(self, name: Any) -> str:
        return self._bounded(name, self.routers)

    def data_class(self, name: Any) -> str:
        return self._bounded(name, self.classes)

    def side(self, level: Mapping[str, Any]) -> str | None:
        """`strong` or `weak` for the side a decision level picked, None when unknown.

        A level whose pair came from a traffic rule or middleware records
        its side; a tier level's side is read from that tier's config.
        """
        picked, tier = level.get("picked"), level.get("tier")
        if "request_fallback" in level and tier is None:
            return None
        if "pair_from" in level:
            side = level.get("side")
            return side if side in ("strong", "weak") else None
        if tier is not None:
            if self.registry is None or not self.registry.has_tier(tier):
                return None
            found = self.registry.get_tier(tier)
            strong, weak = str(found.strong), str(found.weak)
        elif self.pair is not None:
            strong, weak = str(self.pair.strong), str(self.pair.weak)
        else:
            return None
        if picked == strong:
            return "strong"
        return "weak" if picked == weak else None


def _key_slots(labels: Labels) -> dict[str, list[str]]:
    """Endpoint name to the resilience names of its `keys:`, for keyed endpoints."""
    from routellm.targets import slot

    registry = labels.registry
    if registry is None or not hasattr(registry, "keys_for"):
        return {}
    found = {
        name: [slot(name, k.name) for k in registry.keys_for(name)] for name in labels.endpoints
    }
    return {name: slots for name, slots in found.items() if slots}


#: Breaker states from most to least usable; a keyed endpoint shows its best key's.
_BREAKER_ORDER = ("closed", "half_open", "open")


def _by_endpoint(cb_map: Mapping[str, Any], labels: Labels) -> dict[str, Any]:
    """Breakers by endpoint label: a keyed endpoint's is its most usable key's."""
    out = dict(cb_map)
    for name, slots in _key_slots(labels).items():
        breakers = [cb_map[s] for s in slots if s in cb_map]
        if breakers:
            out[name] = min(breakers, key=lambda b: _BREAKER_ORDER.index(b.state.value))
    return out


def _cooling_endpoints(hot: set[str], labels: Labels) -> set[str]:
    """Cooling names, a keyed endpoint counted (once) only when every key cools."""
    out = set(hot)
    for name, slots in _key_slots(labels).items():
        out -= set(slots)
        if all(s in hot for s in slots):
            out.add(name)
    return out


def status_class(status: Any) -> str:
    if isinstance(status, int) and 100 <= status < 600:
        return f"{status // 100}xx"
    return OTHER


class Metrics:
    """One app's registry, its request series and its scrape-time collector."""

    def __init__(
        self, config: MetricsConfig, controller: Any, ledger: Ledger = LEDGER, reloads: Any = None
    ):
        from prometheus_client import CollectorRegistry, Counter, Histogram

        self.config = config
        self.labels = Labels(controller)
        self.registry = CollectorRegistry()
        reg = self.registry
        request = ["tier", "endpoint", "outcome", "status_class"]
        if config.data_class_label:
            request.append("data_class")
        self.requests = Counter(
            "routellm_requests",
            "Requests answered, by entry tier, endpoint served, outcome and status class.",
            request,
            registry=reg,
        )
        self.duration = Histogram(
            "routellm_request_duration_seconds",
            "Time from request received to response sent (a stream: to its end).",
            request,
            buckets=DURATION_BUCKETS,
            registry=reg,
        )
        self.win_rate = Histogram(
            "routellm_router_win_rate",
            "Strong-side win rate a router reported, per decision level.",
            ["tier", "router"],
            buckets=WIN_RATE_BUCKETS,
            registry=reg,
        )
        self.picks = Counter(
            "routellm_router_picks",
            "Sides picked, per decision level.",
            ["tier", "side"],
            registry=reg,
        )
        self.forced = Counter(
            "routellm_capability_forced",
            "Decision levels where only one side could serve the request.",
            ["tier"],
            registry=reg,
        )
        self.fallbacks = Counter(
            "routellm_fallbacks",
            "Requests served by an endpoint other than the first one tried.",
            ["tier", "endpoint"],
            registry=reg,
        )
        self.request_fallbacks = Counter(
            "routellm_request_fallbacks",
            "Requests whose walk reached a fallback the request named, by outcome "
            "(served: one of them answered; tried: none did).",
            ["outcome"],
            registry=reg,
        )
        self.sticky = Counter(
            "routellm_sticky_routing",
            "Session-affinity outcomes of requests that named a session.",
            ["outcome"],
            registry=reg,
        )
        self.cache_hits = Counter(
            "routellm_cache_hits",
            "Requests answered from the response cache.",
            ["tier"],
            registry=reg,
        )
        self.queue_wait = Histogram(
            "routellm_upstream_queue_wait_seconds",
            "Queue wait the upstream reported, when it reported one.",
            ["endpoint"],
            buckets=QUEUE_WAIT_BUCKETS,
            registry=reg,
        )
        self.retries = Counter(
            "routellm_upstream_retries",
            "Upstream calls retried on the same endpoint and key, by the failure class retried.",
            ["endpoint", "reason"],
            registry=reg,
        )
        self.quota_refusals = Counter(
            "routellm_quota_refusals",
            "Requests refused by a principal's quota, by reason.",
            ["reason"],
            registry=reg,
        )
        self.candidate_failures = Counter(
            "routellm_candidate_failures",
            "Candidates the fallback walk gave up on, by endpoint and failure class.",
            ["endpoint", "failure_class"],
            registry=reg,
        )
        self.collector = StateCollector(controller, self.labels, ledger, reloads)
        reg.register(self.collector)

    def rebind(self, controller: Any) -> None:
        """Label and read state from `controller` from now on; every series is kept.

        Used when the config is reloaded: the series accumulated so far
        stay, and new samples are labelled against the new registry.
        """
        self.labels = Labels(controller)
        self.collector.controller = controller
        self.collector.labels = self.labels

    def record(self, obs: Observation, seconds: float) -> None:
        """Record one finished request."""
        lab = self.labels
        path = obs.path if isinstance(obs.path, list) else []
        levels = [level for level in path if isinstance(level, Mapping)]
        entry = levels[0] if levels else {}
        tier = lab.tier(entry.get("tier"))
        endpoint = lab.endpoint(obs.endpoint)
        values = {
            "tier": tier,
            "endpoint": endpoint,
            "outcome": obs.outcome if obs.outcome in OUTCOMES else OTHER,
            "status_class": status_class(obs.status),
        }
        if self.config.data_class_label:
            values["data_class"] = lab.data_class(obs.data_class)
        self.requests.labels(**values).inc()
        self.duration.labels(**values).observe(seconds)

        if obs.cached:
            self.cache_hits.labels(tier=tier).inc()
        for name, failure in obs.failed:
            cls = failure if failure in FAILURE_CLASSES else OTHER
            self.candidate_failures.labels(endpoint=lab.endpoint(name), failure_class=cls).inc()
        for name, failure in obs.retries:
            reason = failure if failure in FAILURE_CLASSES else OTHER
            self.retries.labels(endpoint=lab.endpoint(name), reason=reason).inc()
        if obs.queue_wait_ms is not None:
            self.queue_wait.labels(endpoint=endpoint).observe(obs.queue_wait_ms / 1000)
        if obs.request_fallback in REQUEST_FALLBACK:
            self.request_fallbacks.labels(outcome=obs.request_fallback).inc()
        if entry.get("sticky") in STICKY:
            self.sticky.labels(outcome=entry["sticky"]).inc()
        for level in levels:
            level_tier = lab.tier(level.get("tier"))
            rate = level.get("win_rate")
            if isinstance(rate, int | float) and not isinstance(rate, bool):
                router = lab.router(level.get("router"))
                self.win_rate.labels(tier=level_tier, router=router).observe(rate)
            side = lab.side(level)
            if side is not None:
                self.picks.labels(tier=level_tier, side=side).inc()
            if level.get("capability_forced"):
                self.forced.labels(tier=level_tier).inc()
        # The walk is recorded only when the first endpoint tried did not answer.
        if levels and (levels[-1].get("walk") or levels[-1].get("fallback_from")):
            self.fallbacks.labels(tier=tier, endpoint=endpoint).inc()

    def response(self):
        """The scrape: the registry in the Prometheus text format."""
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
        from starlette.responses import Response

        return Response(generate_latest(self.registry), media_type=CONTENT_TYPE_LATEST)


class StateCollector:
    """Series read at scrape time: breakers, cooling, slots, session bindings, the cost
    ledger, config reloads.

    The ledger is the one the app records into, so its series are per
    app like the rest.
    """

    def __init__(self, controller: Any, labels: Labels, ledger: Ledger, reloads: Any = None):
        self.controller = controller
        self.labels = labels
        self.ledger = ledger
        self.reloads = reloads

    def collect(self):
        yield from self._ledger()
        if self.reloads is not None:
            yield from self._reloads(self.reloads)
        resilience = getattr(self.controller, "resilience", None)
        if resilience is not None:
            yield from self._resilience(resilience)
        limits = getattr(self.controller, "concurrency", None)
        if limits is not None:
            yield from self._concurrency(limits)
        affinity = getattr(self.controller, "session_affinity", None)
        if affinity is not None:
            from prometheus_client.core import GaugeMetricFamily

            yield GaugeMetricFamily(
                "routellm_session_affinity_bindings",
                "Session bindings held in this process.",
                value=len(affinity.store),
            )

    @staticmethod
    def _reloads(status):
        """Reloads by result, the last one that applied, and the digest of the config in force.

        The digest is the one label value not from a fixed set; it is a
        one-way hash with secrets taken out (`config_digest`), and only
        the current one is ever exposed, so it is a single series.
        """
        from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

        from routellm.reload import RESULTS

        counts = CounterMetricFamily(
            "routellm_config_reloads",
            "Config reloads by result (applied, rejected, restart_required: applied "
            "except for sections only a restart changes).",
            labels=["result"],
        )
        for result in RESULTS:
            counts.add_metric([result], status.counts[result])
        yield counts
        if status.last_success is not None:
            yield GaugeMetricFamily(
                "routellm_config_last_reload_success_timestamp_seconds",
                "Unix time of the last config reload that applied.",
                value=status.last_success,
            )
        info = GaugeMetricFamily(
            "routellm_config_info",
            "Always 1; `digest` is a one-way hash of the config in force, secrets excluded.",
            labels=["digest"],
        )
        info.add_metric([status.digest], 1.0)
        yield info

    def _concurrency(self, limits):
        """Slots in use and requests waiting, for each endpoint with `max_concurrency`."""
        from prometheus_client.core import GaugeMetricFamily

        registry = self.labels.registry
        limited = [
            name
            for name in sorted(registry.names() if registry is not None else ())
            if registry.resolve(name).max_concurrency is not None
        ]
        if not limited:
            return
        in_use = GaugeMetricFamily(
            "routellm_endpoint_slots_in_use",
            "Calls holding one of the endpoint's max_concurrency slots.",
            labels=["endpoint"],
        )
        waiting = GaugeMetricFamily(
            "routellm_endpoint_slots_waiting",
            "Requests waiting for one of the endpoint's slots.",
            labels=["endpoint"],
        )
        for name in limited:
            in_use.add_metric([name], float(limits.in_use(name)))
            waiting.add_metric([name], float(limits.waiting(name)))
        yield in_use
        yield waiting

    def _ledger(self):
        from prometheus_client.core import CounterMetricFamily

        totals: dict[str, list[float]] = {}
        for (_principal, name), entry in self.ledger.snapshot().items():
            row = totals.setdefault(self.labels.endpoint(name), [0, 0, 0.0, 0])
            row[0] += entry.tokens_in
            row[1] += entry.tokens_out
            row[2] += entry.cost_usd
            row[3] += entry.unpriced
        families = [
            CounterMetricFamily(name, text, labels=["endpoint"])
            for name, text in (
                ("routellm_input_tokens", "Prompt tokens the upstreams reported, by endpoint."),
                ("routellm_output_tokens", "Completion tokens the upstreams reported."),
                ("routellm_cost_usd", "List-price cost of priced requests, in USD."),
                ("routellm_unpriced_requests", "Requests whose cost is unknown."),
            )
        ]
        for endpoint, row in sorted(totals.items()):
            for family, amount in zip(families, row, strict=True):
                family.add_metric([endpoint], amount)
        yield from families

    def _resilience(self, resilience):
        from prometheus_client.core import GaugeMetricFamily

        from routellm.resilience import CircuitState

        labels = self.labels
        if resilience.config.cb_enabled:
            state = GaugeMetricFamily(
                "routellm_circuit_breaker_state",
                "1 for the breaker's current state, 0 for the others.",
                labels=["endpoint", "state"],
            )
            for name, breaker in sorted(_by_endpoint(resilience.cb_map, labels).items()):
                if labels.endpoint(name) != name:
                    continue
                for each in CircuitState:
                    state.add_metric([name, each.value], float(breaker.state == each))
            yield state

        # Read without `cooling()`, which drops expired entries as it goes.
        now = resilience.clock()
        hot = {n for n, until in list(resilience.cooldowns.items()) if until > now}
        hot = _cooling_endpoints(hot, labels)
        cooling = GaugeMetricFamily(
            "routellm_endpoint_cooling",
            "1 while the endpoint is rate-limit cooling.",
            labels=["endpoint"],
        )
        for name in sorted(labels.endpoints):
            cooling.add_metric([name], float(name in hot))
        yield cooling
        yield GaugeMetricFamily(
            "routellm_cooling_endpoints",
            "Endpoints rate-limit cooling now.",
            value=len(hot),
        )
