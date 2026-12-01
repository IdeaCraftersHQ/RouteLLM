"""Session-sticky routing: keep a conversation where it was served.

The router scores every request on its own, so the turns of one
conversation can flip between the strong and the weak side, which
throws away the provider's prompt cache and makes quality flap. With a
`session_affinity:` section, a request that names a session (the same
`X-RouteLLM-Session` header or `metadata.session_id` that pins a KV
slot) is steered by what its earlier turns were given:

- `endpoint` mode reuses the endpoint that served the previous turn: at
  each level the side that reaches it is taken without running the
  router, and a pool member is moved to the front of its side.
- `floor` mode never routes below the strongest side a level has served
  this session; above that floor the router decides as usual.

Steering only replaces a router's choice between two sides the request
was already routed to. Capability and class checks run before it and
win; the bound endpoint must also pass every candidate check for this
request and not be cooling or behind an open breaker, or the request is
routed normally. The fallback walk is untouched, and the binding is
written only once an endpoint has answered (for a stream, once its
first chunk is in), naming whichever endpoint that was. For an endpoint
with several `keys:` it also names the key, which the next turn tries
first while it is usable (provider prompt caches are per account).

Bindings live in this process only: they are lost on restart and not
shared between workers.
"""

import hashlib
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from routellm.caching import cache_namespace
from routellm.resilience import CircuitState

#: Request header switching stickiness off for one request: `off`.
AFFINITY_HEADER = "X-RouteLLM-Session-Affinity"

STRONG, WEAK = "strong", "weak"


class SessionAffinityConfig(BaseModel):
    """The `session_affinity:` section. Off unless `enabled`.

    Attributes
    ----------
    enabled : bool
        Master switch (default False).
    mode : {"endpoint", "floor"}
        Reuse the previous turn's endpoint, or never go below the
        strongest side seen at a level.
    ttl_s : float
        Seconds a binding survives without being used.
    max_sessions : int
        Bindings kept; the least recently used is dropped past it.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    mode: Literal["endpoint", "floor"] = "endpoint"
    ttl_s: float = Field(1800.0, gt=0)
    max_sessions: int = Field(10000, gt=0)


def opted_out(headers: Mapping[str, str]) -> bool:
    """Return whether the request turned stickiness off with its header."""
    value = headers.get(AFFINITY_HEADER)
    return isinstance(value, str) and value.strip().lower() == "off"


def binding_key(principal: str | None, data_class: str | None, session: str) -> str:
    """Digest naming one binding: caller, effective class and session.

    Built on the cache namespace, so one caller can never read or steer
    another's binding, nor one class another's, whatever session id it
    sends. The raw session id is never stored.
    """
    namespace = cache_namespace(principal, data_class)
    return hashlib.sha256(f"{namespace}\0{session}".encode()).hexdigest()


@dataclass
class Binding:
    """What a session was given: the endpoint that last served it, and
    per level (keyed by its two sides) the strongest side it reached.
    `key` names which of that endpoint's `keys:` served, when it lists
    several: provider prompt caches are per account."""

    endpoint: str | None = None
    floors: dict[str, str] = field(default_factory=dict)
    key: str | None = None


class BindingStore:
    """Thread-safe in-memory bindings with an idle TTL and an LRU cap."""

    def __init__(
        self, ttl_s: float, max_sessions: int, clock: Callable[[], float] = time.monotonic
    ):
        self.ttl_s = ttl_s
        self.max_sessions = max_sessions
        self.clock = clock
        self._lock = threading.Lock()
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def __len__(self) -> int:
        with self._lock:
            self._expire(self.clock())
            return len(self._items)

    def _expire(self, now: float) -> None:
        stale = [k for k, (seen, _) in self._items.items() if now - seen > self.ttl_s]
        for key in stale:
            del self._items[key]

    def get(self, key: str):
        """Return the binding under `key`, refreshing it, or None."""
        with self._lock:
            now = self.clock()
            item = self._items.get(key)
            if item is None:
                return None
            if now - item[0] > self.ttl_s:
                del self._items[key]
                return None
            self._items[key] = (now, item[1])
            self._items.move_to_end(key)
            return item[1]

    def update(self, key: str, change: Callable[[Any], Any]) -> None:
        """Replace the binding under `key` with `change(current or None)`."""
        with self._lock:
            now = self.clock()
            item = self._items.get(key)
            current = item[1] if item is not None and now - item[0] <= self.ttl_s else None
            self._items[key] = (now, change(current))
            self._items.move_to_end(key)
            while len(self._items) > self.max_sessions:
                self._items.popitem(last=False)


def blocked(resilience, name: str) -> str | None:
    """Return why `name` would be skipped right now: `cooling`, `breaker`, or None.

    Reads the breaker without moving it, unlike `can_execute`.
    """
    if resilience.cooling(name) is not None:
        return "cooling"
    cb = resilience.cb_map.get(name)
    if (
        cb is not None
        and resilience.config.cb_enabled
        and cb.state == CircuitState.OPEN
        and time.time() * 1000 - cb.last_failure_time < cb.fail_wait_ms
    ):
        return "breaker"
    return None


def _level_key(strong: Any, weak: Any) -> str:
    return f"{strong}\0{weak}"


def _reason(failed: str) -> str:
    return failed if failed.startswith(("policy:", "gate:")) else f"capability:{failed}"


class SessionAffinity:
    """The per-process binding store and what each request does with it."""

    def __init__(self, config: SessionAffinityConfig, registry):
        self.config = config
        self.registry = registry
        self.store = BindingStore(config.ttl_s, config.max_sessions)
        self._reach_cache: dict[str, frozenset[str]] = {}

    def adopt(self, old: "SessionAffinity") -> int:
        """Take over `old`'s bindings that still name something this registry has.

        Used when the config is reloaded. A binding whose endpoint is
        gone is dropped, never carried: the session is routed afresh. A
        key the endpoint no longer lists is forgotten, the endpoint
        kept. Each binding keeps its idle time. Returns how many were
        dropped.
        """
        names = set(self.registry.names())
        dropped = 0
        with old.store._lock:
            items = list(old.store._items.items())
        with self.store._lock:
            for key, (seen, binding) in items:
                if binding.endpoint is not None and binding.endpoint not in names:
                    dropped += 1
                    continue
                keys = {k.name for k in self.registry.keys_for(binding.endpoint or "")}
                carried = Binding(
                    endpoint=binding.endpoint,
                    floors={
                        level: side
                        for level, side in binding.floors.items()
                        if all(n in names or self.registry.has_tier(n) for n in level.split("\0"))
                    },
                    key=binding.key if binding.key in keys else None,
                )
                self.store._items[key] = (seen, carried)
            while len(self.store._items) > self.store.max_sessions:
                self.store._items.popitem(last=False)
        return dropped

    def reach(self, side: str) -> frozenset[str]:
        """Every endpoint `side` can land on: itself, its pool, its subtree."""
        found = self._reach_cache.get(side)
        if found is None:
            found = frozenset(self._walk(side))
            self._reach_cache[side] = found
        return found

    def _walk(self, side: str) -> set[str]:
        registry = self.registry
        members = registry.group_members(side)
        if members:
            return set().union(*(self._walk(member) for member in members))
        if registry.has_tier(side):
            out: set[str] = set()
            for which in (STRONG, WEAK):
                for member in registry.pool_for(side, which):
                    out |= self._walk(member)
            return out
        out = {side}
        for tier in registry.tier_names():
            for which in (STRONG, WEAK):
                pool = registry.pool_for(tier, which)
                if pool[0] == side:
                    out.update(pool)
        return out

    def begin(
        self,
        session: str | None,
        principal: str | None,
        data_class: str | None,
        *,
        enabled: bool,
        can_serve: Callable[[str], str | None],
        is_blocked: Callable[[str], str | None],
    ) -> "Steer | None":
        """Start one request's steering; None when it names no session."""
        if not session:
            return None
        if not enabled:
            return Steer(self, None, None, can_serve, is_blocked)
        key = binding_key(principal, data_class, session)
        return Steer(self, key, self.store.get(key), can_serve, is_blocked)


class Steer:
    """One request's view of its binding.

    `wrap` steers the router calls, `settle` records the outcome on the
    decision path and orders the candidates, `bind` writes what served.
    A steer with no key is an opted-out request: it reads and writes
    nothing and records `off`.
    """

    def __init__(self, affinity, key, binding, can_serve, is_blocked):
        self.affinity = affinity
        self.key = key
        self.binding = binding
        self.mode = affinity.config.mode
        self.is_blocked = is_blocked
        self.outcome = "off" if key is None else ("miss" if binding is None else "hit")
        self.reason: str | None = None
        self.target: str | None = None
        self.declined: dict[str, str] = {}

        if binding is not None and self.mode == "endpoint" and binding.endpoint:
            why = is_blocked(binding.endpoint)
            if why is None:
                failed = can_serve(binding.endpoint)
                why = _reason(failed) if failed is not None else None
            if why is None:
                self.target = binding.endpoint
            else:
                self.outcome, self.reason = "rebound", why

    def wrap(self, run, validate):
        """Return `run` with this session's binding applied, or `run` itself."""
        if self.target is None and not (self.binding and self.mode == "floor"):
            return run

        def steered(router, threshold, prompt, pair, *args, **kwargs):
            side = self._side(pair)
            if side is None:
                return run(router, threshold, prompt, pair, *args, **kwargs)
            # A request-level router is still validated, as an unbound
            # request's would be.
            validate(router, threshold)
            return getattr(pair, side), None, {"sticky_side": side}

        return steered

    def _side(self, pair) -> str | None:
        if self.target is not None:
            strong = self.target in self.affinity.reach(str(pair.strong))
            weak = self.target in self.affinity.reach(str(pair.weak))
            if strong != weak:
                return STRONG if strong else WEAK
            return None
        level = _level_key(pair.strong, pair.weak)
        if self.binding.floors.get(level) != STRONG:
            return None
        if not self.affinity.registry.has_tier(str(pair.strong)):
            why = self.is_blocked(str(pair.strong))
            if why is not None:
                self.declined[level] = why
                return None
        return STRONG

    def _levels(self, path, pair):
        """Yield `(level key, strong, weak, entry)` for each path entry."""
        registry = self.affinity.registry
        for entry in path:
            if entry.get("tier") is not None:
                tier = registry.get_tier(entry["tier"])
                strong, weak = str(tier.strong), str(tier.weak)
            elif pair is not None:
                strong, weak = str(pair.strong), str(pair.weak)
            else:
                continue
            yield _level_key(strong, weak), strong, weak, entry

    def settle(self, routed, model_to_use, models_to_try, sibling, path, pair):
        """Record the outcome on `path[0]`; return `(routed, model_to_use, models_to_try)`.

        A bound pool member on the routed side is moved to the front of
        that side, behind a canary when one fired.
        """
        if self.outcome == "hit" and self.mode == "endpoint":
            routed, model_to_use, models_to_try = self._front(
                routed, model_to_use, models_to_try, sibling
            )
            if routed != self.target:
                self.outcome, self.reason = "rebound", self._forced(path) or "route"
        elif self.outcome == "hit":
            for level, _strong, weak, entry in self._levels(path, pair):
                if self.binding.floors.get(level) == STRONG and entry.get("picked") == weak:
                    self.outcome = "rebound"
                    self.reason = self.declined.get(level) or self._forced([entry]) or "route"
                    break
        self._record(path)
        return routed, model_to_use, models_to_try

    def _front(self, routed, model_to_use, models_to_try, sibling):
        target = self.target
        if target == routed or target not in models_to_try:
            return routed, model_to_use, models_to_try
        end = models_to_try.index(sibling) if sibling in models_to_try else len(models_to_try)
        start = models_to_try.index(routed)
        if not start < models_to_try.index(target) < end:
            return routed, model_to_use, models_to_try
        reordered = [n for n in models_to_try if n != target]
        reordered.insert(start, target)
        return target, target if model_to_use == routed else model_to_use, reordered

    @staticmethod
    def _forced(path) -> str | None:
        for entry in path:
            if entry.get("capability_forced"):
                return _reason(str(entry.get("capability_requirement")))
        return None

    def _record(self, path) -> None:
        if not path:
            return
        path[0]["sticky"] = self.outcome
        if self.reason is not None:
            path[0]["sticky_reason"] = self.reason
        else:
            path[0].pop("sticky_reason", None)

    def bound_key(self, endpoint: str) -> str | None:
        """The key the session was last served with on `endpoint`, or None."""
        binding = self.binding
        if self.key is None or binding is None or binding.endpoint != endpoint:
            return None
        return binding.key

    def bind(self, served: str, path, pair, canary: bool = False, key: str | None = None) -> None:
        """Bind the session to `served`, which has just answered, with `key`.

        A canary is the operator's sample, not the session's endpoint,
        so it leaves the binding as it was.
        """
        if self.key is None or canary:
            return
        if self.outcome == "hit" and self.target is not None and served != self.target:
            self.outcome, self.reason = "rebound", "fallback"
            self._record(path)

        raised = {
            level
            for level, strong, weak, _entry in self._levels(path, pair)
            if served in self.affinity.reach(strong) and served not in self.affinity.reach(weak)
        }

        def change(old):
            floors = dict(old.floors) if old is not None else {}
            floors.update(dict.fromkeys(raised, STRONG))
            return Binding(endpoint=served, floors=floors, key=key)

        self.affinity.store.update(self.key, change)
