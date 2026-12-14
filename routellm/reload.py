"""Reloading the server's config on SIGHUP, without a restart.

The server builds everything it derives from the config into one
`Runtime` (see `routellm.openai_server`). A reload builds a new one
off to the side, through the same function a fresh start uses, so it
passes layered discovery, layer pinning, strict validation and the
policy and reachability checks or it is rejected. Only a runtime that
built completely is swapped in, in one step on the event loop; each
request takes its runtime once, when it arrives, and finishes on it.

This module holds what does not depend on the server module: the
signal wiring, the coalescing of signals, the state a new runtime
takes over from the old one, the report of what changed, and the
record of what each reload did (`ReloadStatus`) that
`/health` and `/metrics` show.
"""

import asyncio
import logging
import signal
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

#: Sections read only when the app starts: a change is reported as
#: needing a restart, and the running values stay.
RESTART_SECTIONS = ("cache", "metrics", "state", "telemetry")


class Reloader:
    """Runs reloads one at a time; signals that arrive during one coalesce.

    `request` is what the signal handler calls. While a reload runs, any
    number of further requests are folded into one more reload after
    it, which then reads the config as it is by then. Two reloads never
    run at once.
    """

    def __init__(self, reload: Callable[[], Awaitable[Any]]):
        self._reload = reload
        self._task: asyncio.Task | None = None
        self._again = False

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def request(self) -> None:
        """Start a reload, or fold this request into the one after the running reload."""
        if self.running:
            self._again = True
            logger.info("config reload: one is running; another follows it")
            return
        self._task = asyncio.get_running_loop().create_task(self._run())

    async def _run(self) -> None:
        while True:
            self._again = False
            try:
                await self._reload()
            except Exception:
                logger.exception("config reload: failed unexpectedly")
            if not self._again:
                return

    async def wait(self) -> None:
        """Wait for the running reload, and the one folded after it, to end."""
        if self._task is not None:
            await asyncio.shield(self._task)

    def cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()


def install(reloader: Reloader) -> Callable[[], None] | None:
    """Call `reloader.request` on SIGHUP; returns the undo, or None when not installed.

    Nothing is installed where the platform has no SIGHUP (Windows) or
    the loop cannot take signals (one not running in the main thread,
    as under a test client).
    """
    sig = getattr(signal, "SIGHUP", None)
    if sig is None:
        return None
    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(sig, reloader.request)
    except (NotImplementedError, RuntimeError, ValueError) as exc:
        logger.debug("config reload on SIGHUP not available here: %s", exc)
        return None
    return lambda: loop.remove_signal_handler(sig)


def changed_sections(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    """Top-level keys added, removed or changed between two merged configs, sorted.

    Only key names: the values can hold interpolated secrets.
    """
    return sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))


def kept_names(controller: Any) -> Callable[[str], bool]:
    """Whether resilience state under a name still means something to `controller`.

    A name is an endpoint, `endpoint#key` for one of its keys, or a raw
    model name of the flat pair. An endpoint or key the new config no
    longer has is refused, so its breaker and cooldown go with it.
    """
    registry = controller.endpoints
    names = set(registry.names())
    pair = getattr(controller, "default_model_pair", None)
    raw = {str(side) for side in (pair.strong, pair.weak)} if pair is not None else set()

    def keep(name: str) -> bool:
        endpoint, _, key = name.partition("#")
        if endpoint not in names:
            return not key and endpoint in raw
        return not key or key in {k.name for k in registry.keys_for(endpoint)}

    return keep


def limit_of(controller: Any) -> Callable[[str], int | None]:
    """The `max_concurrency` of an endpoint under `controller`; None when gone or unlimited."""
    registry = controller.endpoints
    names = set(registry.names())

    def limit(name: str) -> int | None:
        if name not in names:
            return None
        return getattr(registry.get(name), "max_concurrency", None)

    return limit


def carry_state(old: Any, new: Any) -> None:
    """Move the request-time state of controller `old` onto controller `new`.

    Breakers and cooldowns of endpoints that remain; their concurrency
    slots, with the new limits; session bindings
    to endpoints that remain; the model counters; the scoring executor
    of each router `new` reused from `old`. Everything else in `new` is
    what its config says, and the cache and the reused routers were
    handed to it when it was built.
    """
    old_scorer, new_scorer = getattr(old, "_scorer", None), getattr(new, "_scorer", None)
    if old_scorer is not None and new_scorer is not None:
        held = {id(r) for r in old.routers.values()}
        new_scorer.adopt(old_scorer, [r for r in new.routers.values() if id(r) in held])
    new.resilience.adopt(old.resilience, kept_names(new))
    if hasattr(new, "concurrency") and hasattr(old, "concurrency"):
        new.concurrency.adopt(old.concurrency, limit_of(new))
    if new.session_affinity is not None and old.session_affinity is not None:
        dropped = new.session_affinity.adopt(old.session_affinity)
        if dropped:
            logger.info(
                "config reload: %d session binding(s) to removed endpoints dropped", dropped
            )
    for model, counts in old.model_counts.items():
        for side, n in counts.items():
            new.model_counts[model][side] += n


def payment_scope(payable_bases, limits) -> tuple:
    """What a running payment session was installed with, comparable across reloads."""
    per_base = sorted((getattr(limits, "per_base", None) or {}).items())
    return (sorted(payable_bases or ()), getattr(limits, "global_cap", None), per_base)


#: How a reload ended: served whole, refused (the old config stays), or
#: served except for sections only a restart applies.
RESULTS = ("applied", "rejected", "restart_required")


class ReloadStatus:
    """What the reloads of this process did, for `/health` and `/metrics`.

    Attributes
    ----------
    counts : dict[str, int]
        Reloads by result, every result in `RESULTS` present.
    last_success : float or None
        Unix time of the last reload that applied (in whole or apart
        from restart-only sections); None before the first.
    digest : str
        `routellm.config_digest.config_digest` of the config in force.
    """

    def __init__(self, digest: str, clock: Callable[[], float] = time.time):
        self.counts = dict.fromkeys(RESULTS, 0)
        self.last_success: float | None = None
        self.digest = digest
        self._clock = clock

    def record(self, result: str, digest: str | None = None) -> None:
        """Count one reload; one that applied sets the time and the new digest."""
        if result not in RESULTS:
            raise ValueError(f"unknown reload result {result!r}; one of {', '.join(RESULTS)}")
        self.counts[result] += 1
        if result != "rejected":
            self.last_success = self._clock()
            if digest is not None:
                self.digest = digest

    def report(self) -> dict[str, Any]:
        """The record as JSON: digest, counts, last success as UTC ISO 8601 or None."""
        when = None
        if self.last_success is not None:
            when = datetime.fromtimestamp(self.last_success, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {"digest": self.digest, "reloads": dict(self.counts), "last_reload": when}
