"""Timed removal of expired cache entries, for a serving process.

Writes shed expired rows as they go, but a store that is mostly read
would keep them on disk past their lifetime: never served, still holding
prompt and response text. The server therefore runs one sweeper per
process, started and stopped with the app's lifespan. It calls
`Cache.sweep` in a worker thread every `SWEEP_INTERVAL` seconds, so the
event loop never waits on the database. The cache outlives a config
reload, and so does its sweeper.

The same task writes the recency of the process's cache hits every
`cache_recency.FLUSH_INTERVAL` seconds, and once more when stopped, so
shutdown loses no recorded use.

Several processes sharing one file each run their own. A pass that
finds nothing expired only reads; one that does deletes in small
transactions that serialize on SQLite's write lock, so two sweepers
never remove the same row twice and never remove a live one.
"""

import asyncio
import contextlib
import logging

from routellm import cache_recency

logger = logging.getLogger(__name__)

#: Seconds between two sweeps of one process. An expired entry stays on
#: disk at most about this long after its lifetime when nothing writes.
SWEEP_INTERVAL = 60.0


async def _every(interval, work, what: str) -> None:
    """Run `work` in a worker thread every `interval()` seconds until cancelled.

    A failed pass is logged and the next one tries again.
    """
    while True:
        await asyncio.sleep(interval())
        try:
            done = await asyncio.to_thread(work)
        except Exception as exc:
            logger.warning("cache %s failed: %s: %s", what, type(exc).__name__, exc)
            continue
        if done:
            logger.debug("cache %s: %d entries", what, done)


async def run(cache) -> None:
    """Sweep `cache` every `SWEEP_INTERVAL` seconds and write its hits' recency
    every `cache_recency.FLUSH_INTERVAL` seconds, until cancelled; then
    write the recency once more.
    """
    try:
        await asyncio.gather(
            _every(lambda: SWEEP_INTERVAL, cache.sweep, "sweep"),
            _every(lambda: cache_recency.FLUSH_INTERVAL, cache.flush_recency, "recency flush"),
        )
    finally:
        try:
            await asyncio.to_thread(cache.flush_recency)
        except Exception as exc:
            logger.warning("cache recency flush at stop failed: %s: %s", type(exc).__name__, exc)


def start(cache) -> "asyncio.Task | None":
    """Start the sweeper of `cache` on the running loop; None when caching is off."""
    if cache is None or not cache.config.enabled:
        return None
    return asyncio.get_running_loop().create_task(run(cache), name="cache-sweep")


async def stop(task: "asyncio.Task | None") -> None:
    """Cancel the sweeper and wait for it to finish, final flush included.

    A pass already running in its thread completes on its own; it is
    bounded (`cache_store.SWEEP_LIMIT` rows).
    """
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
