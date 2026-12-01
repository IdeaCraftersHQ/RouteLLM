"""One request's upstream attempts, numbered and given a reason, for the observers.

The resilience layer retries the callable it is handed, so each call of
it is one upstream attempt. `Attempts.observe` wraps that callable once
per step of the fallback walk; every call is numbered and given its
reason here, once, then shown to whichever observers are on: the
attempt span (`telemetry`) and the retry counter (`metrics`). Each
works with the other off. With both off the callable is returned
unwrapped and nothing is imported for either.
"""

import functools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from routellm import metrics
from routellm.failures import classify

__all__ = ["Attempt", "Attempts"]


@dataclass(frozen=True)
class Attempt:
    """One upstream call, as the observers see it before it is made.

    Attributes
    ----------
    endpoint : str
        Endpoint called.
    key : str or None
        Name of the endpoint key used (`keys:`), never its value.
    number : int
        1 for the first call to this endpoint in the request, 2 for the
        next, ...
    reason : str
        `initial`; `retry`, the same endpoint again after its failure; or
        `fallback`, another endpoint after a failure.
    after_error, after_class : str or None
        Error type and failure class of the attempt that failed before
        this one.
    retry : bool
        Whether this call repeats the one that just failed: same endpoint
        and same key, which is the resilience layer retrying in place.
        The next key of the same endpoint is a step of the fallback walk
        instead, so it is not one.
    """

    endpoint: str
    key: str | None
    number: int
    reason: str
    after_error: str | None = None
    after_class: str | None = None
    retry: bool = False


#: `(call, attempt) -> result`: an observer that runs the call itself.
Runner = Callable[[Callable[[], Awaitable[Any]], Attempt], Awaitable[Any]]


class Attempts:
    """The upstream attempts of one request, in the order they are made."""

    def __init__(self) -> None:
        self._tries: dict[str, int] = {}
        self._failed: tuple[str, str | None] | None = None
        self._after_error: str | None = None
        self._after_class: str | None = None

    def next(self, endpoint: str, key: str | None = None) -> Attempt:
        """Number the call about to be made to `endpoint` with `key`."""
        number = self._tries[endpoint] = self._tries.get(endpoint, 0) + 1
        if self._failed is None:
            return Attempt(endpoint, key, number, "initial")
        return Attempt(
            endpoint,
            key,
            number,
            "retry" if self._failed[0] == endpoint else "fallback",
            self._after_error,
            self._after_class,
            retry=self._failed == (endpoint, key),
        )

    def failed(self, endpoint: str, key: str | None, error: BaseException) -> None:
        """Note that the call to `endpoint` with `key` failed with `error`."""
        self._failed = (endpoint, key)
        self._after_error = type(error).__name__
        self._after_class = classify(error).value

    def observe(
        self,
        open_call: Callable[..., Awaitable[Any]],
        *,
        endpoint: str,
        key: str | None = None,
        span: Runner | None = None,
    ) -> Callable[..., Awaitable[Any]]:
        """Return `open_call` with each call of it observed as one attempt.

        `span` is the tracing observer (`telemetry.attempt`), None when
        tracing is off. The metrics observer is on while the current
        request is being counted. Off both, `open_call` comes back as is.
        """
        counting = metrics.observing()
        if span is None and not counting:
            return open_call

        async def observed(*args, **kwargs):
            attempt = self.next(endpoint, key)
            if counting:
                metrics.observe_attempt(attempt)
            call = functools.partial(open_call, *args, **kwargs)
            try:
                return await (call() if span is None else span(call, attempt))
            except BaseException as exc:
                # Classified here, while the attempt's deadline is still set.
                self.failed(endpoint, key, exc)
                raise

        return observed
