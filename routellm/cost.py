"""What a request cost: token usage priced for the endpoint that served it.

One price lookup serves every caller (the main path, comparison calls and
shadow calls). An endpoint's own `price` / `free` wins over its catalog
record; with neither, the cost is None, never a guess. Usage is the
upstream's own report: a response or stream that reports none costs None.

A request that went through a router decision also gets a baseline: the
same tokens priced at the strong side of its entry-level decision, what
it would have cost had the router always picked strong. None when that
side is a tier (no single endpoint to price), when a traffic rule or
middleware supplied the pair, or when the side is unpriced.

`Ledger` keeps running totals per (principal, endpoint), in memory. The
server gives each app its own, built at startup, so a restart clears it.
`LEDGER` is the module-level default for library callers that pass none;
the server never records into it.

This is the provider's list price for the tokens. What an upstream asks
over x402 (`routellm.payment`) is a separate amount and is not read here.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LEDGER",
    "Ledger",
    "LedgerEntry",
    "baseline_side",
    "cache_tokens",
    "charge_response",
    "price_tokens",
    "request_cost",
    "response_usage",
    "served_cost",
    "stream_charger",
    "stream_usage",
    "usage_tokens",
]

_PER = 1e6  # prices are USD per 1M tokens


def unit_price(name: str, endpoints: Any, records: Mapping[str, Any] | None):
    """Return `(input, output)` USD per 1M for `name`, None when unpriced.

    One side left unstated by a catalog record counts as 0; both unstated
    is no price at all.
    """
    if endpoints is not None and name in endpoints.names():
        override = endpoints.get(name).price_override
        if override is not None:
            return override
    record = (records or {}).get(name)
    if record is None:
        return None
    cost_in = getattr(record, "cost_input", None)
    cost_out = getattr(record, "cost_output", None)
    if cost_in is None and cost_out is None:
        return None
    return (cost_in or 0.0, cost_out or 0.0)


def price_tokens(
    name: str | None,
    tokens_in: int | None,
    tokens_out: int | None,
    endpoints: Any,
    records: Mapping[str, Any] | None,
) -> float | None:
    """Return the USD cost of the tokens at `name`'s price, or None.

    None when `name` is unpriced or when no usage was reported at all.
    """
    if name is None or (tokens_in is None and tokens_out is None):
        return None
    price = unit_price(name, endpoints, records)
    if price is None:
        return None
    return ((tokens_in or 0) * price[0] + (tokens_out or 0) * price[1]) / _PER


def baseline_side(path: Any, endpoints: Any, default_pair: Any) -> str | None:
    """Return the endpoint the entry-level decision would call on its strong side.

    None without a decision, when the strong side is a tier, or when the
    pair came from a traffic rule or a middleware (its sides are not on
    the path).
    """
    if not path or not isinstance(path[0], Mapping) or "picked" not in path[0]:
        return None
    entry = path[0]
    tier = entry.get("tier")
    if tier is None:
        if "pair_from" in entry or default_pair is None:
            return None
        return str(default_pair.strong)
    if endpoints is None or not endpoints.has_tier(tier):
        return None
    head = str(endpoints.pool_for(tier, "strong")[0])
    return None if endpoints.has_tier(head) else head


def request_cost(
    host: Any,
    endpoint: str | None,
    tokens_in: int | None,
    tokens_out: int | None,
    path: Any,
    *,
    cached: bool = False,
) -> dict[str, float | None]:
    """Return `{cost_usd, baseline_cost_usd}` for one request.

    `host` carries `endpoints`, `_catalog_records` and
    `default_model_pair` (the controller). A cache hit reached no
    upstream, so it costs 0 when its usage is known; its baseline is
    still what the strong side would have cost.
    """
    endpoints = getattr(host, "endpoints", None)
    records = getattr(host, "_catalog_records", None)
    if endpoint is None or (tokens_in is None and tokens_out is None):
        return {"cost_usd": None, "baseline_cost_usd": None}
    spent = 0.0 if cached else price_tokens(endpoint, tokens_in, tokens_out, endpoints, records)
    strong = baseline_side(path, endpoints, getattr(host, "default_model_pair", None))
    baseline = price_tokens(strong, tokens_in, tokens_out, endpoints, records)
    return {"cost_usd": spent, "baseline_cost_usd": baseline}


def served_cost(
    host: Any, name: str | None, tokens: tuple[int | None, int | None], *, cached: bool = False
) -> float | None:
    """Return what `name` charged for `(tokens_in, tokens_out)`; 0 for a cache hit."""
    return request_cost(host, name, *tokens, None, cached=cached)["cost_usd"]


def usage_tokens(usage: Any) -> tuple[int | None, int | None]:
    """Return `(prompt_tokens, completion_tokens)` of a usage object or mapping."""
    if usage is None:
        return None, None
    if isinstance(usage, Mapping):
        return usage.get("prompt_tokens"), usage.get("completion_tokens")
    return getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _count(*values: Any) -> int | None:
    return next((v for v in values if isinstance(v, int) and not isinstance(v, bool)), None)


def cache_tokens(usage: Any) -> dict[str, int | None]:
    """Return `{cache_read_tokens, cache_write_tokens}` of a usage object or mapping.

    litellm's canonical fields are `prompt_tokens_details.cached_tokens`
    (reads) and `prompt_tokens_details.cache_write_tokens` (writes); the
    Anthropic-style top-level `cache_read_input_tokens` /
    `cache_creation_input_tokens` are the fallback. None when not reported.
    Both are already inside `prompt_tokens`.
    """
    if usage is None:
        return {"cache_read_tokens": None, "cache_write_tokens": None}
    details = _field(usage, "prompt_tokens_details")
    details = {} if details is None else details
    return {
        "cache_read_tokens": _count(
            _field(details, "cached_tokens"), _field(usage, "cache_read_input_tokens")
        ),
        "cache_write_tokens": _count(
            _field(details, "cache_write_tokens"),
            _field(details, "cache_creation_tokens"),
            _field(usage, "cache_creation_input_tokens"),
        ),
    }


def response_usage(res: Any) -> tuple[int | None, int | None]:
    """Return the token counts a whole response reported; a response may carry none."""
    return usage_tokens(getattr(res, "usage", None))


def stream_usage(chunks: Iterable[Any]) -> tuple[int | None, int | None]:
    """Return the token counts of the last chunk that reported usage."""
    usage = None
    for chunk in chunks:
        usage = getattr(chunk, "usage", None) or usage
    return usage_tokens(usage)


@dataclass(frozen=True)
class LedgerEntry:
    """Running totals for one (principal, endpoint).

    `cost_usd` sums the requests whose cost was known; `unpriced` counts
    the ones whose cost was None and so are not in that sum.
    """

    requests: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    unpriced: int = 0


class Ledger:
    """Thread-safe running totals of requests, tokens and cost."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._totals: dict[tuple[str | None, str | None], LedgerEntry] = {}

    def record(
        self,
        principal: str | None,
        endpoint: str | None,
        tokens_in: int | None,
        tokens_out: int | None,
        cost_usd: float | None,
    ) -> None:
        """Add one request to the totals for `(principal, endpoint)`."""
        key = (principal, endpoint)
        with self._lock:
            old = self._totals.get(key) or LedgerEntry()
            self._totals[key] = LedgerEntry(
                requests=old.requests + 1,
                tokens_in=old.tokens_in + (tokens_in or 0),
                tokens_out=old.tokens_out + (tokens_out or 0),
                cost_usd=old.cost_usd + (cost_usd or 0.0),
                unpriced=old.unpriced + (cost_usd is None),
            )

    def snapshot(self) -> dict[tuple[str | None, str | None], LedgerEntry]:
        """Return a copy of the totals, keyed by `(principal, endpoint)`."""
        with self._lock:
            return dict(self._totals)


#: The default ledger for callers that pass none; the server uses its app's own.
LEDGER = Ledger()


def _charge(host, res, principal, tokens_in, tokens_out, ledger: Ledger):
    hidden = getattr(res, "_hidden_params", None)
    hidden = hidden if isinstance(hidden, dict) else {}
    endpoint = hidden.get("routellm_endpoint")
    fields = request_cost(
        host,
        endpoint,
        tokens_in,
        tokens_out,
        hidden.get("routellm_path"),
        cached=bool(hidden.get("routellm_cached")),
    )
    ledger.record(principal, endpoint, tokens_in, tokens_out, fields["cost_usd"])
    return fields


def charge_response(
    host: Any, res: Any, principal: str | None, *, ledger: Ledger = LEDGER
) -> dict[str, float | None]:
    """Price a whole response, record it on `ledger`, return its cost fields."""
    tokens_in, tokens_out = response_usage(res)
    return _charge(host, res, principal, tokens_in, tokens_out, ledger)


def stream_charger(
    host: Any,
    res: Any,
    principal: str | None,
    then: Callable[..., None] | None,
    *,
    ledger: Ledger = LEDGER,
) -> Callable[[str, str | None, Any, Any], None]:
    """Return a stream-end callback that prices the stream, then calls `then`.

    The callback takes `(outcome, reason, tokens_in, tokens_out)`, the
    counts the stream reported, and passes any further keywords (the
    cache token counts) on; `then` gets all of it plus `cost_usd` and
    `baseline_cost_usd` as keywords.
    """

    def done(outcome, reason, tokens_in, tokens_out, **usage) -> None:
        fields = _charge(host, res, principal, tokens_in, tokens_out, ledger)
        if then is not None:
            then(outcome, reason, tokens_in, tokens_out, **usage, **fields)

    return done
