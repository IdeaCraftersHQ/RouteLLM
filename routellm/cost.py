"""What a request cost: token usage priced for the endpoint that served it.

One price lookup serves every caller (the main path, comparison calls and
shadow calls). An endpoint's own `price` / `free` wins over its catalog
record; with neither, the cost is None, never a guess. Usage is the
upstream's own report: a response or stream that reports none costs None.

Cached prompt tokens are priced at their own rates. The cost is

    (prompt - reads - writes) x input + reads x cache_read
    + writes x cache_write + completion x output

with 1-hour cache writes (Anthropic's split) at `cache_write_1h`. A
cache rate the source leaves unstated falls back: `cache_write_1h` to
`cache_write`, `cache_read` and `cache_write` to `input`. The rates
come from one source, the endpoint's `price` or else its catalog record,
never a mix. Reads and writes are counted inside `prompt_tokens`; a
provider whose reads plus writes exceed `prompt_tokens` reported them
beside it, and then the whole of `prompt_tokens` is uncached.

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
from typing import Any, NamedTuple

__all__ = [
    "LEDGER",
    "CacheUsage",
    "Ledger",
    "LedgerEntry",
    "Rates",
    "baseline_side",
    "cache_tokens",
    "cache_usage",
    "charge_response",
    "last_usage",
    "price_tokens",
    "price_units",
    "request_cost",
    "response_usage",
    "served_cost",
    "stream_charger",
    "stream_usage",
    "unit_price",
    "usage_tokens",
]

_PER = 1e6  # prices are USD per 1M tokens


class Rates(NamedTuple):
    """USD per 1M tokens (plus optional non-token unit rates)."""

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None
    cache_write_1h: float | None = None
    per_image: float | None = None
    per_second: float | None = None
    per_1m_chars: float | None = None
    per_page: float | None = None


class CacheUsage(NamedTuple):
    """Cached prompt tokens of one request; `write_1h` is the part of `write` held 1 hour."""

    read: int = 0
    write: int = 0
    write_1h: int = 0


def unit_price(name: str, endpoints: Any, records: Mapping[str, Any] | None) -> Rates | None:
    """Return the `Rates` for `name`, None when unpriced.

    One side left unstated by a catalog record counts as 0; both unstated
    is no price at all. The endpoint's `price` / `free`, when set, is the
    only source: its unstated cache rates fall back to its own input
    price, never to the catalog's.
    """
    if endpoints is not None and name in endpoints.names():
        endpoint = endpoints.get(name)
        override = endpoint.price_override
        if override is not None:
            price = endpoint.price
            if price is None:
                return Rates(*override)
            return Rates(
                *override,
                price.cache_read,
                price.cache_write,
                price.cache_write_1h,
                price.per_image,
                price.per_second,
                price.per_1m_chars,
                price.per_page,
            )
    record = (records or {}).get(name)
    if record is None:
        return None
    cost_in = getattr(record, "cost_input", None)
    cost_out = getattr(record, "cost_output", None)
    if cost_in is None and cost_out is None:
        return None
    return Rates(
        cost_in or 0.0,
        cost_out or 0.0,
        getattr(record, "cost_cache_read", None),
        getattr(record, "cost_cache_write", None),
    )


def _rate(stated: float | None, fallback: float) -> float:
    return fallback if stated is None else stated


def _priced(rates: Rates, prompt: int, completion: int, cache: CacheUsage) -> float:
    """USD for the tokens at `rates` (the formula of the module doc)."""
    uncached = prompt - cache.read - cache.write
    if uncached < 0:  # reported beside prompt_tokens, not inside it
        uncached = prompt
    write_rate = _rate(rates.cache_write, rates.input)
    one_hour = min(cache.write_1h, cache.write)
    return (
        uncached * rates.input
        + cache.read * _rate(rates.cache_read, rates.input)
        + (cache.write - one_hour) * write_rate
        + one_hour * _rate(rates.cache_write_1h, write_rate)
        + completion * rates.output
    ) / _PER


def price_tokens(
    name: str | None,
    tokens_in: int | None,
    tokens_out: int | None,
    endpoints: Any,
    records: Mapping[str, Any] | None,
    *,
    cache: CacheUsage | None = None,
) -> float | None:
    """Return the USD cost of the tokens at `name`'s price, or None.

    `cache` holds the cached part of `tokens_in` (`cache_usage`); without
    it the whole prompt is priced as input. None when `name` is unpriced
    or when no usage was reported at all.
    """
    if name is None or (tokens_in is None and tokens_out is None):
        return None
    rates = unit_price(name, endpoints, records)
    if rates is None:
        return None
    return _priced(rates, tokens_in or 0, tokens_out or 0, cache or CacheUsage())


def price_units(
    name: str | None,
    endpoints: Any,
    *,
    images: int = 0,
    seconds: float = 0.0,
    chars: int = 0,
    pages: int = 0,
) -> float | None:
    """Return USD cost for non-token billing units on `name`, or None when unpriced."""
    if name is None or endpoints is None or name not in endpoints.names():
        return None
    endpoint = endpoints.get(name)
    if endpoint.free:
        return 0.0
    price = endpoint.price
    if price is None:
        return None
    items = (
        (images, price.per_image, 1.0),
        (seconds, price.per_second, 1.0),
        (chars, price.per_1m_chars, _PER),
        (pages, price.per_page, 1.0),
    )
    if any(qty < 0 for qty, _, _ in items):
        raise ValueError("unit quantities must be non-negative")
    used = [(qty, rate, scale) for qty, rate, scale in items if qty]
    if not used:
        return 0.0 if any(rate is not None for _, rate, _ in items) else None
    if any(rate is None for _, rate, _ in used):
        return None
    return sum((float(qty) * float(rate)) / scale for qty, rate, scale in used)


def baseline_side(path: Any, endpoints: Any, default_pair: Any) -> str | None:
    """Return the endpoint the entry-level decision would call on its strong side.

    None without a decision or when the strong side is a tier. A pair
    from a traffic rule or a middleware is the one its entry recorded
    (`pair`), not the controller's default.
    """
    if not path or not isinstance(path[0], Mapping) or "picked" not in path[0]:
        return None
    entry = path[0]
    tier = entry.get("tier")
    if tier is None:
        if "pair_from" in entry:
            pair = entry.get("pair")
            strong = pair.get("strong") if isinstance(pair, Mapping) else None
            if not isinstance(strong, str):
                return None
            return None if endpoints is not None and endpoints.has_tier(strong) else strong
        if default_pair is None:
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
    cache: CacheUsage | None = None,
) -> dict[str, float | None]:
    """Return `{cost_usd, baseline_cost_usd}` for one request.

    `host` carries `endpoints`, `_catalog_records` and
    `default_model_pair` (the controller). `cache` is the cached part of
    `tokens_in`, priced at each side's own cache rates. A cache hit
    reached no upstream, so it costs 0 when its usage is known; its
    baseline is still what the strong side would have cost.
    """
    endpoints = getattr(host, "endpoints", None)
    records = getattr(host, "_catalog_records", None)
    if endpoint is None or (tokens_in is None and tokens_out is None):
        return {"cost_usd": None, "baseline_cost_usd": None}
    spent = (
        0.0
        if cached
        else price_tokens(endpoint, tokens_in, tokens_out, endpoints, records, cache=cache)
    )
    strong = baseline_side(path, endpoints, getattr(host, "default_model_pair", None))
    baseline = price_tokens(strong, tokens_in, tokens_out, endpoints, records, cache=cache)
    return {"cost_usd": spent, "baseline_cost_usd": baseline}


def served_cost(host: Any, name: str | None, usage: Any, *, cached: bool = False) -> float | None:
    """Return what `name` charged for a usage object or mapping; 0 for a cache hit."""
    tokens_in, tokens_out = usage_tokens(usage)
    return request_cost(
        host, name, tokens_in, tokens_out, None, cached=cached, cache=cache_usage(usage)
    )["cost_usd"]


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


def cache_usage(usage: Any) -> CacheUsage:
    """Return the `CacheUsage` of a usage object or mapping; 0 for what it does not report.

    Reads and writes as `cache_tokens` finds them; the 1-hour part of the
    writes from litellm's
    `prompt_tokens_details.cache_creation_token_details.ephemeral_1h_input_tokens`
    (Anthropic, Bedrock), capped at the writes.
    """
    counts = cache_tokens(usage)
    write = counts["cache_write_tokens"] or 0
    details = _field(usage, "prompt_tokens_details") if usage is not None else None
    split = _field(details, "cache_creation_token_details") if details is not None else None
    one_hour = _count(_field(split, "ephemeral_1h_input_tokens")) if split is not None else None
    return CacheUsage(counts["cache_read_tokens"] or 0, write, min(one_hour or 0, write))


def response_usage(res: Any) -> tuple[int | None, int | None]:
    """Return the token counts a whole response reported; a response may carry none."""
    return usage_tokens(getattr(res, "usage", None))


def last_usage(chunks: Iterable[Any]) -> Any:
    """Return the usage of the last chunk that reported one, or None."""
    usage = None
    for chunk in chunks:
        usage = getattr(chunk, "usage", None) or usage
    return usage


def stream_usage(chunks: Iterable[Any]) -> tuple[int | None, int | None]:
    """Return the token counts of the last chunk that reported usage."""
    return usage_tokens(last_usage(chunks))


@dataclass(frozen=True)
class LedgerEntry:
    """Running totals for one (principal, endpoint).

    `cost_usd` sums the requests whose cost was known; `unpriced` counts
    the ones whose cost was None and so are not in that sum. `estimated`
    counts the requests whose tokens (and so cost) the gateway counted
    itself because the upstream reported none, `estimators` the names of
    the estimators it used (`routellm.usage_estimate`); `tokens_in` and
    `tokens_out` include those estimates.
    """

    requests: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    unpriced: int = 0
    estimated: int = 0
    estimators: tuple[str, ...] = ()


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
        *,
        estimator: str | None = None,
    ) -> None:
        """Add one request to the totals for `(principal, endpoint)`.

        `estimator` names what counted the tokens when the upstream
        reported none (a comma-separated list when two did).
        """
        key = (principal, endpoint)
        names = tuple(estimator.split(",")) if estimator else ()
        with self._lock:
            old = self._totals.get(key) or LedgerEntry()
            self._totals[key] = LedgerEntry(
                requests=old.requests + 1,
                tokens_in=old.tokens_in + (tokens_in or 0),
                tokens_out=old.tokens_out + (tokens_out or 0),
                cost_usd=old.cost_usd + (cost_usd or 0.0),
                unpriced=old.unpriced + (cost_usd is None),
                estimated=old.estimated + bool(estimator),
                estimators=tuple(sorted({*old.estimators, *names})),
            )

    def record_correction(
        self,
        principal: str | None,
        endpoint: str | None,
        tokens_in: int,
        cost_usd: float,
        *,
        estimator: str,
        **_: Any,
    ) -> None:
        """Adjust `(principal, endpoint)` by a delta: no request, no `estimated` count.

        The exact prompt count of an estimate already recorded, which the
        estimator named here (`provider_api`) learned later. Both deltas
        may be negative.
        """
        key = (principal, endpoint)
        with self._lock:
            old = self._totals.get(key) or LedgerEntry()
            self._totals[key] = LedgerEntry(
                requests=old.requests,
                tokens_in=old.tokens_in + tokens_in,
                tokens_out=old.tokens_out,
                cost_usd=old.cost_usd + cost_usd,
                unpriced=old.unpriced,
                estimated=old.estimated,
                estimators=tuple(sorted({*old.estimators, estimator})),
            )

    def snapshot(self) -> dict[tuple[str | None, str | None], LedgerEntry]:
        """Return a copy of the totals, keyed by `(principal, endpoint)`."""
        with self._lock:
            return dict(self._totals)


#: The default ledger for callers that pass none; the server uses its app's own.
LEDGER = Ledger()


def _charge(
    host,
    res,
    principal,
    tokens_in,
    tokens_out,
    ledger: Ledger,
    cache: CacheUsage,
    *,
    input_text: str | None = None,
    output_text: str | None = None,
    served: bool = True,
    input_body: Mapping[str, Any] | None = None,
):
    hidden = getattr(res, "_hidden_params", None)
    hidden = hidden if isinstance(hidden, dict) else {}
    endpoint = hidden.get("routellm_endpoint")
    cached = bool(hidden.get("routellm_cached"))
    estimation = getattr(host, "usage_estimation", None)
    settled = None
    if estimation is not None and (tokens_in is None or tokens_out is None):
        settled = estimation.settle(
            host,
            endpoint,
            tokens_in,
            tokens_out,
            input_text=input_text,
            output_text=output_text if output_text is not None else _answer_text(res, hidden),
            served=served,
            cached=cached,
            cache=cache,
            input_body=input_body,
        )
    estimator = None
    if settled is not None:
        tokens_in, tokens_out, estimator = settled.tokens_in, settled.tokens_out, settled.estimator
    fields = request_cost(
        host,
        endpoint,
        tokens_in,
        tokens_out,
        hidden.get("routellm_path"),
        cached=cached,
        cache=cache,
    )
    if settled is not None:
        fields = {**fields, "cost_usd": settled.cost_usd}
    provider = hidden.get("routellm_provider")
    credential = hidden.get("routellm_credential")
    extra = {"estimator": estimator} if estimator else {}
    record_with_facts = getattr(ledger, "record_with_facts", None)
    at = None
    if record_with_facts is not None:
        at = record_with_facts(
            principal,
            endpoint,
            tokens_in,
            tokens_out,
            fields["cost_usd"],
            provider=provider,
            credential=credential,
            **extra,
        )
    else:
        ledger.record(principal, endpoint, tokens_in, tokens_out, fields["cost_usd"], **extra)
    if settled is not None and settled.pending is not None:
        correct = getattr(ledger, "record_correction", None)

        def apply(delta_in: int, delta_cost: float, name: str) -> None:
            correct(
                principal,
                endpoint,
                delta_in,
                delta_cost,
                estimator=name,
                provider=provider,
                credential=credential,
                at=at,
            )

        if correct is not None:
            estimation.refine(settled, host, apply)
    return fields, tokens_in, tokens_out


def _answer_text(res: Any, hidden: Mapping[str, Any]) -> str | None:
    """The answer's text: what a stream guard collected, else the response's own."""
    if "routellm_output_text" in hidden:
        return hidden["routellm_output_text"]
    from routellm.usage_estimate import response_text

    return response_text(res)


def charge_response(
    host: Any,
    res: Any,
    principal: str | None,
    *,
    ledger: Ledger = LEDGER,
    input_text: str | None = None,
    input_body: Mapping[str, Any] | None = None,
) -> dict[str, float | None]:
    """Price a whole response, record it on `ledger`, return its cost fields.

    `input_text` is the request's text, what an estimate of the prompt
    tokens counts when the upstream reported none (`host.usage_estimation`).
    """
    usage = getattr(res, "usage", None)
    tokens_in, tokens_out = usage_tokens(usage)
    if getattr(host, "usage_estimation", None) is not None and (tokens_in, tokens_out) == (0, 0):
        # litellm fills a missing usage with zeros; an answer with text that cost
        # nothing is one whose upstream reported none.
        from routellm.usage_estimate import response_text

        if response_text(res):
            tokens_in = tokens_out = None
    fields, _, _ = _charge(
        host,
        res,
        principal,
        tokens_in,
        tokens_out,
        ledger,
        cache_usage(usage),
        input_text=input_text,
        input_body=input_body,
    )
    return fields


def stream_charger(
    host: Any,
    res: Any,
    principal: str | None,
    then: Callable[..., None] | None,
    *,
    ledger: Ledger = LEDGER,
    input_text: str | None = None,
    input_body: Mapping[str, Any] | None = None,
) -> Callable[[str, str | None, Any, Any], None]:
    """Return a stream-end callback that prices the stream, then calls `then`.

    The callback takes `(outcome, reason, tokens_in, tokens_out)`, the
    counts the stream reported, and `usage=`, the usage object they came
    from, whose cached tokens it prices. `then` gets the four, the
    `cache_tokens` counts, any further keywords, and `cost_usd` and
    `baseline_cost_usd`; not `usage` itself. A stream whose upstream
    reported no usage is estimated from `input_text` and the answer text
    the stream guard collected (`host.usage_estimation`); `then` gets the
    estimated counts.
    """

    def done(outcome, reason, tokens_in, tokens_out, usage=None, output_text=None, **extra) -> None:
        cache = cache_usage(usage)
        fields, tokens_in, tokens_out = _charge(
            host,
            res,
            principal,
            tokens_in,
            tokens_out,
            ledger,
            cache,
            input_text=input_text,
            output_text=output_text,
            served=outcome == "served",
            input_body=input_body,
        )
        if then is not None:
            then(outcome, reason, tokens_in, tokens_out, **cache_tokens(usage), **extra, **fields)

    return done
