"""OpenTelemetry spans for the request pipeline (`telemetry:` section).

Off unless `telemetry.enabled`. Off, nothing here imports OpenTelemetry
and every hook returns after one `None` check. On, each
`/v1/chat/completions` request (and every dialect adapter that runs the
same pipeline) gets one server span, with children for the decision
step, each router call and each upstream attempt. See docs/tracing.md.

Spans go to a tracer provider of this module's own, never the global
one: setting the global provider would also switch on any framework or
library that instruments itself from it.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from routellm.scoring import run_sync, steps_of

logger = logging.getLogger(__name__)

TELEMETRY_HINT = "telemetry.enabled needs OpenTelemetry: pip install 'routellm[telemetry]'"

#: Instrumentation scope of every span.
SCOPE = "routellm"


class TelemetryConfig(BaseModel):
    """The `telemetry:` section. Off unless `enabled`."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    service_name: str = "routellm"
    #: OTLP/HTTP traces URL (`.../v1/traces`); unset, the OTEL_* variables apply.
    endpoint: str | None = None
    #: Name of the variable holding OTLP headers, `key=value,...`.
    headers_env: str | None = None
    sample_ratio: float = Field(1.0, ge=0.0, le=1.0)
    capture_content: bool = False


_config: TelemetryConfig | None = None
_provider: Any = None
#: The guard every hook checks first: None means tracing is off.
_tracer: Any = None


class _Request:
    """What one request's hooks share: its span and its open attempt spans."""

    def __init__(self, span):
        self.span = span
        self.open: list = []


_current: ContextVar[_Request | None] = ContextVar("routellm_telemetry_request", default=None)


def _exporter(config: TelemetryConfig):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.util.re import parse_env_headers

    headers = None
    if config.headers_env:
        headers = dict(parse_env_headers(os.environ[config.headers_env], liberal=True))
    return OTLPSpanExporter(endpoint=config.endpoint, headers=headers)


def configure(config: TelemetryConfig) -> None:
    """Start tracing as `config` says; a disabled config leaves it off.

    Raises
    ------
    ConfigError
        Enabled without the `telemetry` extra installed, or with
        `headers_env` naming an unset variable.
    """
    global _config, _provider, _tracer
    shutdown()
    if not config.enabled:
        return
    from routellm.config import ConfigError

    if config.headers_env and config.headers_env not in os.environ:
        raise ConfigError(f"telemetry.headers_env names {config.headers_env}, which is not set")
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

        exporter = _exporter(config)
    except ImportError as exc:
        raise ConfigError(TELEMETRY_HINT) from exc

    provider = TracerProvider(
        resource=Resource.create({"service.name": config.service_name}),
        sampler=ParentBased(TraceIdRatioBased(config.sample_ratio)),
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    _config, _provider = config, provider
    _tracer = provider.get_tracer(SCOPE)
    logger.info("telemetry on: service %s, sample %s", config.service_name, config.sample_ratio)


def shutdown() -> None:
    """Flush and stop tracing; a no-op when it is off."""
    global _config, _provider, _tracer
    provider, _tracer, _provider, _config = _provider, None, None, None
    if provider is not None:
        provider.shutdown()


# --- the request span ---------------------------------------------------------


def traced_request(fn=None, *, operation: str = "chat"):
    """Wrap `fn(request, http_request, ...)`, a request pipeline, in the request span.

    Bare (`@traced_request`) for the chat pipeline; `operation` names
    another (`@traced_request(operation="embeddings")`) as
    `gen_ai.operation.name`.
    """
    if fn is None:
        return functools.partial(traced_request, operation=operation)

    @functools.wraps(fn)
    async def wrapper(request, http_request, *args, **kwargs):
        if _tracer is None:
            return await fn(request, http_request, *args, **kwargs)
        return await _traced(fn, request, http_request, args, kwargs, operation)

    return wrapper


async def _traced(fn, request, http_request, args, kwargs, operation="chat"):
    from opentelemetry import context, propagate, trace

    route = getattr(http_request.scope.get("route"), "path", None) or http_request.url.path
    attrs = {
        "http.request.method": http_request.method,
        "http.route": route,
        "gen_ai.operation.name": operation,
        "gen_ai.request.model": request.model,
        "routellm.stream": bool(getattr(request, "stream", False)),
    }
    # One server span per request: under a framework that already opened
    # one, this span is its child; otherwise it is the server span, under
    # the caller's `traceparent` when there is one.
    if trace.get_current_span().get_span_context().is_valid:
        parent, kind, name = None, trace.SpanKind.INTERNAL, "routellm.request"
    else:
        parent = propagate.extract(http_request.headers)
        kind, name = trace.SpanKind.SERVER, f"{http_request.method} {route}"
    span = _tracer.start_span(name, context=parent, kind=kind, attributes=attrs)
    req = _Request(span)
    token = context.attach(trace.set_span_in_context(span, parent))
    mark = _current.set(req)
    try:
        response = await fn(request, http_request, *args, **kwargs)
    except BaseException as exc:
        span.record_exception(exc)
        _finish(req, http_request, 500)
        raise
    finally:
        _current.reset(mark)
        context.detach(token)

    status = getattr(response, "status_code", 200)
    body = getattr(response, "body_iterator", None)
    if body is None or status >= 300:
        _finish(req, http_request, status)
        return response

    async def iterate():
        try:
            async for part in body:
                yield part
        finally:
            _finish(req, http_request, status)

    response.body_iterator = iterate()
    return response


def _finish(req: _Request, http_request, status: int) -> None:
    from opentelemetry.trace import StatusCode

    span = req.span
    principal = getattr(getattr(http_request.state, "principal", None), "principal", None)
    declared = getattr(getattr(http_request.state, "request_class", None), "data_class", None)
    outcome = "served" if status < 400 else "refused" if status < 500 else "failed"
    span.set_attributes(
        _clean(
            {
                "http.response.status_code": status,
                "routellm.outcome": outcome,
                "routellm.principal": principal,
                "routellm.data_class": declared,
            }
        )
    )
    if status >= 500:
        span.set_attribute("error.type", str(status))
        span.set_status(StatusCode.ERROR)
    for left in req.open:
        _end_attempt(left, "abandoned")
    req.open.clear()
    span.end()


def note(**fields: Any) -> None:
    """Set `routellm.<name>` attributes on the current request span."""
    if _tracer is None:
        return
    req = _current.get()
    if req is not None:
        req.span.set_attributes(_clean({f"routellm.{k}": v for k, v in fields.items()}))


def routed(path: list[dict], used: str, res: Any, host: Any) -> None:
    """Record what routing settled on, from the final decision path."""
    if _tracer is None:
        return
    req = _current.get()
    if req is None:
        return
    first = path[0] if path else {}
    last = path[-1] if path else {}
    forced = [e["capability_requirement"] for e in path if e.get("capability_forced")]
    hidden = getattr(res, "_hidden_params", None) or {}
    cached = bool(hidden.get("routellm_cached"))
    group = None
    if getattr(host, "endpoints", None) is not None:
        from routellm.target_walk import attempt_labels

        group = attempt_labels(host.endpoints, path)(used, None).get("group")
    attrs = {
        "routellm.endpoint": used,
        "routellm.cache.hit": cached,
        "routellm.sticky": first.get("sticky"),
        "routellm.sticky_reason": first.get("sticky_reason"),
        "routellm.capability_forced": bool(forced),
        "routellm.capability_requirement": [str(r) for r in forced] or None,
        "routellm.fallback_from": last.get("fallback_from"),
        "routellm.pair_from": last.get("pair_from"),
        "routellm.traffic_rule": last.get("traffic_rule"),
        "routellm.canary": last.get("canary"),
        "routellm.request_fallback": next(
            (e["request_fallback"] for e in path if "request_fallback" in e), None
        ),
        "routellm.key": last.get("key"),
        "routellm.group": group,
    }
    req.span.set_attributes(_clean(attrs))
    if cached:
        _usage(req.span, getattr(res, "usage", None), host, used, cached=True)


# --- child spans --------------------------------------------------------------


async def decide(classify):
    """Await the decision step's coroutine inside its own span."""
    if _tracer is None:
        return await classify
    from opentelemetry.trace import StatusCode

    with _tracer.start_as_current_span("routellm.decide") as span:
        try:
            decision = await classify
        except Exception as exc:
            span.set_status(StatusCode.ERROR, type(exc).__name__)
            raise
        view = decision.as_dict() if hasattr(decision, "as_dict") else {}
        keep = ("data_class", "source", "intent", "area", "confidence")
        span.set_attributes(_clean({f"routellm.decision.{k}": view.get(k) for k in keep}))
        return decision


def call_router(tier: str | None, run, router: str, threshold: float, prompt: str, pair):
    """Call `run(router, threshold, prompt, pair)` inside a router span."""
    return run_sync(call_router_steps(tier, run, router, threshold, prompt, pair))


def call_router_steps(tier: str | None, run, router: str, threshold: float, prompt: str, pair):
    """`call_router` as walk steps: `run` may yield `Score` requests (see `routellm.scoring`).

    The span opens before the router is asked and closes once its result
    is back, whichever driver runs the steps, so it covers the score
    whether it ran inline or in a worker thread.
    """
    if _tracer is None:
        return (yield from steps_of(run, router, threshold, prompt, pair))
    attrs = {
        "routellm.tier": tier,
        "routellm.router.name": router,
        "routellm.router.threshold": threshold,
    }
    name = f"routellm.route {router}"
    with _tracer.start_as_current_span(name, attributes=_clean(attrs)) as span:
        result = yield from steps_of(run, router, threshold, prompt, pair)
        picked, win_rate, *extra = result
        side = "strong" if picked == pair.strong else "weak" if picked == pair.weak else None
        notes = extra[0] if extra else {}
        span.set_attributes(
            _clean(
                {
                    "routellm.router.win_rate": win_rate,
                    "routellm.router.picked": str(picked),
                    "routellm.router.side": side,
                    "routellm.router.gate": notes.get("gate"),
                    "routellm.router.sticky_side": notes.get("sticky_side"),
                }
            )
        )
        return result


def attempt(
    *, host, model: str, streaming: bool, messages, reqs, labels=None, operation: str = "chat"
):
    """The attempt-span observer for `attempts.Attempts.observe`; None when tracing is off.

    Each call it runs is one upstream attempt, numbered and given its
    reason by the `Attempt` it is handed. A stream's span stays open
    until the stream ends. `labels` (`key`, `group`) become
    `routellm.key` and `routellm.group`: the name of the endpoint key
    used, never its value. `operation` names the span (`chat`,
    `embeddings`); content is captured on a `chat` attempt only.
    """
    if _tracer is None:
        return None

    async def traced(call, seen):
        return await _attempt(call, seen, host, model, streaming, messages, reqs, labels, operation)

    return traced


async def _attempt(
    call, seen, host, model, streaming, messages, reqs, labels=None, operation="chat"
):
    from opentelemetry import trace

    req = _current.get()
    endpoint = seen.endpoint
    provider = model.split("/", 1)[0] if "/" in model else None
    attrs = {
        "gen_ai.operation.name": operation,
        "gen_ai.request.model": model,
        "gen_ai.provider.name": provider,
        "routellm.endpoint": endpoint,
        "routellm.key": (labels or {}).get("key"),
        "routellm.group": (labels or {}).get("group"),
        "routellm.request_fallback": (labels or {}).get("request_fallback"),
        "routellm.attempt.number": seen.number,
        "routellm.attempt.reason": seen.reason,
        "routellm.attempt.after_error": seen.after_error,
    }
    span = _tracer.start_span(
        f"{operation} {model}", kind=trace.SpanKind.CLIENT, attributes=_clean(attrs)
    )
    capture = operation == "chat" and _may_capture(host, reqs)
    if capture:
        span.set_attribute("gen_ai.input.messages", _input_messages(messages))
    try:
        with trace.use_span(span, end_on_exit=False):
            res = await call()
    except BaseException as exc:
        _fail(span, exc)
        raise
    span.set_attribute("routellm.attempt.outcome", "served")
    if not streaming:
        usage = getattr(res, "usage", None)
        _usage(span, usage, None, endpoint)
        if req is not None:
            _usage(req.span, usage, host, endpoint)
        if capture:
            span.set_attribute("gen_ai.output.messages", _output_messages(_reply(res)))
        span.end()
        return res

    if req is not None:
        req.open.append(span)

    def ended(chunks, error):
        if req is not None and span in req.open:
            req.open.remove(span)
        if error is not None:
            _fail(span, error)
            return
        usage = None
        for chunk in chunks:
            usage = getattr(chunk, "usage", None) or usage
        _usage(span, usage, None, endpoint)
        if req is not None:
            _usage(req.span, usage, host, endpoint)
        if capture:
            span.set_attribute("gen_ai.output.messages", _output_messages(_streamed(chunks)))
        span.end()

    res.also_on_end(ended)
    return res


def inject() -> dict[str, str]:
    """W3C trace context headers for the upstream call; empty when off."""
    if _tracer is None:
        return {}
    from opentelemetry import propagate

    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return carrier


# --- helpers ------------------------------------------------------------------


def _clean(attrs: dict[str, Any]) -> dict[str, Any]:
    """Drop the attributes that have no value: OpenTelemetry takes no None."""
    return {k: v for k, v in attrs.items() if v is not None}


def _fail(span, exc: BaseException) -> None:
    from opentelemetry.trace import StatusCode

    from routellm.failures import FailureClass, classify
    from routellm.resilience import _status_of

    failure = classify(exc)
    # A per-attempt timeout reaches the attempt as a cancellation.
    if isinstance(exc, asyncio.CancelledError):
        outcome = "cancelled"
    elif failure is FailureClass.SATURATED:
        outcome = "saturated"
    else:
        outcome = "timeout" if isinstance(exc, TimeoutError) else "failed"
    span.set_attributes(
        _clean(
            {
                "routellm.attempt.outcome": outcome,
                "routellm.attempt.failure_class": failure.value,
                "error.type": type(exc).__name__,
                "http.response.status_code": _status_of(exc),
            }
        )
    )
    span.set_status(StatusCode.ERROR, type(exc).__name__)
    span.end()


def _end_attempt(span, outcome: str) -> None:
    span.set_attribute("routellm.attempt.outcome", outcome)
    span.end()


def _usage(span, usage: Any, host, endpoint: str, cached: bool = False) -> None:
    """Token counts of `usage` on `span`, and with `host` the cost they come to."""
    from routellm.cost import served_cost, usage_tokens

    tokens_in, tokens_out = usage_tokens(usage)
    attrs = {"gen_ai.usage.input_tokens": tokens_in, "gen_ai.usage.output_tokens": tokens_out}
    if host is not None:
        attrs["routellm.cost_usd"] = served_cost(host, endpoint, usage, cached=cached)
    span.set_attributes(_clean(attrs))


def _may_capture(host, reqs) -> bool:
    """Whether text may go on a span: the trace store's rule, on this section's switch."""
    if _config is None or not _config.capture_content:
        return False
    from routellm.quality import capture_verdict

    return capture_verdict(True, getattr(host, "policy", None), reqs)[0]


def _text_parts(content: Any) -> list[dict[str, str]]:
    if isinstance(content, str):
        return [{"type": "text", "content": content}]
    if isinstance(content, list):
        return [
            {"type": "text", "content": part["text"]}
            if isinstance(part, dict) and isinstance(part.get("text"), str)
            else {"type": str(part.get("type") if isinstance(part, dict) else "unknown")}
            for part in content
        ]
    return []


def _input_messages(messages: Any) -> str:
    """`gen_ai.input.messages`: role and text parts of each message."""
    if not isinstance(messages, list):
        messages = [{"role": "user", "content": messages}]
    return json.dumps(
        [
            {"role": m.get("role"), "parts": _text_parts(m.get("content"))}
            for m in messages
            if isinstance(m, dict)
        ]
    )


def _output_messages(text: str | None) -> str:
    """`gen_ai.output.messages`: the answer's text."""
    return json.dumps([{"role": "assistant", "parts": _text_parts(text or "")}])


def _reply(res: Any) -> str | None:
    choices = getattr(res, "choices", None) or []
    message = getattr(choices[0], "message", None) if choices else None
    return getattr(message, "content", None)


def _streamed(chunks) -> str:
    out = []
    for chunk in chunks:
        for choice in getattr(chunk, "choices", None) or []:
            text = getattr(getattr(choice, "delta", None), "content", None)
            if text:
                out.append(text)
    return "".join(out)
