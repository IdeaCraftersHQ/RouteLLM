"""What kind of failure an upstream attempt ended in.

`classify` reads the exception's type first and its HTTP status second,
so the resilience layer, the fallback walk, the audit trail and the
traces all name a failure the same way. See docs/resilience.md.
"""

import asyncio
from contextvars import ContextVar
from enum import StrEnum
from typing import Any

import litellm.exceptions as llm

from routellm.concurrency import EndpointSaturated
from routellm.payment.types import PaymentRefused

__all__ = [
    "NOT_RETRIED",
    "FailureClass",
    "FirstTokenTimeout",
    "attempt_deadline",
    "classify",
    "failure_fields",
    "payment_refusal",
]


class FailureClass(StrEnum):
    CREDENTIAL = "credential"
    QUOTA = "quota"
    MODEL_ACCESS = "model_access"
    RATE_LIMIT = "rate_limit"
    TRANSIENT = "transient"
    CALLER_FAULT = "caller_fault"
    TIMEOUT = "timeout"
    FIRST_TOKEN_TIMEOUT = "first_token_timeout"
    CANCELLED = "cancelled"
    PAYMENT_REFUSED = "payment_refused"
    SATURATED = "saturated"


#: Classes a retry on the same endpoint cannot fix: given up at once and
#: never counted against the breaker, whatever `retry_on_codes` lists.
#: The walk still moves on. A caller fault is left to `retry_on_codes`,
#: which lists no 4xx but 429 by default.
NOT_RETRIED = frozenset(
    {
        FailureClass.CREDENTIAL,
        FailureClass.QUOTA,
        FailureClass.MODEL_ACCESS,
        FailureClass.PAYMENT_REFUSED,
        FailureClass.SATURATED,
    }
)

#: The running attempt's `asyncio.timeout`, so a cancellation it caused
#: reads as a timeout rather than as the caller going away.
attempt_deadline: ContextVar[asyncio.Timeout | None] = ContextVar(
    "routellm_attempt_deadline", default=None
)


class FirstTokenTimeout(TimeoutError):
    """A stream that sent nothing worth forwarding within its cutoff.

    Raised when an endpoint's `ttft_timeout_ms` passes before the first
    content-bearing chunk. A `TimeoutError`, so the resilience layer
    retries and counts it exactly as it does a per-attempt timeout.

    Attributes
    ----------
    endpoint : str
        The endpoint (or `endpoint/key` slot) that was cut off.
    cutoff_ms : int
        The cutoff that passed.
    """

    def __init__(self, endpoint: str, cutoff_ms: int):
        self.endpoint = endpoint
        self.cutoff_ms = cutoff_ms
        super().__init__(f"no first token from {endpoint} within {cutoff_ms} ms")


# Checked in order: a subclass before its base.
_TYPES: tuple[tuple[type[BaseException], FailureClass], ...] = (
    (EndpointSaturated, FailureClass.SATURATED),
    (FirstTokenTimeout, FailureClass.FIRST_TOKEN_TIMEOUT),
    (llm.ContextWindowExceededError, FailureClass.CALLER_FAULT),
    (llm.ContentPolicyViolationError, FailureClass.CALLER_FAULT),
    (llm.UnsupportedParamsError, FailureClass.CALLER_FAULT),
    (llm.AuthenticationError, FailureClass.CREDENTIAL),
    (llm.PermissionDeniedError, FailureClass.CREDENTIAL),
    (llm.NotFoundError, FailureClass.MODEL_ACCESS),
    (llm.BudgetExceededError, FailureClass.QUOTA),
    (llm.RateLimitError, FailureClass.RATE_LIMIT),
    (llm.Timeout, FailureClass.TIMEOUT),
    (llm.BadRequestError, FailureClass.CALLER_FAULT),
    (llm.UnprocessableEntityError, FailureClass.CALLER_FAULT),
    (llm.InternalServerError, FailureClass.TRANSIENT),
    (llm.ServiceUnavailableError, FailureClass.TRANSIENT),
    (llm.BadGatewayError, FailureClass.TRANSIENT),
    (llm.APIConnectionError, FailureClass.TRANSIENT),
    (TimeoutError, FailureClass.TIMEOUT),
    (ConnectionError, FailureClass.TRANSIENT),
)

_STATUS = {
    401: FailureClass.CREDENTIAL,
    402: FailureClass.QUOTA,
    403: FailureClass.CREDENTIAL,
    404: FailureClass.MODEL_ACCESS,
    408: FailureClass.TIMEOUT,
    429: FailureClass.RATE_LIMIT,
}

# Machine-readable `code` / `type` values some providers put in the error
# body; they refine a class the status alone gets wrong (OpenAI sends an
# exhausted quota as a 429).
_BODY_CODES = {
    "insufficient_quota": FailureClass.QUOTA,
    "model_not_found": FailureClass.MODEL_ACCESS,
}


def _chain(error: BaseException | None):
    """Yield `error` and everything it wraps, explicitly or implicitly, once."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = getattr(error, "original_exception", None) or error.__cause__ or error.__context__


def _body_code(error: BaseException) -> FailureClass | None:
    from routellm.resilience import _body_of

    body = _body_of(error)
    if body is None:
        return None
    inner = body.get("error")
    fields = [body, inner] if isinstance(inner, dict) else [body]
    for item in fields:
        for key in ("code", "type"):
            found = _BODY_CODES.get(str(item.get(key)))
            if found is not None:
                return found
    return None


def payment_refusal(error: BaseException | None) -> PaymentRefused | None:
    """The payment refusal `error` is or wraps, however deep; None without one."""
    for item in _chain(error):
        if isinstance(item, PaymentRefused):
            return item
    return None


def classify(error: BaseException) -> FailureClass:
    """Return the class of an upstream attempt's failure.

    In order: a cancellation (a timeout when the attempt's own deadline
    caused it); a payment refusal anywhere in the chain; a provider error
    code in the body; then, from the outermost exception inward, the
    first known exception type or HTTP status. Anything else is
    transient, which keeps the retry rules that applied before classes
    existed.
    """
    if isinstance(error, asyncio.CancelledError):
        deadline = attempt_deadline.get()
        if deadline is not None and deadline.expired():
            return FailureClass.TIMEOUT
        return FailureClass.CANCELLED
    if payment_refusal(error) is not None:
        return FailureClass.PAYMENT_REFUSED
    found = _body_code(error)
    if found is not None:
        return found
    for item in _chain(error):
        for kind, cls in _TYPES:
            if isinstance(item, kind):
                return cls
        status = getattr(item, "status_code", None)
        if isinstance(status, int):
            return _by_status(status)
    return FailureClass.TRANSIENT


def _by_status(status: int) -> FailureClass:
    if status in _STATUS:
        return _STATUS[status]
    if 400 <= status < 500:
        return FailureClass.CALLER_FAULT
    return FailureClass.TRANSIENT


def failure_fields(error: BaseException) -> dict[str, Any]:
    """The class of `error`, and a refusal's reason, for a walk entry."""
    fields: dict[str, Any] = {"failure_class": classify(error).value}
    refusal = payment_refusal(error)
    if refusal is not None:
        fields["refusal"] = refusal.reason
    return fields
