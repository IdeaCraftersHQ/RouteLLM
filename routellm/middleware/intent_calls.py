"""Provider calls the intent middleware makes, and how they fail.

An intent call that fails at runtime (a provider or network error, a
timeout, an answer that cannot be read) becomes `IntentUnavailable`,
logged at warning level with the cause's class name only. Anything else
raised during the call is the gateway's own bug and propagates.
"""

import logging
from typing import Any

from openai import OpenAIError

from routellm.ollama_models import contain_call
from routellm.types import IntentUnavailable

#: Failures a provider call can raise at runtime. LiteLLM maps every
#: provider, network and timeout failure onto openai's exception tree:
#: `litellm.exceptions.APIConnectionError`, `Timeout`, `RateLimitError`,
#: `ServiceUnavailableError`, `AuthenticationError`, `BadRequestError`
#: and the rest all derive from `openai.OpenAIError`.
PROVIDER_ERRORS: tuple[type[BaseException], ...] = (OpenAIError,)


def unavailable(logger: logging.Logger, what: str, reason: str) -> IntentUnavailable:
    """Log a failed intent call on `logger` and return the exception to raise.

    Parameters
    ----------
    logger : logging.Logger
        The calling module's logger, so the record names its source.
    what : str
        The call that failed, e.g. "intent detection".
    reason : str
        The cause's class name or a fixed phrase. Never the error text,
        which can echo the prompt or part of a key.
    """
    logger.warning("intent unavailable: %s failed: %s", what, reason)
    return IntentUnavailable(reason)


def _answer_text(response: Any) -> str | None:
    """The text of a chat completion's first choice, or None if it has none."""
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    content = getattr(getattr(choices[0], "message", None), "content", None)
    return content if isinstance(content, str) else None


def complete(logger: logging.Logger, what: str, params: dict[str, Any], content: str) -> str:
    """Make one classification call and return its answer text.

    Parameters
    ----------
    logger : logging.Logger
        The calling module's logger.
    what : str
        The call being made, named in the warning on failure.
    params : dict
        litellm `completion` kwargs other than `messages`.
    content : str
        The single user message.

    Raises
    ------
    IntentUnavailable
        If the provider call failed or the answer carries no text.
    """
    # Imported here: litellm is heavy, and the module that imports this
    # one is imported by the server before litellm is needed.
    from litellm import completion

    contain_call(params)
    try:
        response = completion(**params, messages=[{"role": "user", "content": content}])
    except PROVIDER_ERRORS as e:
        # `from None`: the cause's message can echo the prompt.
        raise unavailable(logger, what, type(e).__name__) from None
    text = _answer_text(response)
    if text is None:
        raise unavailable(logger, what, "malformed answer")
    return text
