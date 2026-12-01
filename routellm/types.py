"""Type definitions and protocols for routellm routing system.

This module defines the core data structures and protocols used throughout
routellm for model routing and middleware operations.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    pass


@dataclass
class ModelPair:
    """Pair of strong and weak models for routing.

    Attributes
    ----------
    strong : str
        Name of the stronger/more capable model.
    weak : str
        Name of the weaker/cheaper model.
    """

    strong: str
    weak: str


class IntentUnavailable(Exception):
    """Intent detection could not run for this prompt.

    Raised by a detector or middleware when the call it depends on
    failed at runtime: a provider or network error, a timeout, or an
    answer it could not read. It is not a classification, not even
    `general`: the controller leaves the request in the tier it
    addressed, routes it as if no middleware had spoken, and records
    `intent_unavailable` on the decision path. Never carries prompt
    text or error text from upstream.

    Attributes
    ----------
    reason : str
        Short cause: the upstream exception class name, or a fixed
        phrase such as "malformed answer".
    """

    def __init__(self, reason: str):
        super().__init__(f"intent unavailable: {reason}")
        self.reason = reason


class Middleware(Protocol):
    """Protocol for middleware that can modify controller behavior.

    Middleware allows customization of routing behavior by dynamically
    selecting model pairs based on prompt content, or by naming the
    tier the request should enter.
    """

    def get_model_pair(self, prompt: str) -> "ModelPair":
        """Get a model pair based on the prompt.

        Parameters
        ----------
        prompt : str
            User input prompt.

        Returns
        -------
        ModelPair or None
            Model pair to use for this prompt, or None to use default.

        Raises
        ------
        IntentUnavailable
            If the middleware could not decide for this prompt; the
            controller then treats it as having returned None.
        """
        ...

    def get_tier(self, prompt: str) -> str | None:
        """Get the tier this prompt should be routed through.

        Optional: the controller looks it up with `getattr`, so a
        middleware carrying only `get_model_pair` keeps working. A
        returned tier applies only when the addressed tier accepts
        intent routing; otherwise it is ignored and noted on the path.

        Parameters
        ----------
        prompt : str
            User input prompt.

        Returns
        -------
        str or None
            Tier to enter, or None to leave the request where it was.

        Raises
        ------
        IntentUnavailable
            If the middleware could not decide for this prompt; the
            request stays where it was and the path says so.
        """
        ...
