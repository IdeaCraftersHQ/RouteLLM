"""Traffic management and load balancing for model endpoints.

Provides load balancing strategies and traffic rules for distributing
requests across multiple model endpoints.
"""

import logging
import random
import re
from typing import Any

from pydantic import BaseModel, ConfigDict

from routellm.types import ModelPair

logger = logging.getLogger(__name__)


class LoadBalancerEndpoint(BaseModel):
    """Configuration for a single load balancer endpoint.

    Attributes
    ----------
    model : str
        Model name at this endpoint.
    weight : float, optional
        Weight for weighted strategy (default 1.0).
    api_key : str, optional
        API key for this endpoint (default None).
    api_base : str, optional
        API base URL for this endpoint (default None).

    Unknown fields are refused.
    """

    model_config = ConfigDict(extra="forbid")

    model: str
    weight: float = 1.0
    api_key: str | None = None
    api_base: str | None = None


class LoadBalancerConfig(BaseModel):
    """Configuration for load balancer.

    Attributes
    ----------
    strategy : str, optional
        Load balancing strategy: "weighted" or "round-robin" (default "weighted").
    endpoints : list[LoadBalancerEndpoint]
        List of available endpoints.

    Unknown fields are refused.
    """

    model_config = ConfigDict(extra="forbid")

    strategy: str = "weighted"  # weighted, round-robin
    endpoints: list[LoadBalancerEndpoint]


class NoAllowedTarget(ValueError):
    """Every target of a load balancer was refused by the caller's check."""


class LoadBalancer:
    """Load balancer for distributing requests across endpoints.

    Supports weighted random and round-robin strategies for endpoint selection.
    """

    def __init__(self, config: LoadBalancerConfig):
        """Initialize load balancer.

        Parameters
        ----------
        config : LoadBalancerConfig
            Load balancer configuration.
        """
        self.config = config
        self._current_index = 0

    def select(self, allowed=None) -> LoadBalancerEndpoint:
        """Select endpoint based on configured strategy.

        Parameters
        ----------
        allowed : callable, optional
            `(model) -> bool`. A target it refuses is never selected,
            whatever the strategy; the round-robin index moves past it.

        Returns
        -------
        LoadBalancerEndpoint
            Selected endpoint.

        Raises
        ------
        ValueError
            If no endpoints are configured.
        NoAllowedTarget
            If `allowed` refuses every endpoint.
        """
        if not self.config.endpoints:
            raise ValueError("No endpoints configured for load balancer")

        pool = self.config.endpoints
        if allowed is not None:
            pool = [e for e in pool if allowed(e.model)]
            if not pool:
                raise NoAllowedTarget("no load balancer target is allowed")

        if self.config.strategy == "weighted":
            total_weight = sum(e.weight for e in pool)
            r = random.uniform(0, total_weight)
            upto = 0
            for e in pool:
                if upto + e.weight >= r:
                    return e
                upto += e.weight
        elif self.config.strategy == "round-robin":
            size = len(self.config.endpoints)
            for _ in range(size):
                e = self.config.endpoints[self._current_index]
                self._current_index = (self._current_index + 1) % size
                if e in pool:
                    return e

        return pool[0]


class TrafficRule(BaseModel):
    """Rule for conditional routing based on request payload.

    A rule matches when every condition it sets holds; one that sets
    none matches every request. The first matching rule's pair replaces
    the tier tree for that request.

    Attributes
    ----------
    name : str, optional
        Recorded on the decision path as `traffic_rule`; the rule's
        index when unset.
    pattern : str, optional
        Regex searched, case-insensitively, in the prompt text (the
        last message's text).
    min_output_cap, max_output_cap : int, optional
        Bounds on the request's output cap, `max_completion_tokens`
        else `max_tokens` (see `output_cap`), not on the prompt. A
        request that sets neither fails `min_output_cap` and passes
        `max_output_cap`.
    strong_model, weak_model : str
        The pair routed between.

    Unknown fields are refused: a condition the rule does not have must
    not be dropped, or the rule would match more than its author meant.
    """

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    pattern: str | None = None  # Regex pattern for prompt
    min_output_cap: int | None = None
    max_output_cap: int | None = None
    strong_model: str
    weak_model: str


def output_cap(request_params: dict[str, Any]) -> int | None:
    """The request's cap on the answer's length, None when it sets none.

    `max_completion_tokens` when set, else `max_tokens`: OpenAI's newer
    name for the cap wins over the older one, as upstreams read them.
    """
    cap = request_params.get("max_completion_tokens")
    return cap if cap is not None else request_params.get("max_tokens")


def rule_label(index: int, rule: TrafficRule) -> str:
    """`traffic rule <index>`, with the rule's name when it has one, for messages."""
    return f"traffic rule {index}" + (f" ({rule.name!r})" if rule.name else "")


class TrafficManager:
    """Handles conditional routing and load balancing logic."""

    def __init__(
        self,
        rules: list[TrafficRule] | None = None,
        load_balancers: dict[str, LoadBalancer] | None = None,
    ):
        self.rules = rules or []
        self.load_balancers = load_balancers or {}

    def get_model_pair(self, prompt: str, request_params: dict[str, Any]) -> ModelPair | None:
        """Check rules to see if we should override the model pair."""
        found = self.match(prompt, request_params)
        return found[1] if found is not None else None

    def match(
        self, prompt: str, request_params: dict[str, Any]
    ) -> tuple[str | int, ModelPair] | None:
        """Return `(rule label, pair)` of the first matching rule, else None.

        The label is the rule's `name`, or its index in `rules`.
        """
        for index, rule in enumerate(self.rules):
            # Check pattern
            if rule.pattern:
                if not re.search(rule.pattern, str(prompt), re.IGNORECASE):
                    continue

            # Check the output cap
            cap = output_cap(request_params)
            if rule.min_output_cap is not None and (cap is None or cap < rule.min_output_cap):
                continue
            if rule.max_output_cap is not None and cap is not None and cap > rule.max_output_cap:
                continue

            label = rule.name if rule.name is not None else index
            return label, ModelPair(strong=rule.strong_model, weak=rule.weak_model)

        return None

    def balance(self, model_name: str, allowed=None) -> tuple[str, str | None, str | None]:
        """Return (model, api_key, api_base) if a load balancer exists for this model.

        `allowed` is passed to `LoadBalancer.select`.
        """
        if model_name in self.load_balancers:
            endpoint = self.load_balancers[model_name].select(allowed)
            return endpoint.model, endpoint.api_key, endpoint.api_base
        return model_name, None, None
