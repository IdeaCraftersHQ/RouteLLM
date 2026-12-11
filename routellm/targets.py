"""Several keys behind one endpoint, and weighted groups of endpoints.

Two config shapes, both off unless written.

`keys:` on an endpoint lists credentials (and optionally bases) that
all serve the same endpoint, which stays one routing identity::

    endpoints:
      cloud:
        model: openai/gpt-4o
        keys:
          - {api_key_env: OPENAI_KEY_A, weight: 3}
          - {api_key_env: OPENAI_KEY_B}
          - {name: azure, api_key_env: AZURE_KEY, api_base: https://example.invalid/v1}

`groups:` names a weighted set of sibling endpoints usable as a tier
side, each member keeping its own identity::

    groups:
      cloud_pool:
        members: {cloud_a: 3, cloud_b: 1}

This module holds the config models and the selection rule both share;
`routellm.target_walk` applies them to a request. See
docs/keys-and-groups.md.
"""

import difflib
import re
from collections.abc import Callable, Iterable
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    ValidationInfo,
    model_validator,
)

from routellm.credentials import (
    CREDENTIAL_ID_PATTERN,
    PROVIDER_PATTERN,
    CredentialFacts,
    CredentialSpec,
    endpoint_credential_facts,
    refuse_secret_fields,
    sanitize_credential_name,
)

__all__ = [
    "CredentialFacts",
    "CredentialSpec",
    "EndpointKey",
    "Group",
    "Weight",
    "check_keys",
    "endpoint_credential_facts",
    "slot",
    "weighted_order",
]

_NAME = re.compile(r"^[A-Za-z0-9_]+$")

#: A positive, finite weight; a bool is refused rather than read as 1.
Weight = Annotated[StrictInt | StrictFloat, Field(gt=0, allow_inf_nan=False)]


def _refuse_unknown(kind: str, data: Any, fields: Iterable[str]) -> None:
    if not isinstance(data, dict):
        return
    known = sorted(fields)
    for key in data:
        if key in known:
            continue
        hint = difflib.get_close_matches(str(key), known, n=1)
        raise ValueError(
            f"{kind}: unknown key {key!r}"
            + (f" (did you mean {hint[0]!r}?)" if hint else "")
            + f"; allowed keys: {', '.join(known)}"
        )


class EndpointKey(BaseModel):
    """One credential of an endpoint that lists `keys:`.

    Attributes
    ----------
    name : str
        What the key is called in the decision path, the audit event,
        logs and traces. Defaults to `api_key_env`: a variable name is
        not a secret. Matches `[A-Za-z0-9_]+`, unique per endpoint.
    api_key_env : str
        Name of the environment variable holding the key, read at call
        time. Never the key itself.
    weight : int or float
        Share of the first pick among the endpoint's usable keys.
        Positive; default 1.
    api_base : str, optional
        Base URL for calls made with this key; the endpoint's otherwise.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str = ""
    api_key_env: str | None = None
    weight: Weight = 1
    api_base: str | None = None
    credential: str | None = None
    provider: str | None = None
    tags: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _refuse_unknown_keys(cls, data: Any) -> Any:
        refuse_secret_fields("endpoint key", data)
        _refuse_unknown("endpoint key", data, cls.model_fields)
        return data

    @model_validator(mode="after")
    def _name(self, info: ValidationInfo) -> "EndpointKey":
        resolved = bool((info.context or {}).get("resolved_credentials"))
        if self.provider is not None and not PROVIDER_PATTERN.match(self.provider):
            raise ValueError(
                f"endpoint key: provider {self.provider!r} must match ^[A-Za-z0-9_.-]+$"
            )
        if self.credential is not None:
            if not CREDENTIAL_ID_PATTERN.match(self.credential):
                raise ValueError(
                    f"endpoint key: credential {self.credential!r} must match "
                    "^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$"
                )
            if not resolved and self.api_key_env is not None:
                raise ValueError(
                    "endpoint key: cannot set both `credential` and `api_key_env`; use one"
                )
            if resolved and (self.api_key_env is None or not self.api_key_env.strip()):
                raise ValueError("endpoint key: `api_key_env` must name an environment variable")
            if "/" in self.credential:
                prefix = self.credential.split("/", 1)[0]
                if self.provider is None:
                    self.provider = prefix
                elif self.provider != prefix:
                    raise ValueError(
                        f"endpoint key: provider {self.provider!r} does not match "
                        f"credential {self.credential!r} prefix {prefix!r}"
                    )
            if not self.name:
                self.name = sanitize_credential_name(self.credential)
        else:
            if self.api_key_env is None or not self.api_key_env.strip():
                raise ValueError("endpoint key: `api_key_env` must name an environment variable")
            if not self.name:
                self.name = self.api_key_env
        if not _NAME.match(self.name):
            raise ValueError(
                f"endpoint key name {self.name!r} must match [A-Za-z0-9_]+; "
                "set `name:` when the variable name does not"
            )
        return self


class Group(BaseModel):
    """A weighted set of sibling endpoints, usable as a tier side.

    Attributes
    ----------
    name : str
        Group name; shares the namespace of endpoints and tiers.
    members : dict[str, weight]
        Endpoint name to its positive weight, in declared order, which
        is the order of the fallbacks after the weighted pick.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    members: dict[str, Weight] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _refuse_unknown_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            _refuse_unknown(f"group {data.get('name')!r}", data, cls.model_fields)
        return data

    @model_validator(mode="after")
    def _validate_name(self) -> "Group":
        if not _NAME.match(self.name):
            raise ValueError(
                f"Invalid group name: {self.name!r}. Names must match [A-Za-z0-9_]+ (no hyphens)."
            )
        return self


def check_keys(endpoint: str, keys: list[EndpointKey], api_key_env: str | None, pay: bool) -> None:
    """Refuse a `keys:` list an endpoint cannot carry.

    Raises
    ------
    ValueError
        Naming the endpoint: `keys` beside `api_key_env`, a repeated key
        name, or a per-key `api_base` on a `pay: true` endpoint (the
        payment scope and per-base caps are keyed on the endpoint's one
        base, so a second base could be charged unscoped).
    """
    if api_key_env is not None:
        raise ValueError(
            f"endpoint {endpoint!r} sets both `keys` and `api_key_env`; "
            "list every credential under `keys` and drop `api_key_env`."
        )
    seen: set[str] = set()
    for key in keys:
        if key.name in seen:
            raise ValueError(
                f"endpoint {endpoint!r} lists key {key.name!r} twice; "
                "give each entry a distinct `name:`."
            )
        seen.add(key.name)
    if pay and any(key.api_base for key in keys):
        raise ValueError(
            f"endpoint {endpoint!r} has `pay: true` and a key with its own `api_base`; "
            "the payment scope and caps are per endpoint base, so a payable endpoint's "
            "keys must share its `api_base`."
        )


def slot(endpoint: str, key: str | None) -> str:
    """The resilience name of one key of an endpoint; the endpoint itself without a key."""
    return endpoint if key is None else f"{endpoint}#{key}"


def weighted_order(
    entries: list[tuple[str, float]],
    rnd: Callable[[], float],
    head: str | None = None,
) -> list[str]:
    """Return `entries` names: one drawn by weight first, the rest in declared order.

    Parameters
    ----------
    entries : list[tuple[str, float]]
        `(name, weight)` in declared order.
    rnd : callable
        `() -> float` in [0, 1); injectable so a test fixes the draw.
    head : str, optional
        Taken first instead of drawing.
    """
    if not entries:
        return []
    if head is None:
        point = rnd() * sum(weight for _, weight in entries)
        head = entries[-1][0]
        upto = 0.0
        for name, weight in entries:
            upto += weight
            if point < upto:
                head = name
                break
    return [head, *(name for name, _ in entries if name != head)]
