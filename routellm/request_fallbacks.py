"""Fallbacks a caller names on one request, tried after the gateway's own.

Carriage, either of (the same pair as the session id and the data class):

* header `X-RouteLLM-Fallbacks: <name>, <name>`;
* body `metadata.fallbacks`: a list of names, or the same comma list.

Both present and different is a 400. Each name is a configured tier,
endpoint or group; a provider model name is never accepted. At most
`MAX_FALLBACKS` names, none twice.

Order of trying: the routed pick and every fallback the gateway has for
it (keys, group members, pool members, the sibling), as without
request fallbacks; then each named fallback in order, with its own keys,
members and sibling. A tier is entered and walked as a routed tier is,
its routers run on the original prompt, and only when the walk reaches
it. A candidate already tried is not called again.

Permission and policy are settled before any upstream call:

1. the caller's policy principal must allow request fallbacks
   (`principals.<name>.fallbacks`, default false) and, when that is a
   list, every name must be on it. No policy, or no principal (auth
   off), allows none. A refusal is a 403, never an ignored list;
2. shape and names: 400 naming the offending entry;
3. once the request's class is known: a tier its class may not enter
   (or its routing policy does not allow), and an endpoint or group the
   class, the routing policy's tags or an egress gate refuses, is a 403
   for the whole request. Nothing is called, the routed pick included.

What is only unavailable at the time (cooling, saturated, open breaker,
a capability this request needs) is skipped and recorded on the walk,
as a routed candidate would be.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from routellm.class_tiers import check_entry_tier, route_error
from routellm.policy import PolicyDenied, PolicyError
from routellm.scoring import run_async
from routellm.target_walk import group_order

__all__ = [
    "HEADER",
    "MAX_FALLBACKS",
    "FallbackDenied",
    "FallbackInvalid",
    "Segment",
    "admit",
    "check_policy",
    "check_principal_names",
    "requested",
]

#: Request header naming the fallbacks, comma separated.
HEADER = "X-RouteLLM-Fallbacks"
#: The `metadata` field naming them.
METADATA_FIELD = "fallbacks"
#: Most fallbacks one request may name.
MAX_FALLBACKS = 4
#: Longest name accepted; longer ones are refused without being echoed.
MAX_NAME = 128


class FallbackInvalid(ValueError):
    """The request's fallback list is malformed or names something unknown (400)."""

    status = 400


class FallbackDenied(PolicyDenied):
    """A request fallback the caller or the request's class may not use (403)."""


class _Unfit(Exception):
    """A fallback tier that cannot serve this request; skipped, not refused."""


@dataclass
class Segment:
    """One stretch of the fallback walk: the routed pick's, or one request fallback's.

    `names` are the endpoints to try in order; `path` the decision path
    entries that chose them; `sibling` and `reference` the gateway's own
    fallback within it, as `Controller._models_to_try` returns them.
    `fallback` is the request fallback the stretch serves, None for the
    routed one. `via` holds, for a candidate reached by descending a
    tier-valued sibling, the tiers of that descent.
    """

    names: list[str]
    path: list[dict[str, Any]]
    sibling: str | None = None
    reference: str | None = None
    fallback: str | None = None
    skipped: list[dict[str, Any]] = field(default_factory=list)
    via: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def tiers(self, name: str) -> list[str | None]:
        """The tiers candidate `name` was reached through, outermost first."""
        return [entry.get("tier") for entry in self.path] + list(self.via.get(name, ()))


def _split(text: str) -> list[str]:
    return [part.strip() for part in text.split(",")]


def requested(headers: Mapping[str, str], metadata: Mapping[str, Any] | None) -> list[str] | None:
    """Return the fallbacks a request names, None when it names none.

    Raises
    ------
    FallbackInvalid
        If `metadata.fallbacks` is neither a list of strings nor a
        string, or the header and the field differ.
    """
    header = headers.get(HEADER)
    body = (metadata or {}).get(METADATA_FIELD)
    from_body = None
    if isinstance(body, str):
        from_body = _split(body)
    elif isinstance(body, list) and all(isinstance(item, str) for item in body):
        from_body = [item.strip() for item in body]
    elif body is not None:
        raise FallbackInvalid(
            f"metadata.{METADATA_FIELD} must be a list of names or a comma-separated string"
        )
    from_header = _split(header) if header is not None else None
    if from_header is not None and from_body is not None and from_header != from_body:
        raise FallbackInvalid(
            f"fallbacks differ between the {HEADER} header and metadata.{METADATA_FIELD}; send one"
        )
    names = from_header if from_header is not None else from_body
    if names is None or names == [""]:
        return None
    return names


def admit(names: Sequence[str] | None, principal: Any, policy: Any, registry) -> tuple[str, ...]:
    """Check permission, shape and names; return the fallbacks to use.

    Runs before anything else on the request, so a refused list never
    reaches a router, the cache or an upstream.

    Parameters
    ----------
    names : sequence of str, optional
        The names the request carries; None or empty is no fallback.
    principal : Principal, optional
        The authenticated caller; None when auth is off.
    policy : Policy, optional
        The loaded policy, whose `principals.<name>.fallbacks` grants
        the permission. None grants nothing.
    registry : EndpointRegistry
        Where names are looked up.

    Raises
    ------
    FallbackDenied
        The caller may not name fallbacks, or not this one.
    FallbackInvalid
        Too many names, an empty, over-long or repeated one, or one that
        is not a configured tier, endpoint or group.
    """
    if not names:
        return ()
    if isinstance(names, str) or not all(isinstance(n, str) for n in names):
        raise FallbackInvalid("fallbacks must be a list of names")
    who = getattr(principal, "principal", None)
    allowed = policy.principal_fallbacks(who) if policy is not None else False
    if allowed is False:
        raise FallbackDenied("request fallbacks are not allowed for this caller")
    if len(names) > MAX_FALLBACKS:
        raise FallbackInvalid(f"at most {MAX_FALLBACKS} fallbacks per request, got {len(names)}")
    endpoints = set(registry.names())
    seen: set[str] = set()
    for i, name in enumerate(names, 1):
        if not name:
            raise FallbackInvalid(f"fallback {i} is empty")
        if len(name) > MAX_NAME:
            raise FallbackInvalid(f"fallback {i} is longer than {MAX_NAME} characters")
        if name in seen:
            raise FallbackInvalid(f"fallback {name!r} is named twice")
        seen.add(name)
        if not (registry.has_tier(name) or registry.has_group(name) or name in endpoints):
            raise FallbackInvalid(
                f"fallback {name!r} is not a configured tier or endpoint "
                "(a provider model name is not accepted)"
            )
        if allowed is not True and name not in allowed:
            raise FallbackDenied(f"fallback {name!r} is not one this caller may name")
    return tuple(names)


def check_principal_names(policy, registry) -> None:
    """Refuse at startup a `principals.<name>.fallbacks` list naming no tier or endpoint.

    Raises
    ------
    PolicyError
        Naming the principal and the unknown name.
    """
    endpoints = set(registry.names())
    for who, spec in policy.principals.items():
        if not isinstance(spec.fallbacks, list):
            continue
        for name in spec.fallbacks:
            if not (registry.has_tier(name) or registry.has_group(name) or name in endpoints):
                raise PolicyError(
                    f"policy {policy.source}: principals.{who}.fallbacks: {name!r} is not "
                    "a configured tier, endpoint or group"
                )


def check_policy(host, names: Sequence[str], reqs) -> None:
    """Refuse the request when its class or routing policy may not use a fallback.

    Called once the effective class is on `reqs` and before routing, so
    a refusal makes no call at all. A tier must be an entry tier of the
    class and one the routing policy allows. An endpoint is held to
    `Controller._policy_reason` (class reach and jurisdiction, the
    routing policy's tags, the egress gates); a group passes when any
    member does, as a routed group does.

    Raises
    ------
    FallbackDenied
        Naming the fallback and why.
    """
    route_policy = getattr(reqs, "route_policy", None)
    for name in names:
        if host.endpoints.has_tier(name):
            if host.policy is not None:
                try:
                    check_entry_tier(host.policy, name, getattr(reqs, "data_class", None))
                except PolicyDenied as exc:
                    raise FallbackDenied(f"fallback {name!r} refused: {exc}") from None
            router = host.policy_routing
            if router is not None and route_policy is not None:
                tiers = router.policies[route_policy].tiers
                if name not in tiers:
                    raise FallbackDenied(
                        f"fallback {name!r} refused: routing policy {route_policy!r} "
                        f"does not allow it (allowed: {', '.join(tiers)})"
                    )
            continue
        reasons = [host._policy_reason(m, reqs) for m in host.endpoints.expand(name)]
        if None not in reasons:
            raise FallbackDenied(f"fallback {name!r} refused: {reasons[0]}")


def _unfit(name: str, reason: str) -> dict[str, Any]:
    return {"endpoint": name, "request_fallback": name, "outcome": "unfit", "reason": reason}


async def segment(host, name: str, prompt: str, reqs, router, threshold, denied: list[str]):
    """Build the stretch of the walk one request fallback adds.

    A tier is walked as a routed tier is (its routers run here, on the
    original prompt), then given its pool members and sibling. A group
    is ordered as a routed group is. A fallback that cannot serve this
    request (no side or member fits it) adds no candidate and returns a
    segment whose `skipped` records why.
    """
    registry = host.endpoints
    if registry.has_tier(name):
        try:
            picked, path = await run_async(
                host._fallback_steps(name, prompt, reqs, router, threshold, route_error(_Unfit)),
                host._scorer,
            )
        except (_Unfit, PolicyDenied) as exc:
            reason = str(exc)
            if isinstance(exc, PolicyDenied):
                denied.append(reason)
            return Segment([], [], fallback=name, skipped=[_unfit(name, reason[:200])])
        path[0]["request_fallback"] = name
        via: dict[str, tuple[str, ...]] = {}
        _, names, sibling, reference = host._models_to_try(
            picked, path, None, reqs, denied, canary=False, via=via
        )
        return Segment(names, path, sibling, reference, fallback=name, via=via)

    entry: dict[str, Any] = {"tier": None, "request_fallback": name}
    if registry.has_group(name):
        names = group_order(host, name, reqs, denied)
        entry["group"] = name
    else:
        names = [name] if host._walkable(name, reqs, denied) else []
    if not names:
        reason = host._can_serve(name, reqs) or "unfit"
        return Segment([], [], fallback=name, skipped=[_unfit(name, reason[:200])])
    entry["picked"] = names[0]
    return Segment(names, [entry], fallback=name)
