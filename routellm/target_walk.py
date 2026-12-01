"""Apply an endpoint's `keys:` and a tier side's `groups:` to one request.

The controller's fallback walk is a list of endpoint names. Here a group
on that list becomes its members (one drawn by weight, the rest in
declared order), and an endpoint with several keys becomes one call per
usable key, so a key that is rate limited or refused hands over to the
next key of the same endpoint before the walk leaves it.

Cooldown and the circuit breaker are kept per key under the name
`slot(endpoint, key)`; an endpoint counts as cooling only when every
one of its keys is. State is per process. See docs/keys-and-groups.md.
"""

import logging
from collections.abc import Callable, Iterator
from typing import Any

from routellm.failures import FailureClass
from routellm.session_affinity import blocked
from routellm.targets import EndpointKey, slot, weighted_order

logger = logging.getLogger(__name__)

#: Failures that belong to the key rather than the endpoint: the next key
#: of the same endpoint is tried. Any other failure leaves the endpoint.
KEY_SCOPED = frozenset(
    {
        FailureClass.RATE_LIMIT,
        FailureClass.CREDENTIAL,
        FailureClass.QUOTA,
        FailureClass.MODEL_ACCESS,
    }
)


def endpoint_cooling(resilience, registry, name: str) -> float | None:
    """When `name` is next usable, or None; with keys, the soonest key once all cool."""
    keys = registry.keys_for(name)
    if not keys:
        return resilience.cooling(name)
    until = [resilience.cooling(slot(name, k.name)) for k in keys]
    return None if None in until else min(until)


def endpoint_blocked(resilience, registry, name: str) -> str | None:
    """Why `name` would be skipped now (`cooling`, `breaker`); with keys, only when every key is."""
    keys = registry.keys_for(name)
    if not keys:
        return blocked(resilience, name)
    reasons = [blocked(resilience, slot(name, k.name)) for k in keys]
    return None if None in reasons else reasons[0]


def key_order(
    resilience,
    endpoint: str,
    keys: list[EndpointKey],
    rnd: Callable[[], float],
    prefer: str | None = None,
) -> list[EndpointKey]:
    """Order an endpoint's keys for one request.

    The keys usable now (not cooling, breaker not open) come first: the
    preferred one when it is among them, else one drawn by weight, then
    the others in declared order. Unusable keys follow in declared
    order, so the walk still records them.
    """
    usable = [k for k in keys if blocked(resilience, slot(endpoint, k.name)) is None]
    names = {k.name for k in usable}
    head = prefer if prefer in names else None
    order = weighted_order([(k.name, k.weight) for k in usable], rnd, head=head)
    by_name = {k.name: k for k in keys}
    return [by_name[n] for n in order] + [k for k in keys if k.name not in names]


def group_order(host, name: str, reqs, denied: list[str] | None = None, head=None) -> list[str]:
    """Order a group's members for one request.

    Only members that pass the controller's `_walkable` (class, gates,
    policy tags, capabilities) are listed. Among those not cooling, one
    is drawn by weight (or `head` is taken), then the rest in declared
    order; cooling members come last, so an all-cooling side still
    reports them.
    """
    members = host.endpoints.get_group(name).members
    servable = [(m, w) for m, w in members.items() if host._walkable(m, reqs, denied)]
    cooling = {
        m for m, _ in servable if endpoint_cooling(host.resilience, host.endpoints, m) is not None
    }
    ready = [(m, w) for m, w in servable if m not in cooling]
    if head is None and ready:
        head = weighted_order(ready, host.pick_random)[0]
    order = [m for m, _ in ready] + [m for m, _ in servable if m in cooling]
    if head is None:
        return order
    return [head, *(m for m in order if m != head)]


def attempt_labels(registry, path: list[dict[str, Any]]) -> Callable[[str, str | None], dict]:
    """Return `(endpoint, key) -> {"key": ..., "group": ...}` for walk entries."""
    last = path[-1] if path else {}
    groups: dict[str, str] = {}
    for field in ("group", "fallback_group"):
        group = last.get(field)
        for member in registry.group_members(group) if group else []:
            groups.setdefault(member, group)

    def labels(name: str, key: str | None) -> dict[str, str]:
        out = {"key": key} if key is not None else {}
        if name in groups:
            out["group"] = groups[name]
        return out

    return labels


def attempts(
    host,
    names: list[str],
    walk: list[dict[str, Any]],
    labels: Callable[[str, str | None], dict],
    prefer: Callable[[str], str | None] | None = None,
) -> Iterator[tuple[str, str | None]]:
    """Yield `(endpoint, key or None)` for each upstream call the walk may make.

    A cooling endpoint, or key, is noted in `walk` and skipped. After a
    key's call fails the walk entry the controller appended decides: a
    key-scoped failure (`KEY_SCOPED`) moves to the endpoint's next key,
    anything else leaves the endpoint.
    """
    for name in names:
        keys = host.endpoints.keys_for(name)
        if not keys:
            if host._cooling_skip(name, walk):
                walk[-1].update(labels(name, None))
                continue
            yield name, None
            continue
        wanted = prefer(name) if prefer is not None else None
        for key in key_order(host.resilience, name, keys, host.pick_random, wanted):
            until = host.resilience.cooling(slot(name, key.name))
            if until is not None:
                entry = {"endpoint": name, **labels(name, key.name)}
                walk.append({**entry, "outcome": "cooling", "until": until})
                logger.info("endpoint %s key %s is cooling; skipped without a call", name, key.name)
                continue
            yield name, key.name
            failed = walk[-1] if walk else {}
            if failed.get("failure_class") not in KEY_SCOPED:
                break
