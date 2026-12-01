"""Keep litellm's Ollama model lookup off the network.

On every Ollama call (`ollama/`, `ollama_chat/`) litellm asks for the
model's info, and its Ollama provider answers that by POSTing
`{"name": <model>}` to `/api/show` on its default base: the
`OLLAMA_API_BASE` environment variable, else `http://localhost:11434`.
Not on the endpoint's `api_base`, which the request-path callers do not
pass on: twice before the call, twice more after a non-streamed one (its
cost), plus once on the endpoint itself. So each request sent the model
name to a host the config never named, outside the egress gates and the
audit trail, from litellm's blocking client and its request timeout; a
failed lookup is not remembered. No per-call argument changes that.

litellm skips that lookup for a model its cost map already lists.
`contain` adds a row for each Ollama model that has none, with what
litellm itself falls back to when the lookup fails: chat mode, zero
cost, no limits. Nothing in routellm reads these rows (pricing is
`routellm.cost`); they exist so the lookup never happens. A model the
map already lists is left as it is.

`EndpointRegistry` calls it for every configured endpoint when it is
built (startup, each worker, each reload) and for a raw model name when
it resolves one, so library and server calls are covered alike. Rows
are written into `litellm.model_cost` directly: `litellm.register_model`
itself looks the model up once before it writes.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable

__all__ = ["PREFIXES", "contain"]

#: litellm model prefixes routed to its Ollama provider.
PREFIXES = ("ollama/", "ollama_chat/")

_lock = threading.Lock()

#: Models already handled in this process, for the cost map in `_map`.
_done: set[str] = set()
_map: list[object] = [None]


def _row(provider: str) -> dict:
    return {
        "litellm_provider": provider,
        "mode": "chat",
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
    }


def contain(models: Iterable[str | None]) -> list[str]:
    """Give every Ollama model in `models` a litellm cost-map row; return the keys added.

    Cheap and idempotent: other models are ignored without importing
    litellm, and a model already listed (by any of the spellings
    litellm's Ollama lookup checks, case-insensitively) is skipped.
    """
    wanted = [m for m in models if isinstance(m, str) and m.startswith(PREFIXES)]
    if not wanted:
        return []
    import litellm

    added: list[str] = []
    with _lock:
        cost = litellm.model_cost
        if _map[0] is not cost:  # a replaced map starts over
            _map[0] = cost
            _done.clear()
        wanted = [m for m in wanted if m not in _done]
        if not wanted:
            return []
        _done.update(wanted)
        listed = {k.lower() for k in cost}
        for model in wanted:
            provider, name = model.split("/", 1)
            if not name:
                continue
            spellings = {model, name, f"ollama/{name}", f"ollama_chat/{name}"}
            if any(s.lower() in listed for s in spellings):
                continue
            cost[model] = _row(provider)
            listed.add(model.lower())
            added.append(model)
    return added
