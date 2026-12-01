"""Keep litellm's Ollama model lookup off the network.

On every Ollama call litellm asks for the model's info, and its Ollama
provider answers that by POSTing `{"name": <model>}` to `/api/show` on
its default base: the `OLLAMA_API_BASE` environment variable, else
`http://localhost:11434`. Not on the endpoint's `api_base`, which the
request-path callers do not pass on: twice before the call, twice more
after a non-streamed one (its cost), plus once on the endpoint itself.
So each request sent the model name to a host the config never named,
outside the egress gates and the audit trail, from litellm's blocking
client and its request timeout; a failed lookup is not remembered. No
per-call argument changes that.

litellm skips that lookup for a model its cost map already lists.
`contain` adds a row for each Ollama model that has none, with what
litellm itself falls back to when the lookup fails: chat mode, zero
cost, no limits. Nothing in routellm reads these rows (pricing is
`routellm.cost`); they exist so the lookup never happens. A model the
map already lists is left as it is.

A model is an Ollama model when litellm routes it to its `ollama` or
`ollama_chat` provider: by its prefix (`ollama/`, `ollama_chat/`) or by
a `custom_llm_provider` passed with it (an endpoint's `extra`). The row
is keyed `<provider>/<name>`, both from `litellm.get_llm_provider`
given the model and that provider, as litellm itself routes the call. An `api_base` never routes a
model to Ollama, so it plays no part.

Where it runs: `EndpointRegistry` for every configured endpoint when it
is built (startup, each worker, each reload) and for a raw model name
it resolves; `contain_call` on every chat, decision and embedding call
the controller makes (a set lookup once the model is contained), which
also covers a load balancer's raw target model; and the callers that
hand litellm a model of their own (the intent middleware, the router
embedding call, a `judge:` scorer).

litellm can replace its whole map after the registry was built: it
adopts a fetched map from a background retry when its fetch at import
failed and `LITELLM_LOCAL_MODEL_COST_MAP` was not true (routellm sets
it true unless the environment already sets it, but a process that
imported litellm before routellm keeps litellm's default), and a caller
may assign one. `contain` notices the new map by identity and starts
over, so the next call through `contain_call` writes its model's row
again before litellm sees the call.

Rows are written into `litellm.model_cost` directly:
`litellm.register_model` itself looks the model up once before it
writes.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["FAMILIES", "PREFIXES", "contain", "contain_call", "embedding_refusal", "family"]

#: litellm providers that look a model up on the default Ollama host.
FAMILIES = ("ollama", "ollama_chat")

#: litellm model prefixes routed to its Ollama provider.
PREFIXES = ("ollama/", "ollama_chat/")

#: A model with the provider it is sent with, as `contain` takes them.
Model = str | tuple[str | None, str | None] | None

_lock = threading.Lock()

#: `(model, provider)` pairs handled for the map in `_map`.
_done: set[tuple[str, str | None]] = set()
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


def _pair(item: Model) -> tuple[str, str | None] | None:
    """`(model, provider)` when litellm may route it to Ollama, else None; no import."""
    model, provider = item if isinstance(item, tuple) else (item, None)
    if not isinstance(model, str) or not model:
        return None
    if not isinstance(provider, str):
        provider = None
    if provider in FAMILIES or (provider is None and model.startswith(PREFIXES)):
        return model, provider
    return None


def _key(model: str, provider: str | None) -> tuple[str, str] | None:
    """The `(cost-map key, provider)` that stops litellm's lookup; None if not Ollama.

    litellm's Ollama provider skips the lookup when its map lists the
    model's name, bare or under either Ollama prefix (case-insensitive),
    whatever spelling the call used; `<provider>/<name>` is one of them.
    """
    import litellm

    try:
        name, family = litellm.get_llm_provider(model=model, custom_llm_provider=provider)[:2]
    except Exception:
        return None
    for prefix in PREFIXES:
        name = name.removeprefix(prefix)
    if family not in FAMILIES or not name:
        return None
    return f"{family}/{name}", family


def _listed(key: str, listed: set[str]) -> bool:
    """Whether the map lists the model by any spelling litellm's Ollama lookup checks."""
    name = key.split("/", 1)[1]
    spellings = {key, name, f"ollama/{name}", f"ollama_chat/{name}"}
    return any(s.lower() in listed for s in spellings)


def contain(models: Iterable[Model]) -> list[str]:
    """Give every Ollama model in `models` a litellm cost-map row; return the keys added.

    An item is a model name, or a `(model, custom_llm_provider)` pair.
    Cheap and idempotent: other models are ignored without importing
    litellm, and a model already listed (by any of the spellings
    litellm's Ollama lookup checks, case-insensitively) is skipped.
    """
    wanted = [p for p in map(_pair, models) if p is not None]
    if not wanted:
        return []
    import litellm

    added: list[str] = []
    with _lock:
        cost = litellm.model_cost
        if _map[0] is not cost:  # a replaced map starts over
            _map[0] = cost
            _done.clear()
        wanted = [p for p in dict.fromkeys(wanted) if p not in _done]
        if not wanted:
            return []
        _done.update(wanted)
        listed = {k.lower() for k in cost}
        for pair in wanted:
            found = _key(*pair)
            if found is None:
                continue
            key, provider = found
            if _listed(key, listed):
                continue
            cost[key] = _row(provider)
            listed.add(key.lower())
            added.append(key)
    return added


def contain_call(call: Mapping[str, Any]) -> None:
    """Contain the model of one litellm call's kwargs (`model`, `custom_llm_provider`).

    For the request path: once a model is contained, a set lookup and
    an identity check; nothing is written unless the model is new or
    litellm's map was replaced.
    """
    pair = _pair((call.get("model"), call.get("custom_llm_provider")))
    if pair is None:
        return
    if pair in _done:
        import litellm

        if _map[0] is litellm.model_cost:
            return
    contain([pair])


def family(model: str | None, provider: str | None = None) -> str | None:
    """The Ollama provider litellm sends `model` to (`ollama`, `ollama_chat`), or None.

    A `custom_llm_provider` given with the model wins over its prefix,
    as in `litellm.get_llm_provider`; no import.
    """
    if isinstance(provider, str) and provider:
        return provider if provider in FAMILIES else None
    if isinstance(model, str):
        for name in FAMILIES:
            if model.startswith(f"{name}/"):
                return name
    return None


def embedding_refusal(endpoint: str, model: str | None, provider: str | None = None) -> str | None:
    """Why `endpoint` cannot embed on litellm's `ollama_chat` provider, or None if it is not on it.

    litellm has no embeddings on `ollama_chat` (it raises
    `LiteLLMUnknownProvider`); its `ollama` provider calls the same
    server's `/api/embed`.
    """
    if family(model, provider) != "ollama_chat":
        return None
    if isinstance(provider, str) and provider:
        fix = "set `custom_llm_provider: ollama` in its `extra`"
    else:
        fix = f"use the `ollama/` prefix (`ollama/{str(model).removeprefix('ollama_chat/')}`)"
    return (
        f"endpoint {endpoint!r} (model {model!r}) is used for embeddings on litellm's "
        "`ollama_chat` provider, which has no embeddings: every embedding call to it "
        f"would fail. For an Ollama embedding endpoint {fix}; it reaches the same "
        "server's /api/embed."
    )
