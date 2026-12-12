"""Token usage the gateway counts itself when an upstream reports none.

A USD budget can only count what has a price and a token count. An
answer that carries no usage (a stream whose upstream ignores
`stream_options`, a server that omits the object) leaves the cost
unknown. `access.on_missing_usage` says what the gateway does then, for
a priced endpoint:

- `estimate` (default): count the tokens locally and charge the price
  times the estimate. The entry is flagged `estimated`, with the
  estimator's name.
- `block`: record the request as unpriced; a `usd`-only budget then
  refuses the caller's next request until the period ends.
- `allow`: count the request, charge nothing, mark nothing unpriced.

A `free: true` endpoint is always 0 and triggers nothing. An endpoint
with no price at all is none of this: under a `usd` budget it is refused
up front, and without one it is recorded unpriced as before.

The estimator is `access.usage_estimator`, with a per-endpoint
`usage_estimator:` override:

- `tiktoken` (default): OpenAI's BPE encodings, `o200k_base` unless the
  config names `cl100k_base`. The encoding files ship inside this
  package (`routellm/data/tiktoken`) and load with no network.
- `hf`: Hugging Face `tokenizers`, from a local `tokenizer.json`.
- `provider_api`: the provider's own token-counting call for the prompt,
  Anthropic only (`POST /v1/messages/count_tokens`, with the endpoint's
  own credential and `api_base`). The request is settled at once with
  the local count (the entry names `tiktoken`, or the configured
  `encoding`), so the call never holds a request or the event loop. A
  small background worker then asks the provider about the prompt, sent
  as the request's own shape (`system`, role-preserving `messages`,
  `tools`; media left out). When the exact count differs, a correction
  entry (token and cost delta, possibly negative, no extra request) is
  added to the same principal, endpoint, pools and period, and the
  entry's estimators list `provider_api`. On a failure or a call past
  `timeout_ms` (default 2000) there is no correction, logged once per
  endpoint. The worker's queue is bounded (`WORKER_QUEUE`); a count
  that finds it full is dropped and logged. The answer's tokens always
  come from the local `encoding` (default `o200k_base`). Media calls
  keep the local estimate. Any other provider stops startup.
- `chars`: `ceil(len(text) / 4)`. Also what a tokenizer that raises at
  runtime falls back to, logged once.

Input tokens come from the request's text parts (images and audio count
for nothing), output tokens from the answer's text, a stream's text
accumulated as it passes. These are estimates: they do not model a
provider's per-message framing or hidden prompt, so they run a little
under or over what the provider would have billed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import queue
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator

from routellm.config import ConfigError
from routellm.cost import CacheUsage, price_tokens, unit_price

logger = logging.getLogger(__name__)

__all__ = [
    "DATA_DIR",
    "DEFAULT_ENCODING",
    "VENDORED_ENCODINGS",
    "WORKER_QUEUE",
    "CharsEstimator",
    "Estimator",
    "Settled",
    "TiktokenEstimator",
    "UsageEstimation",
    "UsageEstimatorError",
    "UsageEstimatorSpec",
    "build_estimator",
    "build_usage_estimation",
    "chunk_text",
    "count_tokens_payload",
    "request_text",
    "response_text",
]

#: Where the encoding files ship; see `NOTICE` there for source and licence.
DATA_DIR = Path(__file__).resolve().parent / "data" / "tiktoken"
DEFAULT_ENCODING = "o200k_base"
#: sha256 of each vendored file; the same hashes tiktoken itself checks.
VENDORED_ENCODINGS = {
    "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    "cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
}


class UsageEstimatorError(ConfigError):
    """An estimator cannot be built; the message names what the config asked for."""


class UsageEstimatorSpec(BaseModel):
    """One `usage_estimator:` section: `type` plus the keys that type takes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["tiktoken", "hf", "provider_api", "chars"] = "tiktoken"
    encoding: StrictStr | None = None
    tokenizer: StrictStr | None = None
    timeout_ms: StrictInt | None = Field(default=None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _bare_type(cls, data: Any) -> Any:
        return {"type": data} if isinstance(data, str) else data

    @model_validator(mode="after")
    def _keys_fit_the_type(self) -> UsageEstimatorSpec:
        if self.encoding is not None and self.type not in ("tiktoken", "provider_api"):
            raise ValueError(
                f"usage_estimator: `encoding` only applies to type tiktoken or provider_api, "
                f"not {self.type}"
            )
        if self.timeout_ms is not None and self.type != "provider_api":
            raise ValueError(
                f"usage_estimator: `timeout_ms` only applies to type provider_api, not {self.type}"
            )
        if self.type == "hf" and not self.tokenizer:
            raise ValueError(
                "usage_estimator: type hf needs `tokenizer`, the path of a tokenizer.json"
            )
        if self.tokenizer is not None and self.type != "hf":
            raise ValueError(
                f"usage_estimator: `tokenizer` only applies to type hf, not {self.type}"
            )
        return self


class Estimator(Protocol):
    """Counts the tokens of a text. `name` is what the ledger records."""

    name: str

    def count(self, text: str) -> int: ...


class CharsEstimator:
    name = "chars"

    def count(self, text: str) -> int:
        return math.ceil(len(text) / 4)


_ENCODINGS: dict[str, Any] = {}
_ENCODINGS_LOCK = threading.Lock()


def _parse_bpe(data: bytes) -> dict[bytes, int]:
    ranks: dict[bytes, int] = {}
    for line in data.splitlines():
        if line:
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
    return ranks


def _load_encoding(name: str) -> Any:
    """Build the `tiktoken.Encoding` `name` from the vendored file, touching no network.

    tiktoken's own loader fetches and caches the rank file by URL. Here
    its constructor runs with that fetch swapped for a read of the
    vendored copy, so the pattern and special tokens still come from the
    installed tiktoken. The swap is scoped to the lock and undone after.
    """
    with _ENCODINGS_LOCK:
        if name in _ENCODINGS:
            return _ENCODINGS[name]
        import tiktoken
        import tiktoken_ext.openai_public as public

        digest = VENDORED_ENCODINGS[name]
        data = (DATA_DIR / f"{name}.tiktoken").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise UsageEstimatorError(f"vendored tiktoken encoding {name} does not match its hash")
        ranks = _parse_bpe(data)

        def vendored(_url: str, expected_hash: str | None = None) -> dict[bytes, int]:
            if expected_hash is not None and expected_hash != digest:
                raise UsageEstimatorError(
                    f"tiktoken {name} is a different file from the vendored one; "
                    "update routellm/data/tiktoken"
                )
            return ranks

        original = public.load_tiktoken_bpe
        public.load_tiktoken_bpe = vendored
        try:
            params = public.ENCODING_CONSTRUCTORS[name]()
        finally:
            public.load_tiktoken_bpe = original
        _ENCODINGS[name] = tiktoken.Encoding(**params)
        return _ENCODINGS[name]


class TiktokenEstimator:
    name = "tiktoken"

    def __init__(self, encoding: str | None = None):
        self.encoding = encoding or DEFAULT_ENCODING
        if self.encoding not in VENDORED_ENCODINGS:
            raise UsageEstimatorError(
                f"usage_estimator: tiktoken encoding {self.encoding!r} is not shipped with "
                f"routellm (available: {', '.join(sorted(VENDORED_ENCODINGS))})"
            )
        if not (DATA_DIR / f"{self.encoding}.tiktoken").is_file():
            raise UsageEstimatorError(
                f"usage_estimator: the {self.encoding} encoding file is missing from {DATA_DIR}"
            )

    def count(self, text: str) -> int:
        return len(_load_encoding(self.encoding).encode_ordinary(text))


class HFEstimator:
    name = "hf"

    def __init__(self, path: Path):
        if not path.is_file():
            raise UsageEstimatorError(f"usage_estimator: tokenizer file {path} does not exist")
        from tokenizers import Tokenizer

        try:
            self._tokenizer = Tokenizer.from_file(str(path))
        except Exception as exc:
            raise UsageEstimatorError(
                f"usage_estimator: cannot read tokenizer file {path}: {exc}"
            ) from None

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


DEFAULT_API_TIMEOUT_MS = 2000
ANTHROPIC_VERSION = "2023-06-01"


class AnthropicCountTokens:
    """`provider_api` for an Anthropic endpoint: the prompt counted by `count_tokens`.

    `count_input` asks the provider; `count` (the answer's text, which the
    call cannot count) is the local `fallback`.
    """

    name = "provider_api"

    def __init__(self, endpoint: Any, fallback: Estimator, timeout_ms: int | None = None):
        self.endpoint = endpoint
        self.fallback = fallback
        self.timeout = (timeout_ms or DEFAULT_API_TIMEOUT_MS) / 1000

    def count(self, text: str) -> int:
        return self.fallback.count(text)

    def count_input(self, text: str, body: Mapping[str, Any] | None = None) -> int:
        """Ask the provider for the prompt's tokens: `body` (chat messages and tools) or `text`."""
        import httpx

        base, key = self.endpoint.credentials("https://api.anthropic.com", None)
        base = (base or "").rstrip("/")
        base = base.removesuffix("/v1")
        model = self.endpoint.model.split("/", 1)[-1]
        payload = count_tokens_payload(model, body, text)
        # The endpoint's own extra headers go too (e.g. `anthropic-workspace-id`,
        # which a key not scoped to a workspace needs); they never replace the
        # credential or the protocol headers.
        configured = (self.endpoint.extra or {}).get("extra_headers") or {}
        headers = {str(k): str(v) for k, v in configured.items()}
        headers.update(
            {
                "x-api-key": key or "",
                "anthropic-version": ANTHROPIC_VERSION,
                "content-type": "application/json",
            }
        )
        response = httpx.post(
            f"{base}/v1/messages/count_tokens",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return int(response.json()["input_tokens"])


def _blocks(content: Any) -> list[dict[str, Any]]:
    return [{"type": "text", "text": t} for t in _parts_text(content) if t]


def _tool_use(call: Any, index: int) -> dict[str, Any]:
    function = _get(call, "function")
    arguments = _get(function, "arguments")
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) and arguments else {}
    except ValueError:
        parsed = {}
    return {
        "type": "tool_use",
        "id": _get(call, "id") or f"toolu_{index}",
        "name": _get(function, "name") or "tool",
        "input": parsed if isinstance(parsed, dict) else {},
    }


def _anthropic_tool(tool: Any) -> dict[str, Any] | None:
    function = _get(tool, "function")
    source = function if isinstance(function, Mapping) else tool
    name = _get(source, "name")
    if not isinstance(name, str):
        return None
    out: dict[str, Any] = {"name": name}
    if isinstance(_get(source, "description"), str):
        out["description"] = source["description"]
    schema = _get(source, "parameters") or _get(source, "input_schema")
    out["input_schema"] = schema if isinstance(schema, dict) else {"type": "object"}
    return out


def count_tokens_payload(model: str, body: Mapping[str, Any] | None, text: str) -> dict[str, Any]:
    """The `count_tokens` body for a chat request: its real structure, nothing else.

    `system` from the system and developer turns, `messages` with roles
    kept (text parts only, tool calls as `tool_use`, tool turns as
    `tool_result` in a user turn, same-role neighbours merged), `tools`
    when declared. Without `body` (or without a usable message) the
    prompt's `text` goes as one user message.
    """
    system: list[str] = []
    messages: list[dict[str, Any]] = []

    def add(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": list(blocks)})

    raw = (body or {}).get("messages")
    for message in raw if isinstance(raw, list) else ():
        role = _get(message, "role")
        content = _get(message, "content")
        if role in ("system", "developer"):
            system.extend(t for t in _parts_text(content) if t)
        elif role == "tool":
            result = "".join(_parts_text(content))
            add(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": _get(message, "tool_call_id") or "toolu_0",
                        "content": result or " ",
                    }
                ],
            )
        elif role == "assistant":
            calls = [_tool_use(c, i) for i, c in enumerate(_get(message, "tool_calls") or ())]
            add("assistant", [*_blocks(content), *calls])
        else:
            add("user", _blocks(content))
    if not messages:
        messages = [{"role": "user", "content": text or " "}]
    payload: dict[str, Any] = {"model": model, "messages": messages}
    if system:
        payload["system"] = "\n\n".join(system)
    tools = [t for t in map(_anthropic_tool, (body or {}).get("tools") or ()) if t]
    if tools:
        payload["tools"] = tools
    return payload


def _provider_of(endpoint: Any) -> str:
    return str(endpoint.model).split("/", 1)[0]


def build_estimator(
    spec: UsageEstimatorSpec,
    resolve: Callable[[str, str], Path] | None = None,
    endpoint: Any = None,
) -> Estimator:
    """Return the estimator `spec` names, or raise `UsageEstimatorError`.

    `resolve(key, value)` turns the `tokenizer` path into a `Path` against
    the config file that set it (`LoadedConfig.resolve_path`). `endpoint`
    is the endpoint a `provider_api` estimator counts for.
    """
    if spec.type == "chars":
        return CharsEstimator()
    if spec.type == "tiktoken":
        return TiktokenEstimator(spec.encoding)
    if spec.type == "hf":
        key = "usage_estimator.tokenizer"
        path = resolve(key, spec.tokenizer) if resolve is not None else Path(spec.tokenizer)
        return HFEstimator(Path(path).expanduser())
    if endpoint is None:
        raise UsageEstimatorError(
            "usage_estimator: provider_api counts for an endpoint; none given"
        )
    provider = _provider_of(endpoint)
    if provider != "anthropic":
        raise UsageEstimatorError(
            f"usage_estimator: provider_api supports only anthropic; endpoint "
            f"{endpoint.name!r} uses provider {provider!r}"
        )
    return AnthropicCountTokens(endpoint, TiktokenEstimator(spec.encoding), spec.timeout_ms)


class _Counter:
    """An estimator that falls back to a local count when it raises, logging that once.

    A `provider_api` estimator counts locally with its own fallback; its
    exact count comes later, from `count_exact`. Any other falls back to
    `chars`.
    """

    def __init__(self, estimator: Estimator, label: str = ""):
        self.estimator = estimator
        self.label = label
        self._warned = False

    def _warn(self, name: str, exc: Exception, fallback: str) -> None:
        if not self._warned:
            self._warned = True
            logger.warning(
                "usage estimator %s%s failed (%s: %s); keeping %s",
                name,
                f" for endpoint {self.label}" if self.label else "",
                type(exc).__name__,
                exc,
                fallback,
            )

    def count(self, text: str, *, prompt: bool = False) -> tuple[int, str]:
        """Count `text` locally; the provider's own count is `count_exact`, off this path."""
        local = getattr(self.estimator, "fallback", self.estimator)
        return self._local(local, text)

    @property
    def remote(self) -> bool:
        return getattr(self.estimator, "count_input", None) is not None

    def count_exact(self, text: str, body: Mapping[str, Any] | None) -> int | None:
        """The provider's count of the prompt, or None (logged once) when it cannot say."""
        try:
            return self.estimator.count_input(text, body)
        except Exception as exc:
            self._warn(self.estimator.name, exc, "the local count")
            return None

    def _local(self, estimator: Estimator, text: str) -> tuple[int, str]:
        try:
            return estimator.count(text), estimator.name
        except Exception as exc:
            self._warn(estimator.name, exc, "chars")
            return CharsEstimator().count(text), "chars"


@dataclass(frozen=True)
class PendingCount:
    """A prompt settled locally whose exact count is still to ask the provider."""

    counter: _Counter
    endpoint: str
    text: str
    body: Mapping[str, Any] | None
    tokens_in: int  # the local count already recorded
    tokens_out: int | None
    cost_usd: float  # what was recorded
    cache: CacheUsage | None


class Settled(NamedTuple):
    """What to record for a request whose upstream reported no (or partial) usage."""

    tokens_in: int | None
    tokens_out: int | None
    cost_usd: float
    estimator: str | None  # None: nothing was estimated
    pending: PendingCount | None = None  # set: `UsageEstimation.refine` may correct it


#: Prompts waiting for an exact count; one past this is dropped, logged.
WORKER_QUEUE = 256
WORKER_THREADS = 2


class _CountWorker:
    """A few daemon threads over one bounded queue, so no count blocks a request."""

    def __init__(self, size: int = WORKER_QUEUE, threads: int = WORKER_THREADS):
        self._queue: queue.Queue[Callable[[], None]] = queue.Queue(maxsize=size)
        self._threads = threads
        self._started = False
        self._lock = threading.Lock()
        self._idle = threading.Condition()
        self._open = 0  # queued or running
        self._dropped = False

    def submit(self, job: Callable[[], None], label: str) -> bool:
        with self._lock:
            if not self._started:
                self._started = True
                for i in range(self._threads):
                    threading.Thread(target=self._run, name=f"usage-count-{i}", daemon=True).start()
        with self._idle:
            self._open += 1
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            self._done()
            if not self._dropped:
                self._dropped = True
                logger.warning(
                    "usage count queue full; dropping the exact count for endpoint %s "
                    "(the local estimate stands); logged once",
                    label,
                )
            return False
        return True

    def _done(self) -> None:
        with self._idle:
            self._open -= 1
            if self._open <= 0:
                self._idle.notify_all()

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                job()
            except Exception:
                logger.exception("usage count job failed")
            finally:
                self._done()

    def drain(self, timeout: float | None = None) -> bool:
        """Wait until every submitted count has run; False when `timeout` passed first."""
        with self._idle:
            return self._idle.wait_for(lambda: self._open <= 0, timeout)


class UsageEstimation:
    """`access.on_missing_usage` plus the estimators it counts with."""

    def __init__(
        self,
        policy: str,
        default: _Counter,
        overrides: Mapping[str, _Counter],
    ):
        self.policy = policy
        self._default = default
        self._overrides = dict(overrides)
        self._worker = _CountWorker()

    def drain(self, timeout: float | None = None) -> bool:
        """Wait for the background exact counts; for tests and shutdown. False on timeout."""
        return self._worker.drain(timeout)

    def refine(
        self,
        settled: Settled | None,
        host: Any,
        apply: Callable[[int, float, str], None],
    ) -> bool:
        """Queue the provider's exact count for a prompt `settled` counted locally.

        When it differs, `apply(tokens_in_delta, cost_delta, "provider_api")`
        runs on the worker; the deltas may be negative. False when there
        is nothing pending or the queue was full.
        """
        pending = settled.pending if settled is not None else None
        if pending is None:
            return False

        def job() -> None:
            exact = pending.counter.count_exact(pending.text, pending.body)
            if exact is None or exact == pending.tokens_in:
                return
            endpoints = getattr(host, "endpoints", None)
            records = getattr(host, "_catalog_records", None)
            priced = price_tokens(
                pending.endpoint,
                exact,
                pending.tokens_out,
                endpoints,
                records,
                cache=pending.cache,
            )
            apply(exact - pending.tokens_in, (priced or 0.0) - pending.cost_usd, "provider_api")

        return self._worker.submit(job, pending.endpoint)

    @classmethod
    def build(
        cls,
        policy: str,
        default: UsageEstimatorSpec,
        endpoints: Any,
        *,
        resolve: Callable[[str, str], Path] | None = None,
    ) -> UsageEstimation:
        """Build every estimator now, so a bad one stops startup rather than a request."""
        built: dict[tuple[UsageEstimatorSpec, str], _Counter] = {}

        def counter(spec: UsageEstimatorSpec, name: str = "") -> _Counter:
            # A provider_api estimator is per endpoint; the others are shared.
            key = (spec, name if spec.type == "provider_api" else "")
            if key not in built:
                endpoint = endpoints.get(name) if name else None
                built[key] = _Counter(build_estimator(spec, resolve, endpoint), name)
            return built[key]

        names = list(endpoints.names()) if endpoints is not None else []
        overrides: dict[str, _Counter] = {}
        for name in names:
            spec = endpoints.get(name).usage_estimator
            if spec is not None:
                overrides[name] = counter(spec, name)
        if default.type == "provider_api":
            # Counts for each priced Anthropic endpoint; every other endpoint
            # (free, unpriced, another provider) counts locally.
            local = UsageEstimatorSpec(type="tiktoken", encoding=default.encoding)
            for name in names:
                endpoint = endpoints.get(name)
                if name in overrides or endpoint.price_override in (None, (0.0, 0.0)):
                    continue
                if _provider_of(endpoint) == "anthropic":
                    overrides[name] = counter(default, name)
            return cls(policy, counter(local), overrides)
        return cls(policy, counter(default), overrides)

    def settle(
        self,
        host: Any,
        endpoint: str | None,
        tokens_in: int | None,
        tokens_out: int | None,
        *,
        input_text: str | None,
        output_text: str | None,
        served: bool = True,
        cached: bool = False,
        cache: CacheUsage | None = None,
        input_body: Mapping[str, Any] | None = None,
    ) -> Settled | None:
        """Return what to record for missing usage, or None to record as reported.

        None when both counts were reported, the request was a cache hit,
        the endpoint has no price (it is unpriced, whatever the policy), or
        the policy is `block`. Always local: a `provider_api` prompt is
        settled with its local count and `Settled.pending`, for `refine`.
        `input_body` is the chat request (`messages`, `tools`) that count
        sends the provider.
        """
        if endpoint is None or cached or (tokens_in is not None and tokens_out is not None):
            return None
        endpoints = getattr(host, "endpoints", None)
        records = getattr(host, "_catalog_records", None)
        rates = unit_price(endpoint, endpoints, records)
        if rates is None:
            return None
        if rates.input == 0 and rates.output == 0:  # free: nothing to estimate, nothing owed
            return Settled(tokens_in, tokens_out, 0.0, None)
        if self.policy == "block":
            return None
        if self.policy == "allow":
            if tokens_in is None and tokens_out is None:
                return Settled(None, None, 0.0, None)
            return None
        if (tokens_in is None and input_text is None) or (not served and not output_text):
            return None
        counter = self._overrides.get(endpoint, self._default)
        used: set[str] = set()
        counted_in = tokens_in is None
        if counted_in:
            tokens_in, name = counter.count(input_text or "", prompt=True)
            used.add(name)
        if tokens_out is None:
            tokens_out, name = counter.count(output_text or "")
            used.add(name)
        priced = price_tokens(endpoint, tokens_in, tokens_out, endpoints, records, cache=cache)
        cost = priced or 0.0
        pending = None
        if counted_in and counter.remote:
            pending = PendingCount(
                counter, endpoint, input_text or "", input_body, tokens_in, tokens_out, cost, cache
            )
        return Settled(tokens_in, tokens_out, cost, ",".join(sorted(used)), pending)


def build_usage_estimation(
    access: Any,
    endpoints: Any,
    resolve: Callable[[str, str], Path] | None = None,
) -> UsageEstimation | None:
    """Return the `UsageEstimation` an `access:` section asks for; None without one."""
    if access is None:
        return None
    config = access.config
    return UsageEstimation.build(
        config.on_missing_usage, config.usage_estimator, endpoints, resolve=resolve
    )


# --- text -------------------------------------------------------------------------------------


def _get(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _parts_text(content: Any) -> Iterable[str]:
    if isinstance(content, str):
        yield content
    elif isinstance(content, (list, tuple)):
        for part in content:
            if isinstance(part, str):
                yield part
            elif _get(part, "type") in (None, "text", "input_text", "output_text"):
                text = _get(part, "text")
                if isinstance(text, str):
                    yield text


def _tool_call_text(calls: Any) -> Iterable[str]:
    for call in calls or ():
        function = _get(call, "function")
        for key in ("name", "arguments"):
            value = _get(function, key)
            if isinstance(value, str):
                yield value


def request_text(messages: Any) -> str:
    """The text of a request's messages (or prompt): text parts only, never media."""
    if messages is None:
        return ""
    if isinstance(messages, str):
        return messages
    pieces: list[str] = []
    for message in messages:
        if isinstance(message, str):
            pieces.append(message)
            continue
        pieces.extend(_parts_text(_get(message, "content")))
        pieces.extend(_tool_call_text(_get(message, "tool_calls")))
    return "\n".join(pieces)


def chunk_text(chunk: Any) -> str:
    """The text one stream chunk adds to the answer."""
    pieces: list[str] = []
    for choice in _get(chunk, "choices") or ():
        delta = _get(choice, "delta")
        pieces.extend(_parts_text(_get(delta, "content")))
        pieces.extend(_tool_call_text(_get(delta, "tool_calls")))
    return "".join(pieces)


def response_text(res: Any) -> str:
    """The text of a whole answer: its message content, tool calls, or a `text` field."""
    pieces: list[str] = []
    for choice in _get(res, "choices") or ():
        message = _get(choice, "message")
        pieces.extend(_parts_text(_get(message, "content")))
        pieces.extend(_tool_call_text(_get(message, "tool_calls")))
        text = _get(choice, "text")
        if isinstance(text, str):
            pieces.append(text)
    text = _get(res, "text")
    if not pieces and isinstance(text, str):
        pieces.append(text)
    return "".join(pieces)
