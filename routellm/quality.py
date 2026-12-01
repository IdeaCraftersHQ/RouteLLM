"""Quality management for routed responses.

Provides canary testing and fine-tuning data collection utilities to monitor
and improve router performance.
"""

import hashlib
import json
import logging
import os
import random
import secrets
import time
import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from routellm.cost import cache_tokens

logger = logging.getLogger(__name__)

# How long a trace-directory listing is trusted before it is re-stat'd.
_LISTING_TTL_SECONDS = 60.0


class CanaryConfig(BaseModel):
    """Configuration for canary testing strategy.

    Each request is sent to the canary first with probability `weight`,
    drawn independently per request; see `QualityManager.should_canary`.
    The config file's `canary:` section builds one of these
    (`routellm.traffic_config`).

    Attributes
    ----------
    enabled : bool, optional
        Enable canary testing (default False).
    canary_model : str
        Endpoint (or, outside strict mode, model) the sample is sent to.
    weight : float, optional
        Fraction of traffic to send to canary, 0 to 1 (default 0.05).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    canary_model: str
    weight: float = Field(0.05, ge=0.0, le=1.0)  # 5% traffic


class FineTuneConfig(BaseModel):
    """Configuration for trace recording.

    Attributes
    ----------
    enabled : bool, optional
        Enable trace recording (default False).
    trace_dir : str, optional
        Directory to save traces (default ".routellm_traces").
    max_files : int, optional
        Keep at most this many trace files; 0 is unbounded
        (default 10000).
    max_bytes : int, optional
        Keep at most this many bytes of traces; 0 is unbounded
        (default 512 MiB).
    capture_content : bool, optional
        Store prompt and response text in each trace (default False).
        Off, a trace keeps ids, scores, token usage, a SHA-256 of the
        prompt and of the output and their lengths, and no text.
    """

    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    trace_dir: str = ".routellm_traces"
    max_files: int = 10000
    max_bytes: int = 512 * 1024 * 1024
    capture_content: bool = False

    @model_validator(mode="before")
    @classmethod
    def _drop_removed_fields(cls, data: Any) -> Any:
        """Pop fields this config no longer reads, warning once each."""
        if isinstance(data, dict) and "min_confidence" in data:
            data = dict(data)
            data.pop("min_confidence")
            logger.warning(
                "FineTuneConfig.min_confidence is removed and ignored; "
                "drop min_confidence from your config"
            )
        return data


def capture_verdict(
    capture_content: bool, policy: Any, request_ctx: Any = None
) -> tuple[bool, str | None]:
    """Return `(may capture, reason text is withheld)` for one request.

    The one rule for storing prompt and response text anywhere: traces
    here, span attributes in `routellm.telemetry`. Without
    `capture_content` the answer is `(False, None)`: digests are the
    default, nothing was withheld. With it and no policy loaded, text is
    kept. With a policy, text is kept only for a request whose effective
    class has treatment `raw`; a `redact`, `block` or `vault` class, and
    a class the policy does not know (or none at all), keep digests.

    Parameters
    ----------
    capture_content : bool
        The section's opt-in.
    policy : Policy or None
        The loaded class policy.
    request_ctx : str, Requirements or RequestClass, optional
        The effective class name, or an object whose `data_class`
        is it.
    """
    if not capture_content:
        return False, None
    if policy is None:
        return True, None
    name = request_ctx if isinstance(request_ctx, str) else getattr(request_ctx, "data_class", None)
    spec = policy.classes.get(name) if name else None
    if spec is None:
        return False, "class_unknown"
    if spec.treatment != "raw":
        return False, f"class_treatment:{spec.treatment}"
    return True, None


class QualityManager:
    """Handles canary testing and data collection for fine-tuning."""

    def __init__(
        self,
        canary_config: CanaryConfig | None = None,
        fine_tune_config: FineTuneConfig | None = None,
    ):
        self.canary_config = canary_config or CanaryConfig(canary_model="")
        self.fine_tune_config = fine_tune_config or FineTuneConfig()
        self._listing: list[tuple] | None = None
        self._listing_at: float = 0.0
        self._capped: set = set()
        #: The loaded class policy, set by the controller. With one,
        #: `_may_capture` holds text to classes whose treatment is `raw`.
        self.policy: Any = None

        if self.fine_tune_config.enabled:
            directory = self.fine_tune_config.trace_dir
            os.makedirs(directory, mode=0o700, exist_ok=True)
            try:
                os.chmod(directory, 0o700)
            except OSError as exc:
                logger.warning("could not restrict trace directory %s: %s", directory, exc)
            if self.fine_tune_config.capture_content:
                logger.warning(
                    "traces.capture_content is on: prompt and response text is written "
                    "to %s in plaintext; keep it private",
                    directory,
                )

    def _may_capture(self, request_ctx: Any = None) -> bool:
        """Return whether this request's prompt and response text may be stored.

        The single gate every trace write passes. See `_capture_verdict`.
        """
        return self._capture_verdict(request_ctx)[0]

    def _capture_verdict(self, request_ctx: Any = None) -> tuple[bool, str | None]:
        """Return `(may capture, reason text is withheld)`; see `capture_verdict`."""
        return capture_verdict(self.fine_tune_config.capture_content, self.policy, request_ctx)

    def should_canary(self) -> bool:
        """Determine if this request should be sent to canary model.

        Returns
        -------
        bool
            True if canary is enabled and random check passes.
        """
        if not self.canary_config.enabled or not self.canary_config.canary_model:
            return False
        return random.random() < self.canary_config.weight

    async def validate_canary(self, response_text: str, prompt: str) -> bool:
        """Accept or reject a canary's answer; this default accepts every one.

        An extension point for the Python API, with no config form:
        subclass `QualityManager` and override it to check the answer.
        Returning False counts the canary as failed for this request,
        so the walk moves on to the routed pick exactly as after an
        upstream error (the walk records the canary as `failed`). It
        runs for non-streamed answers on both entry points: awaited by
        `Controller.acompletion`, and run on an event loop of its own
        by the synchronous `Controller.completion`. A stream is handed
        to the caller before the answer is complete, so it is never
        checked.

        Parameters
        ----------
        response_text : str
            Response text from canary model.
        prompt : str
            Original user prompt.

        Returns
        -------
        bool
            True to serve the canary's answer.
        """
        return True

    def record_trace(
        self,
        prompt: str,
        routed_model: str,
        response: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        *,
        path: list[dict[str, Any]] | None = None,
        request_model: str | None = None,
        endpoint: str | None = None,
        session_id: str | None = None,
        latency_ms: int | None = None,
        provider: str | None = None,
        area: str | None = None,
        comparison: dict[str, Any] | None = None,
        score: float | None = None,
        request_ctx: Any = None,
        cost_usd: float | None = None,
    ) -> None:
        """Record one routed request as a fit-ingestible trace.

        The body is fit's `trace-format-v1` (`id`, `session_id`,
        `timestamp`, `input`, `advice`, `frontier`, `reward`,
        `metadata`) plus a `routellm` block naming the decision that
        produced it. `output` and `routed_model` stay at the top level
        verbatim: fit ignores keys it does not know, and callers that
        predate the block still read them.

        Every new argument is keyword-only and defaults to None, so the
        three-positional form keeps working.

        Recording is best effort. Any failure is logged at WARNING and
        swallowed: a trace must never fail the request it describes.

        Parameters
        ----------
        prompt : str
            User input prompt.
        routed_model : str
            Model or endpoint the prompt was routed to.
        response : dict
            The model response, as `model_dump()` gives it.
        metadata : dict, optional
            Caller-supplied metadata, carried through untouched.
        path : list[dict], optional
            The decision path `_route` produced.
        request_model : str, optional
            The model string the client asked for.
        endpoint : str, optional
            Name of the endpoint that answered; `routed_model` when
            unset.
        session_id : str, optional
            The request session; a fresh uuid4 when unset.
        latency_ms : int, optional
            Wall time of the provider call.
        provider : str, optional
            litellm provider name.
        area : str, optional
            The area the deepest tier belongs to.
        comparison : dict, optional
            Present when the request took part in a comparison: its
            `id`, `role` (primary, shadow or candidate), the per-model
            `metrics`, any `error` and the judge `score`. Stored under
            the `routellm` block.
        score : float, optional
            A judge's score, stored as `reward.score`.
        request_ctx : Any, optional
            The request's effective class (a name, or an object with
            `data_class`), handed to `_may_capture`.
        cost_usd : float, optional
            What the call cost, stored as `routellm.cost_usd`; None when
            the price or the usage is unknown. Beside it,
            `routellm.cache_read_tokens` / `cache_write_tokens` come from
            the response's usage, None when the provider reported none.

        Notes
        -----
        With `capture_content` on and a class policy loaded, text is
        stored only when `request_ctx` names a `raw` class; otherwise the
        trace holds digests and `metadata.content_withheld_reason`.

        Without capture (the default) the trace holds a SHA-256 and the
        length of the prompt and of the output, and neither text.
        """
        if not self.fine_tune_config.enabled:
            return

        try:
            self._enforce_cap()

            deepest = path[-1] if path else {}
            capture = self._may_capture(request_ctx)
            withheld = None
            if not capture and self.fine_tune_config.capture_content:
                withheld = self._capture_verdict(request_ctx)[1] or "capture_denied"
            output_text = _extract_output(response)
            trace_id = f"trace-{int(time.time() * 1000)}-{secrets.token_hex(3)}"
            trace = {
                "id": trace_id,
                "session_id": session_id or str(uuid.uuid4()),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "input": {
                    **({"prompt": prompt} if capture else {}),
                    "context": {},
                    "prompt_sha256": _digest(prompt),
                    "prompt_len": len(prompt or ""),
                },
                "advice": {
                    "domain": "routellm",
                    "steering_text": "",
                    "confidence": 0.0,
                    "version": "1.0",
                    "constraints": [],
                    "metadata": {},
                },
                "frontier": {
                    "model": routed_model,
                    "provider": provider or "",
                    **({"output": output_text} if capture else {}),
                    "output_sha256": _digest(output_text),
                    "output_len": len(output_text),
                    "usage": _extract_usage(response),
                },
                "reward": {"score": score, "breakdown": {}},
                "routellm": {
                    "endpoint": endpoint or routed_model,
                    "request_model": request_model,
                    "tier": deepest.get("tier"),
                    "area": area,
                    "path": list(path or []),
                    "cached": bool((metadata or {}).get("cached", False)),
                    "is_canary": bool((metadata or {}).get("is_canary", False)),
                    "latency_ms": latency_ms,
                    "router": deepest.get("router"),
                    "win_rate": deepest.get("win_rate"),
                    "cost_usd": cost_usd,
                    **cache_tokens(response.get("usage") if isinstance(response, dict) else None),
                },
                "metadata": {
                    **(metadata or {}),
                    "trace_version": "1.0",
                    "routellm_trace_version": 2,
                    "content_captured": capture,
                    **({"content_withheld_reason": withheld} if withheld else {}),
                },
                "routed_model": routed_model,
            }
            if capture:
                trace["output"] = response

            if comparison is not None:
                trace["routellm"]["comparison"] = comparison

            final = os.path.join(self.fine_tune_config.trace_dir, f"{trace_id}.json")
            temporary = f"{final}.tmp"
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "w") as handle:
                json.dump(trace, handle)
            os.replace(temporary, final)
            if self._listing is not None:
                stat = os.stat(final)
                self._listing.append((trace_id, stat.st_size, stat.st_mtime_ns))
        except Exception as exc:
            logger.warning("failed to record trace: %s", exc)

    def _enforce_cap(self) -> None:
        """Delete oldest-first until both caps hold.

        Trace names carry their millisecond timestamp first, so the
        filename order is the chronological one and the oldest file is
        simply the first. The listing is cached for
        `_LISTING_TTL_SECONDS` and after every delete, so a busy server
        stats its trace directory once a minute rather than once a
        request.
        """
        config = self.fine_tune_config
        if not config.max_files and not config.max_bytes:
            return

        listing = self._directory_listing()
        # The caps describe the directory once the incoming trace has
        # landed, and this runs before the write, so the room for that
        # one file is subtracted here rather than left for the next
        # call to reclaim.
        for cap, name, over in (
            (
                config.max_files,
                "max_files",
                lambda: len(listing) >= config.max_files,
            ),
            (
                config.max_bytes,
                "max_bytes",
                lambda: sum(entry[1] for entry in listing) >= config.max_bytes,
            ),
        ):
            if not cap or not over():
                continue
            if name not in self._capped:
                self._capped.add(name)
                logger.warning(
                    "trace directory over %s (%s files, %s bytes); deleting oldest first",
                    name,
                    len(listing),
                    sum(entry[1] for entry in listing),
                )
            while listing and over():
                oldest = listing.pop(0)[0]
                try:
                    os.remove(os.path.join(config.trace_dir, f"{oldest}.json"))
                except OSError:
                    pass
            self._listing = listing
            self._listing_at = time.monotonic()

    def _directory_listing(self) -> list[tuple]:
        """Return `(stem, size, mtime_ns)` per trace, oldest first.

        Cached for `_LISTING_TTL_SECONDS` and refreshed after a delete.
        """
        now = time.monotonic()
        if self._listing is not None and now - self._listing_at < _LISTING_TTL_SECONDS:
            self._listing.sort(key=_age_key)
            return self._listing

        entries = []
        try:
            for name in os.listdir(self.fine_tune_config.trace_dir):
                if not name.endswith(".json"):
                    continue
                full = os.path.join(self.fine_tune_config.trace_dir, name)
                try:
                    stat = os.stat(full)
                except OSError:
                    continue
                entries.append((name[: -len(".json")], stat.st_size, stat.st_mtime_ns))
        except OSError:
            entries = []

        entries.sort(key=_age_key)
        self._listing = entries
        self._listing_at = now
        return entries


def _age_key(entry: tuple) -> tuple:
    """Return the oldest-first sort key of a `(stem, size, mtime)` entry.

    A trace stem is `trace-<epoch_ms>-<hex>`, so the millisecond orders
    it. The hex suffix is random and exists only to keep two traces
    from the same millisecond apart, which makes it useless as a
    tiebreak: a busy server writes several per millisecond and sorting
    on the whole name would order them at random. The write time breaks
    the tie instead, and the name only settles the rest.
    """
    parts = entry[0].split("-")
    try:
        stamp = int(parts[1])
    except (IndexError, ValueError):
        stamp = 0
    return (stamp, entry[2], entry[0])


def _digest(text: str | None) -> str:
    """Return the SHA-256 hex digest of `text`."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _extract_output(response: Any) -> str:
    """Return the assistant text of a response, "" when it has none.

    Tool calls, an empty `choices` list and a shape that is not a
    mapping at all all yield "" rather than raising: a trace of a
    strange response is better than no trace.
    """
    try:
        choices = response["choices"] if isinstance(response, dict) else response.choices
        content = choices[0]["message"]["content"]
    except (AttributeError, KeyError, IndexError, TypeError):
        return ""
    return content or ""


def _extract_usage(response: Any) -> dict[str, int]:
    """Return the three token counts, each defaulting to 0."""
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        usage = {}
    out = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key, 0)
        out[key] = value if isinstance(value, int) else 0
    return out
