"""One comparison call: the upstream request, its metrics, cost and judge.

Split from `routellm.comparison`: `CallMixin` holds the methods that
run and measure a single model call; `ComparisonManager` mixes it in.
"""

import asyncio
import logging
import time
from collections.abc import Mapping
from typing import Any

from litellm import acompletion

from routellm.concurrency import UNLIMITED
from routellm.cost import cache_usage, price_tokens
from routellm.leaf_params import drop_kwargs, log_dropped
from routellm.resilience import no_inner_retries
from routellm.streaming import assemble_stream
from routellm.transform import TransformError, forward_call

logger = logging.getLogger(__name__)

#: Roles a recorded trace can have in a comparison.
ROLE_PRIMARY = "primary"
ROLE_SHADOW = "shadow"
ROLE_CANDIDATE = "candidate"


class CallMixin:
    """Calls one endpoint and records the result. Needs `host`, `config`,
    `registry`, `over_budget`, `_charge`, `_scorer`, `_scorer_failed`.
    """

    def policy_reasons(self, models: list[str], reqs) -> dict[str, str]:
        """Return `{endpoint: policy reason}` for every model the request's class may not use.

        Empty without a loaded policy or a class on `reqs`. Asked of the
        host, so a comparison target is held to the one check every
        routed candidate passes.
        """
        reason_of = getattr(self.host, "_policy_reason", None)
        if reason_of is None:
            return {}
        out: dict[str, str] = {}
        for name in models:
            reason = reason_of(name, reqs)
            if reason is not None:
                out[name] = reason
        return out

    async def _one(
        self,
        name,
        kwargs,
        prompt,
        *,
        plan,
        role,
        request_model,
        path,
        session_id,
        reqs,
        measure_ttft,
    ) -> dict[str, Any]:
        """Call one endpoint, judge, record, and return its result."""
        result = await self._call(name, kwargs, reqs, measure_ttft, plan)
        self._charge(result["metrics"]["cost_usd"], plan.experiment)

        # What was sent is what is judged and recorded: the transformed
        # prompt and the reply as the upstream returned it.
        applied = result.pop("_applied", None)
        prompt = result.pop("_prompt", prompt)

        if result["error"] is None:
            result["score"] = await self._judge(prompt, result["output"], plan.local_only, reqs)

        comparison = {
            "id": plan.id,
            "role": role,
            "trigger": plan.trigger,
            "experiment": plan.experiment,
            "error": result["error"],
            "metrics": result["metrics"],
            "score": result["score"],
        }
        try:
            self.host.quality_manager.record_trace(
                prompt,
                name,
                result.pop("_response"),
                None,
                path=path,
                request_model=request_model,
                endpoint=name,
                session_id=session_id,
                latency_ms=result["metrics"]["latency_ms"],
                comparison=comparison,
                score=result["score"],
                request_ctx=reqs,
            )
        except Exception as exc:
            logger.warning("recording comparison trace failed: %s", exc)
        result.pop("_response", None)
        # Only a candidate's output reaches a client (`/v1/compare`); a
        # shadow's is read by nobody and stays as recorded.
        if applied is not None and role == ROLE_CANDIDATE and result["error"] is None:
            result["output"] = applied.restore_text(result["output"])
        return result

    async def _call(self, name, kwargs, reqs, measure_ttft, plan) -> dict[str, Any]:
        endpoint = self.registry.get(name)
        metrics: dict[str, Any] = {
            "ttft_ms": None,
            "latency_ms": None,
            "tokens_per_second": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "cost_usd": None,
        }
        result: dict[str, Any] = {
            "endpoint": name,
            "model": endpoint.model,
            "output": "",
            "finish_reason": None,
            "error": None,
            "score": None,
            "metrics": metrics,
            "_response": {},
        }

        can_serve = getattr(self.host, "_can_serve", None)
        if reqs is not None and can_serve is not None:
            try:
                reason = can_serve(name, reqs)
            except Exception:
                # A check that cannot answer serves nothing for a classed
                # request: the data class fails closed, a capability
                # guess stays open as it always was.
                reason = "policy" if getattr(reqs, "data_class", None) else None
            if reason:
                result["error"] = f"unsupported: {reason}"
                return result

        if self.over_budget():
            result["error"] = "budget_exhausted"
            return result

        # The same rewrite as the primary call; a transform that raises
        # means no call.
        try:
            call_kwargs, applied = forward_call(self.host, kwargs, name, reqs, shadow=True)
        except TransformError as exc:
            logger.warning("comparison call to %s refused: %s", name, exc)
            result["error"] = "transform_failed"
            return result
        if applied.active:
            from routellm import requirements as requirements_module

            result["_applied"] = applied
            result["_prompt"] = requirements_module._prompt_text(call_kwargs["messages"])

        # A comparison is optional work: it takes a free slot under the
        # endpoint's `max_concurrency` or is skipped, never waits.
        lease = self._take_slot(name, endpoint)
        if lease is None:
            logger.info("comparison call to %s skipped: endpoint at its concurrency limit", name)
            result["error"] = "saturated"
            return result
        started = time.monotonic()
        try:
            res, ttft = await asyncio.wait_for(
                self._request(name, endpoint, call_kwargs, measure_ttft, reqs=reqs),
                timeout=self.config.timeout_ms / 1000,
            )
        except TimeoutError:
            result["error"] = "timeout"
            metrics["latency_ms"] = int((time.monotonic() - started) * 1000)
            return result
        except Exception as exc:
            logger.warning("comparison call to %s failed: %s: %s", name, type(exc).__name__, exc)
            result["error"] = "upstream_error"
            metrics["latency_ms"] = int((time.monotonic() - started) * 1000)
            return result
        finally:
            # Ended, failed, timed out or cancelled: the slot goes back.
            lease.release()

        elapsed = time.monotonic() - started
        body = res.model_dump() if hasattr(res, "model_dump") else dict(res)
        usage = body.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}

        result["output"] = message.get("content") or ""
        result["finish_reason"] = choice.get("finish_reason")
        result["_response"] = body
        metrics.update(
            ttft_ms=None if ttft is None else int(ttft * 1000),
            latency_ms=int(elapsed * 1000),
            tokens_per_second=(
                round(completion_tokens / elapsed, 3) if completion_tokens and elapsed > 0 else None
            ),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=self._cost(name, usage),
        )
        return result

    def _take_slot(self, name, endpoint):
        """A slot on `name` without waiting; None when it is at its limit or has waiters.

        The host's limits are the ones routed calls take, so a comparison
        counts against the endpoint's `max_concurrency` like any call. A
        host without limits (the offline replay) leaves calls unbounded.
        """
        limits = getattr(self.host, "concurrency", None)
        if limits is None:
            return UNLIMITED
        return limits.try_acquire(name, endpoint)

    async def _request(self, name, endpoint, kwargs, measure_ttft, reqs=None):
        """One non-cached, non-retried upstream call; returns (response, ttft)."""
        host = self.host
        chosen_key: str | None = None
        if endpoint.keys and hasattr(host, "_key_allowed"):
            key_allowed = host._key_allowed(reqs)
            if key_allowed is not None:
                allowed = [k for k in endpoint.keys if key_allowed(name, k)]
                if allowed:
                    chosen_key = allowed[0].name
        api_base, api_key = endpoint.credentials(host.api_base, host.api_key, chosen_key)
        extra = {
            **endpoint.extra,
            **drop_kwargs(endpoint.model, api_base, endpoint.drop_params, endpoint.extra),
        }
        from routellm.controller import outbound_headers

        call = {**extra, **kwargs}
        if isinstance(extra.get("extra_body"), Mapping) and isinstance(
            kwargs.get("extra_body"), Mapping
        ):
            call["extra_body"] = {**extra["extra_body"], **kwargs["extra_body"]}
        call.pop("stream", None)
        call.pop("stream_options", None)
        call.pop("extra_headers", None)
        call["model"] = endpoint.model
        no_inner_retries(call)
        log_dropped(name, endpoint.model, api_base, call)
        headers = outbound_headers(extra.get("extra_headers"), kwargs.get("extra_headers"))

        if not measure_ttft:
            res = await acompletion(
                api_base=api_base, api_key=api_key, extra_headers=headers, **call
            )
            return res, None

        started = time.monotonic()
        stream = await acompletion(
            api_base=api_base,
            api_key=api_key,
            extra_headers=headers,
            stream=True,
            stream_options={"include_usage": True},
            **call,
        )
        chunks = []
        ttft = None
        async for chunk in stream:
            if ttft is None and _has_content(chunk):
                ttft = time.monotonic() - started
            chunks.append(chunk)
        res = assemble_stream(chunks, kwargs.get("messages"))
        if res is None:
            raise RuntimeError("empty stream")
        return res, ttft

    def _cost(self, name: str, usage: Mapping[str, Any]) -> float | None:
        return price_tokens(
            name,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            getattr(self.host, "endpoints", None),
            getattr(self.host, "_catalog_records", None),
            cache=cache_usage(usage),
        )

    # ------------------------------------------------------------- judge

    def _judge_denial(self, spec: str, reqs) -> str | None:
        """Return why the request's class may not be judged by `spec`, or None.

        Only `judge:<model>` calls a model; it is held to the same check
        as any call carrying request content. A judge that names no
        registry endpoint carries no tags, so a request with a class is
        refused it.
        """
        data_class = getattr(reqs, "data_class", None)
        kind, _, model = spec.partition(":")
        denial = getattr(self.host, "_aux_denial", None)
        if kind != "judge" or denial is None or data_class is None:
            return None
        names = self.registry.names()
        match = (
            model
            if model in names
            else next((n for n in names if self.registry.get(n).model == model), None)
        )
        if match is None:
            return None if getattr(self.host, "policy", None) is None else "unregistered"
        return denial(match, data_class, getattr(reqs, "route_policy", None))

    async def _judge(self, prompt: str, output: str, local_only: bool, reqs=None) -> float | None:
        judge = self.config.judge
        if judge is None or self._scorer_failed:
            return None
        if local_only and not self._judge_local:
            logger.warning("not judging local-only data: the judge is not local")
            return None
        refused = self._judge_denial(judge.scorer, reqs)
        if refused is not None:
            logger.info("comparison judge skipped: %s", refused)
            return None

        loop = asyncio.get_running_loop()
        try:
            if self._scorer is None:
                from routellm.quality_scores import build_scorer

                self._scorer = await loop.run_in_executor(
                    None, lambda: build_scorer(judge.scorer, allow_llm=True)
                )
            reward = await loop.run_in_executor(
                None, lambda: self._scorer.score(output, {"prompt": prompt})
            )
            return None if reward.score is None else float(reward.score)
        except Exception as exc:
            if self._scorer is None:
                self._scorer_failed = True
            logger.warning("comparison judge failed: %s", exc)
            return None


def _has_content(chunk) -> bool:
    try:
        return bool(chunk.choices[0].delta.content)
    except (AttributeError, IndexError, TypeError):
        return False
