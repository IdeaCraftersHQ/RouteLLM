"""Closed-loop async load: each of `concurrency` workers sends its next request when one ends."""

import asyncio
import json
import time
from dataclasses import dataclass, field

import httpx
import numpy as np

PROMPT = (
    "Summarise the trade-offs between a write-ahead log and a log-structured "
    "merge tree for a small embedded key-value store, in three short paragraphs."
)


@dataclass
class Samples:
    """What one batch measured. Times are seconds."""

    latency: list[float] = field(default_factory=list)
    first_chunk: list[float] = field(default_factory=list)
    wall: float = 0.0
    errors: int = 0
    first_error: str | None = None

    def extend(self, other: "Samples") -> None:
        self.latency += other.latency
        self.first_chunk += other.first_chunk
        self.wall += other.wall
        self.errors += other.errors
        self.first_error = self.first_error or other.first_error


def request_body(model: str, stream: bool) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": stream,
    }


def _has_content(line: str) -> bool:
    if not line.startswith("data:") or line.endswith("[DONE]"):
        return False
    try:
        event = json.loads(line[5:])
    except ValueError:
        return False
    return any((c.get("delta") or {}).get("content") for c in event.get("choices") or [])


async def _one(client, url, body, headers, stream) -> tuple[float, float | None]:
    start = time.perf_counter()
    if not stream:
        response = await client.post(url, json=body, headers=headers)
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
        if not response.json()["choices"][0]["message"]["content"]:
            raise RuntimeError("answer has no content")
        return time.perf_counter() - start, None
    first = None
    async with client.stream("POST", url, json=body, headers=headers) as response:
        if response.status_code != 200:
            text = (await response.aread()).decode(errors="replace")
            raise RuntimeError(f"HTTP {response.status_code}: {text[:200]}")
        async for line in response.aiter_lines():
            if first is None and _has_content(line):
                first = time.perf_counter() - start
    if first is None:
        raise RuntimeError("stream ended without a content chunk")
    return time.perf_counter() - start, first


async def _batch(url, body, headers, concurrency, count, stream, session_per_worker) -> Samples:
    samples = Samples()
    remaining = count
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)

    async def worker(index: int, client: httpx.AsyncClient) -> None:
        nonlocal remaining
        own = dict(headers)
        if session_per_worker:
            own["X-RouteLLM-Session"] = f"bench-session-{index}"
        while remaining > 0:
            remaining -= 1
            try:
                latency, first = await _one(client, url, body, own, stream)
            except Exception as exc:  # recorded, never fatal: the count is the result
                samples.errors += 1
                samples.first_error = samples.first_error or f"{type(exc).__name__}: {exc}"
                continue
            samples.latency.append(latency)
            if first is not None:
                samples.first_chunk.append(first)

    async with httpx.AsyncClient(limits=limits, timeout=120.0) as client:
        start = time.perf_counter()
        await asyncio.gather(*(worker(i, client) for i in range(concurrency)))
        samples.wall = time.perf_counter() - start
    return samples


def run_batch(
    url, body, headers, *, concurrency, count, stream, session_per_worker=False
) -> Samples:
    """Send `count` requests over `concurrency` connections and time each one."""
    return asyncio.run(_batch(url, body, headers, concurrency, count, stream, session_per_worker))


def summary(values: list[float]) -> dict | None:
    """p50/p95/p99/mean in milliseconds, or None with no samples."""
    if not values:
        return None
    ms = np.asarray(values) * 1000
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    return {
        "p50": round(float(p50), 3),
        "p95": round(float(p95), 3),
        "p99": round(float(p99), 3),
        "mean": round(float(ms.mean()), 3),
    }


def added(gateway: dict | None, direct: dict | None) -> dict | None:
    """Gateway minus direct, statistic by statistic (a difference of quantiles)."""
    if gateway is None or direct is None:
        return None
    return {k: round(gateway[k] - direct[k], 3) for k in gateway}
