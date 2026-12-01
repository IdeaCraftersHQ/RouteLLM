"""The provider SDK never retries a comparison call in place.

A comparison call is made once: a shadow or a `/v1/compare` candidate
whose upstream answers 429 (with a `Retry-After`) or 500 reaches that
upstream exactly once and gives its concurrency slot back at once,
whatever the endpoint's `extra` says about retries. Without that the
SDK under litellm would call it again in place, sleeping for the wait
while it holds one of the endpoint's slots. Every upstream is a
`FakeUpstream` on 127.0.0.1 (see `test_comparison`).
"""

import asyncio
import time

import pytest

from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.test_comparison import (  # noqa: F401  (fixtures: env key, fakes)
    MESSAGES,
    _key,
    build,
    shadows,
    ups,
)

#: What an SDK retry would sleep before calling again, in seconds.
RETRY_AFTER = 2

#: An endpoint's own retry settings, none of which may reach the SDK.
EXTRAS = {
    "unset": {},
    "max_retries_2": {"max_retries": 2},
    "num_retries_2": {"num_retries": 2},
}


@pytest.fixture(scope="module", autouse=True)
def _warm():
    """One call first: litellm's first call in a process pays its imports, not a retry."""
    import litellm

    fake = FakeUpstream("warm")
    try:
        asyncio.run(
            litellm.acompletion(
                model="openai/warm", messages=MESSAGES, api_base=fake.base, api_key="k"
            )
        )
    finally:
        fake.server.shutdown()
        fake.server.server_close()


def _calls(fake):
    return len([p for p, _, _ in fake.hits if p.endswith("/chat/completions")])


def _failing(ups, tmp_path, mode, extra, measure_ttft, **comparison):
    spec = {"max_concurrency": 1, "concurrency_wait_ms": 0}
    if extra:
        spec["extra"] = dict(extra)
    controller = build(
        ups,
        {"enabled": True, "measure_ttft": measure_ttft, **comparison},
        tmp_path,
        extra={"c": spec},
    )
    ups["c"].mode = mode
    ups["c"].retry_after = str(RETRY_AFTER)
    return controller


MODES = pytest.mark.parametrize("mode", ["429", "500"])
TTFT = pytest.mark.parametrize("measure_ttft", [False, True], ids=["whole", "ttft"])
EXTRA = pytest.mark.parametrize("extra", list(EXTRAS.values()), ids=list(EXTRAS))


@EXTRA
@TTFT
@MODES
def test_a_failing_shadow_reaches_its_upstream_once(ups, tmp_path, mode, measure_ttft, extra):
    controller = _failing(ups, tmp_path, mode, extra, measure_ttft)

    async def go():
        res = await controller.acompletion(model="default", messages=MESSAGES, compare="c")
        await controller.comparison.drain()
        return res

    res = asyncio.run(go())
    assert res.choices[0].message.content == "hello from a"
    assert _calls(ups["c"]) == 1
    (row,) = shadows(tmp_path)
    comparison = row["routellm"]["comparison"]
    assert comparison["error"] == "upstream_error"
    # Failed at the first answer, not after an in-SDK wait.
    assert comparison["metrics"]["latency_ms"] < RETRY_AFTER * 1000
    assert controller.concurrency.in_use("c") == 0


@EXTRA
@TTFT
@MODES
def test_a_failing_compare_candidate_reaches_its_upstream_once(
    ups, tmp_path, mode, measure_ttft, extra
):
    controller = _failing(ups, tmp_path, mode, extra, measure_ttft, allow_untiered_compare=True)

    async def go():
        started = time.monotonic()
        out = await controller.comparison.compare(["b", "c"], {"messages": MESSAGES})
        return out, time.monotonic() - started

    out, took = asyncio.run(go())
    results = {r["endpoint"]: r for r in out["results"]}
    assert results["b"]["error"] is None
    assert results["c"]["error"] == "upstream_error"
    assert _calls(ups["c"]) == 1
    assert took < RETRY_AFTER
    assert controller.concurrency.in_use("c") == 0
