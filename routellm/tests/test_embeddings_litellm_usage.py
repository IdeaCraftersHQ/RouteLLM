"""litellm's embedding usage: which counts are the upstream's and which are its own.

`routellm.embedding_native.upstream_usage` drops a usage litellm made up
from the input, so cost, quota and audit never record it as reported.
These cases call litellm directly against a `FakeUpstream` on 127.0.0.1
that reports 7777 input tokens (or nothing) in the provider's own shape:

- `gemini/`: litellm ignores `usageMetadata` and counts the input
  itself. When the reported 7777 comes through, litellm has been fixed
  and `gemini` can leave `upstream_usage`;
- `cohere/`: litellm reads `meta.billed_units.input_tokens` and then
  sets `prompt_tokens_details`; with no billed units it counts the input
  and leaves the details unset. `upstream_usage` tells the two apart by
  that, so a change there must fail here.
"""

import asyncio

import litellm

from routellm.embedding_native import upstream_usage
from routellm.tests.fake_upstream import FakeUpstream

TEN = "one two three four five six seven eight nine ten"


def _embed(model: str, native: dict):
    fake = FakeUpstream("U")
    fake.native = native

    async def call():
        return await litellm.aembedding(
            model=model, input=[TEN], api_base=fake.base, api_key="sk-fake"
        )

    return asyncio.run(call())


def _gemini(usage: dict | None):
    body = {"embeddings": [{"values": [0.5, 0.25]}]}
    if usage is not None:
        body["usageMetadata"] = usage
    return _embed("gemini/gemini-embedding-001", body)


def _cohere(meta: dict | None):
    body = {
        "id": "c-1",
        "texts": [TEN],
        "response_type": "embeddings_by_type",
        "embeddings": {"float": [[0.5, 0.25]]},
    }
    if meta is not None:
        body["meta"] = meta
    return _embed("cohere/embed-v4.0", body)


def test_litellm_still_ignores_the_gemini_usage_metadata():
    res = _gemini({"promptTokenCount": 7777, "totalTokenCount": 7777})
    assert res.usage.prompt_tokens != 7777, (
        "litellm now reports the Gemini upstream's usageMetadata: drop `gemini` "
        "from upstream_usage in routellm/embedding_native.py, and this test"
    )
    assert upstream_usage(res, "gemini/gemini-embedding-001") is None


def test_a_gemini_answer_without_usage_is_not_reported_either():
    res = _gemini(None)
    assert upstream_usage(res, "gemini/gemini-embedding-001") is None


def test_cohere_billed_units_are_the_reported_count():
    res = _cohere({"billed_units": {"input_tokens": 7777}})
    assert res.usage.prompt_tokens == 7777
    assert upstream_usage(res, "cohere/embed-v4.0") is res.usage


def test_a_cohere_answer_without_billed_units_is_not_reported():
    res = _cohere({})
    assert res.usage.prompt_tokens > 0, "litellm no longer counts the input itself"
    assert upstream_usage(res, "cohere/embed-v4.0") is None


def test_an_openai_compatible_count_is_passed_through():
    fake = FakeUpstream("U")
    fake.usage = {"prompt_tokens": 7777, "total_tokens": 7777}

    async def call():
        return await litellm.aembedding(
            model="openai/emb", input=[TEN], api_base=fake.base, api_key="sk-fake"
        )

    res = asyncio.run(call())
    assert upstream_usage(res, "openai/emb").prompt_tokens == 7777
