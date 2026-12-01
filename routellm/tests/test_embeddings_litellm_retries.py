"""litellm's embedding path and `max_retries=0`: what `NO_RETRIES` works around.

litellm turns a falsy `max_retries` into its default on the embedding
path, so the provider SDK under it retries a 429 in place.
`routellm.embedding_call.NO_RETRIES` is a zero that survives that. These
cases call litellm directly against a `FakeUpstream` on 127.0.0.1 that
answers 429 with a short `Retry-After`, and count the requests:

- a plain 0 must still be retried: when it is not, litellm has been
  fixed and the workaround can go;
- `NO_RETRIES` must reach the SDK as 0: when it does not, the
  workaround no longer works and embeddings retry under cooldown again.
"""

import asyncio

import litellm
import pytest

from routellm.embedding_call import NO_RETRIES
from routellm.tests.fake_upstream import FakeUpstream


def _requests(max_retries) -> int:
    fake = FakeUpstream("U", mode="429")
    fake.retry_after = "0.05"

    async def call():
        await litellm.aembedding(
            model="openai/emb",
            input=["x"],
            api_base=fake.base,
            api_key="sk-fake",
            max_retries=max_retries,
        )

    with pytest.raises(litellm.RateLimitError):
        asyncio.run(call())
    return len(fake.hits)


def test_litellm_still_replaces_a_plain_zero_with_its_default():
    sent = _requests(0)
    assert sent == litellm.DEFAULT_MAX_RETRIES + 1, (
        f"litellm now keeps max_retries=0 on the embedding path ({sent} request): "
        "NO_RETRIES in routellm/embedding_call.py is no longer needed; remove it "
        "and this test"
    )


def test_no_retries_reaches_the_sdk_as_zero():
    sent = _requests(NO_RETRIES)
    assert sent == 1, (
        f"NO_RETRIES no longer stops the SDK retrying ({sent} requests): "
        "re-check litellm's embedding path"
    )
