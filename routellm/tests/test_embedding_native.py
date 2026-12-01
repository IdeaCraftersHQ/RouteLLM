"""Which upstreams take a dialect's provider fields, and what litellm sends them.

`native_kwargs` decides per endpoint model; the cases at the bottom call
litellm directly against a `FakeUpstream` on 127.0.0.1 with dummy AWS
credentials (nothing leaves the host), so a litellm release that starts
or stops carrying a field to a hosted family fails here.
"""

import asyncio

import litellm
import pytest

from routellm.controller import RoutingError
from routellm.embedding_native import (
    BEDROCK_COHERE,
    NativeParams,
    family_of,
    native_kwargs,
    upstream_usage,
)
from routellm.tests.fake_upstream import FakeUpstream

COHERE = NativeParams(
    label="Cohere",
    providers=frozenset({"cohere", BEDROCK_COHERE}),
    required={"input_type": "search_query"},
    optional={"truncate": "END"},
    needs=("input_type",),
    only={"max_tokens": frozenset({"cohere"})},
)
GEMINI = NativeParams(
    label="Gemini",
    providers=frozenset({"gemini"}),
    required={"task_type": "RETRIEVAL_QUERY"},
    fields={"task_type": "taskType"},
)


@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("cohere/embed-v4.0", "cohere"),
        ("bedrock/cohere.embed-v4:0", BEDROCK_COHERE),
        ("bedrock/us.cohere.embed-english-v3", BEDROCK_COHERE),
        ("bedrock/amazon.titan-embed-text-v2:0", "bedrock"),
        ("azure_ai/Cohere-embed-v3-english", "azure_ai"),
        ("vertex_ai/text-embedding-005", "vertex_ai"),
        ("gemini/gemini-embedding-001", "gemini"),
    ],
)
def test_family_of(model, family):
    assert family_of(model) == family


def test_a_cohere_model_on_bedrock_takes_input_type_and_truncate():
    assert native_kwargs(COHERE, "ep", "bedrock/cohere.embed-v4:0") == {
        "input_type": "search_query",
        "truncate": "END",
    }


def test_max_tokens_is_refused_for_a_cohere_model_on_bedrock():
    native = NativeParams(**{**COHERE.__dict__, "required": {"input_type": "x", "max_tokens": 8}})
    with pytest.raises(RoutingError, match="max_tokens changes the vector, and litellm does not"):
        native_kwargs(native, "ep", "bedrock/cohere.embed-v4:0")
    assert native_kwargs(native, "ep", "cohere/embed-v4.0")["max_tokens"] == 8


def test_a_cohere_model_on_bedrock_needs_input_type():
    native = NativeParams(**{**COHERE.__dict__, "required": {}})
    with pytest.raises(RoutingError, match="input_type is required"):
        native_kwargs(native, "ep", "bedrock/cohere.embed-english-v3")


@pytest.mark.parametrize(
    ("native", "model", "field"),
    [
        (COHERE, "azure_ai/Cohere-embed-v3-english", "input_type"),
        (COHERE, "azure/cohere-embed", "input_type"),
        (COHERE, "bedrock/amazon.titan-embed-text-v2:0", "input_type"),
        (GEMINI, "vertex_ai/text-embedding-005", "taskType"),
    ],
)
def test_families_not_recognised_stay_refused(native, model, field):
    with pytest.raises(RoutingError, match=f"{field} is a .* embedding parameter"):
        native_kwargs(native, "ep", model)


# -- what litellm sends -----------------------------------------------------


def _bedrock(monkeypatch, **params):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDFAKE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    fake = FakeUpstream("U")
    fake.native = lambda body: {
        "id": "c-1",
        "texts": body["texts"],
        "response_type": "embeddings_by_type",
        "embeddings": {"float": [[0.5, 0.25] for _ in body["texts"]]},
    }

    async def call():
        return await litellm.aembedding(
            model="bedrock/cohere.embed-v4:0", input=["x"], api_base=fake.base, **params
        )

    res = asyncio.run(call())
    ((path, _, body),) = fake.hits
    return path, body, res


def test_litellm_carries_cohere_fields_to_bedrock_unchanged(monkeypatch):
    path, body, _ = _bedrock(
        monkeypatch, input_type="search_query", truncate="START", dimensions=256
    )
    assert path.endswith("/model/cohere.embed-v4%3A0/invoke")
    assert body == {
        "input_type": "search_query",
        "texts": ["x"],
        "truncate": "START",
        "output_dimension": 256,
    }


def test_litellm_still_drops_max_tokens_for_bedrock(monkeypatch):
    _, body, _ = _bedrock(monkeypatch, input_type="search_query", max_tokens=64)
    assert "max_tokens" not in body, (
        "litellm now sends max_tokens to a Cohere model on Bedrock: drop the "
        "`only` restriction on max_tokens in routellm/adapters/cohere_embed.py"
    )


def test_bedrock_usage_without_billed_units_is_not_reported(monkeypatch):
    _, _, res = _bedrock(monkeypatch, input_type="search_query")
    assert res.usage.prompt_tokens > 0
    assert upstream_usage(res, "bedrock/cohere.embed-v4:0") is None
