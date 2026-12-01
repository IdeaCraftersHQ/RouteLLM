"""The Gemini `embedContent` and `batchEmbedContents` routes: conformance, dialect cases, SDK.

The routes run the `/v1/embeddings` pipeline against the harness's
embedding endpoint `e`, an OpenAI-compatible model on a loopback fake.
That upstream is not a Gemini model, so `taskType` and `title` are
refused here; their forwarding to a Gemini upstream is covered in
`test_embeddings_dialects_server.py`.
"""

import json

import httpx
import pytest

from routellm.embedding_parts import MAX_PARTS
from routellm.tests import optional
from routellm.tests.adapters.conformance import (
    EMBEDDER,
    KEY,
    Embedded,
    EmbeddingSuite,
    EmbedDriver,
    Http,
    fake_vector,
)

pytestmark = pytest.mark.slow

AUTH = {"x-goog-api-key": KEY}
BATCH = f"/v1beta/models/{EMBEDDER}:batchEmbedContents"
SINGLE = f"/v1beta/models/{EMBEDDER}:embedContent"


def entry(text: str, **more) -> dict:
    return {"model": f"models/{EMBEDDER}", "content": {"parts": [{"text": text}]}, **more}


class GeminiEmbedDriver(EmbedDriver):
    def build(self, model: str, inputs: list[str]) -> Http:
        requests = [
            {"model": f"models/{model}", "content": {"parts": [{"text": t}]}} for t in inputs
        ]
        return Http(
            "POST", f"/v1beta/models/{model}:batchEmbedContents", json={"requests": requests}
        )

    def authorize(self, http: Http, key: str | None) -> Http:
        if key is not None:
            http.headers["x-goog-api-key"] = key
        return http

    def parse(self, response: httpx.Response) -> Embedded:
        body = response.json()
        assert set(body) <= {"embeddings", "usageMetadata"}, body
        tokens = (body.get("usageMetadata") or {}).get("promptTokenCount")
        return Embedded(vectors=[e["values"] for e in body["embeddings"]], input_tokens=tokens)

    def parse_error(self, response: httpx.Response) -> str:
        error = response.json()["error"]
        assert set(error) == {"code", "message", "status"}
        assert error["code"] == response.status_code
        return error["message"]

    def unsupported(self) -> Http:
        part = {"inlineData": {"mimeType": "image/png", "data": "AA"}}
        return Http("POST", BATCH, json={"requests": [{"content": {"parts": [part]}}]})


class TestGeminiEmbed(EmbeddingSuite):
    driver = GeminiEmbedDriver()


# -- dialect cases ------------------------------------------------------------


def post(harness, path: str, body, **params) -> httpx.Response:
    return httpx.post(
        f"{harness.base}{path}", json=body, headers=AUTH, params=params or None, timeout=60
    )


def refused(response: httpx.Response, harness, *words: str) -> str:
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["status"] == "INVALID_ARGUMENT" and error["code"] == 400
    assert all(w in error["message"] for w in words), error["message"]
    assert not harness.upstream.hits
    return error["message"]


def test_embed_content_answers_one_embedding(harness):
    harness.upstream.usage = {"prompt_tokens": 2, "total_tokens": 2}
    response = post(harness, SINGLE, {"content": {"parts": [{"text": "hello"}], "role": "user"}})
    assert response.status_code == 200, response.text
    assert response.json() == {
        "embedding": {"values": fake_vector(0, "hello")},
        "usageMetadata": {"promptTokenCount": 2},
    }
    sent = harness.upstream.hits[-1][2]
    assert sent["input"] == "hello" and sent["model"] == "model-e"


def test_no_usage_from_the_upstream_means_none_in_the_answer(harness):
    harness.upstream.usage = {"prompt_tokens": 0, "total_tokens": 0}
    body = post(harness, BATCH, {"requests": [entry("a")]}).json()
    assert body == {"embeddings": [{"values": fake_vector(0, "a")}]}


def test_every_version_prefix_and_both_model_spellings_are_served(harness):
    for version in ("/v1beta", "/v1"):
        for model in (EMBEDDER, f"models/{EMBEDDER}"):
            path = f"{version}/models/{model}:embedContent"
            response = post(harness, path, {"content": {"parts": [{"text": "x"}]}})
            assert response.status_code == 200, (path, response.text)
            batch = f"{version}/models/{model}:batchEmbedContents"
            assert post(harness, batch, {"requests": [entry("x")]}).status_code == 200


def test_key_in_query_string_authenticates_and_bearer_does_not(harness):
    body = {"requests": [entry("x")]}
    ok = httpx.post(f"{harness.base}{BATCH}", json=body, params={"key": KEY}, timeout=60)
    assert ok.status_code == 200, ok.text
    bearer = httpx.post(
        f"{harness.base}{BATCH}", json=body, headers={"authorization": f"Bearer {KEY}"}, timeout=60
    )
    assert bearer.status_code == 401
    assert bearer.json()["error"]["status"] == "UNAUTHENTICATED"


def test_output_dimensionality_is_dimensions_at_top_level_or_in_config(harness):
    single = {"content": {"parts": [{"text": "x"}]}, "outputDimensionality": 3}
    assert post(harness, SINGLE, single).status_code == 200
    nested = {
        "content": {"parts": [{"text": "x"}]},
        "embedContentConfig": {"outputDimensionality": 3},
    }
    assert post(harness, SINGLE, nested).status_code == 200
    batch = {"requests": [entry("a", outputDimensionality=3), entry("b", output_dimensionality=3)]}
    assert post(harness, BATCH, batch).status_code == 200
    assert [b[2]["dimensions"] for b in harness.upstream.hits] == [3, 3, 3]


def test_no_op_defaults_are_accepted_and_not_sent(harness):
    config = {
        "taskType": "TASK_TYPE_UNSPECIFIED",
        "autoTruncate": True,
        "documentOcr": False,
        "audioTrackExtraction": False,
    }
    body = {"content": {"parts": [{"text": "x"}], "role": "user"}, "embedContentConfig": config}
    assert post(harness, SINGLE, body).status_code == 200
    sent = harness.upstream.hits[-1][2]
    assert not {"task_type", "taskType", "title", "auto_truncate"} & set(sent)


def test_the_client_model_spelling_routes_unchanged(harness):
    response = post(
        harness, "/v1beta/models/E:embedContent", {"content": {"parts": [{"text": "x"}]}}
    )
    assert response.status_code == 400
    assert "'E' names no configured tier or endpoint" in response.json()["error"]["message"]


@pytest.mark.parametrize(
    ("more", "words"),
    [
        ({"taskType": "RETRIEVAL_QUERY"}, ("taskType", "Gemini", "'e'")),
        ({"task_type": "CLUSTERING"}, ("taskType",)),
        ({"title": "Doc"}, ("title", "Gemini")),
        (
            {"embedContentConfig": {"taskType": "RETRIEVAL_DOCUMENT", "title": "T"}},
            ("taskType", "title"),
        ),
    ],
)
def test_a_vector_changing_field_is_refused_for_an_upstream_of_another_provider(
    harness, more, words
):
    body = {"content": {"parts": [{"text": "x"}]}, **more}
    refused(post(harness, SINGLE, body), harness, *words)
    refused(post(harness, BATCH, {"requests": [entry("x", **more)]}), harness, *words)


def test_a_batch_whose_entries_differ_is_one_call_per_group_answered_in_order(harness):
    requests = [
        entry("a", outputDimensionality=3),
        entry("bb", outputDimensionality=4),
        entry("ccc", outputDimensionality=4),
        entry("dddd", outputDimensionality=3),
    ]
    response = post(harness, BATCH, {"requests": requests})
    assert response.status_code == 200, response.text
    # Each group is its own call, in order of its first entry.
    assert [(b["input"], b["dimensions"]) for _, _, b in harness.upstream.hits] == [
        (["a", "dddd"], 3),
        (["bb", "ccc"], 4),
    ]
    assert response.json() == {
        "embeddings": [
            {"values": fake_vector(0, "a")},
            {"values": fake_vector(0, "bb")},
            {"values": fake_vector(1, "ccc")},
            {"values": fake_vector(1, "dddd")},
        ],
        # The fake reports one token per input: 2 + 2.
        "usageMetadata": {"promptTokenCount": 4},
    }
    path = json.loads(response.headers["x-routellm-path"])
    assert path == [{"tier": None, "parts": 2}]


def test_a_later_group_that_fails_fails_the_whole_request(harness):
    harness.upstream.mode = lambda body: "500" if body.get("dimensions") == 4 else "ok"
    requests = [entry("a", outputDimensionality=3), entry("bb", outputDimensionality=4)]
    response = post(harness, BATCH, {"requests": requests})
    assert response.status_code == 502, response.text
    assert set(response.json()) == {"error"}
    assert response.json()["error"]["status"] == "UNAVAILABLE"
    assert len(harness.upstream.hits) == 2


def test_every_group_is_checked_before_anything_is_sent(harness):
    # The second group asks for a Gemini-only field the endpoint cannot honour.
    requests = [entry("a"), entry("b", taskType="CLUSTERING")]
    refused(post(harness, BATCH, {"requests": requests}), harness, "taskType", "Gemini")


def test_a_batch_mixing_more_groups_than_the_bound_is_refused(harness):
    requests = [entry(str(i), outputDimensionality=i + 1) for i in range(MAX_PARTS + 1)]
    refused(post(harness, BATCH, {"requests": requests}), harness, f"at most {MAX_PARTS}")
    same = [entry(str(i), outputDimensionality=(i % MAX_PARTS) + 1) for i in range(20)]
    assert post(harness, BATCH, {"requests": same}).status_code == 200
    assert len(harness.upstream.hits) == MAX_PARTS


def test_a_batch_whose_entries_name_another_model_is_refused(harness):
    requests = [entry("a"), {**entry("b"), "model": "models/other"}]
    refused(post(harness, BATCH, {"requests": requests}), harness, "requests[1].model", "other")


@pytest.mark.parametrize(
    ("body", "words"),
    [
        (
            {"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "AA"}}]}},
            ("inlineData",),
        ),
        ({"content": {"parts": [{"fileData": {"fileUri": "x"}}]}}, ("fileData",)),
        ({"content": {"parts": [{"text": "a"}, {"text": "b"}]}}, ("one text part",)),
        ({"content": {"parts": []}}, ("one text part",)),
        ({"content": {"parts": [{"text": 3}]}}, ("text",)),
        ({}, ("content",)),
        ({"content": {"parts": [{"text": "a"}], "x": 1}}, ("x",)),
        ({"content": {"parts": [{"text": "a"}]}, "model": "models/other"}, ("model", "other")),
        (
            {"content": {"parts": [{"text": "a"}]}, "embedContentConfig": {"autoTruncate": False}},
            ("autoTruncate",),
        ),
        (
            {"content": {"parts": [{"text": "a"}]}, "embedContentConfig": {"documentOcr": True}},
            ("documentOcr",),
        ),
        ({"content": {"parts": [{"text": "a"}]}, "embedContentConfig": {"x": 1}}, ("x",)),
        (
            {
                "content": {"parts": [{"text": "a"}]},
                "outputDimensionality": 3,
                "embedContentConfig": {"outputDimensionality": 4},
            },
            ("outputDimensionality",),
        ),
        (
            {"content": {"parts": [{"text": "a"}]}, "outputDimensionality": 0},
            ("outputDimensionality",),
        ),
        ({"content": {"parts": [{"text": "a"}]}, "requests": []}, ("requests",)),
    ],
)
def test_what_embed_content_cannot_carry_is_refused(harness, body, words):
    refused(post(harness, SINGLE, body), harness, *words)


@pytest.mark.parametrize(
    ("body", "words"),
    [
        ({"requests": []}, ("requests",)),
        ({"requests": "x"}, ("requests",)),
        ({"content": {}}, ("content",)),
    ],
)
def test_what_a_batch_cannot_carry_is_refused(harness, body, words):
    refused(post(harness, BATCH, body), harness, *words)


# -- the official client ------------------------------------------------------


@pytest.fixture
def genai(harness):
    genai = optional.importorskip("google.genai", "adapters")
    types = optional.importorskip("google.genai.types", "adapters")

    def client(api_version: str | None = None):
        options = {"base_url": harness.base}
        if api_version:
            options["api_version"] = api_version
        return genai.Client(api_key=KEY, http_options=types.HttpOptions(**options))

    client.types = types
    client.errors = optional.importorskip("google.genai.errors", "adapters")
    return client


@pytest.mark.parametrize("api_version", [None, "v1beta"])
def test_sdk_embed_content(genai, harness, api_version):
    harness.upstream.usage = {"prompt_tokens": 5, "total_tokens": 5}
    client = genai(api_version)  # held: a dropped client closes its connection pool
    reply = client.models.embed_content(model=EMBEDDER, contents=["a", "bb"])
    assert [e.values for e in reply.embeddings] == [fake_vector(0, "a"), fake_vector(1, "bb")]
    assert reply.usage_metadata.prompt_token_count == 5
    assert harness.upstream.hits[-1][2]["input"] == ["a", "bb"]


def test_sdk_embed_content_with_dimensionality(genai, harness):
    config = genai.types.EmbedContentConfig(output_dimensionality=3)
    client = genai()
    reply = client.models.embed_content(model=EMBEDDER, contents="hello", config=config)
    assert [e.values for e in reply.embeddings] == [fake_vector(0, "hello")]
    assert harness.upstream.hits[-1][2]["dimensions"] == 3


def test_sdk_errors(genai, harness):
    config = genai.types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    client = genai()
    with pytest.raises(genai.errors.ClientError) as refused_:
        client.models.embed_content(model=EMBEDDER, contents="x", config=config)
    assert refused_.value.code == 400 and "taskType" in refused_.value.message
    with pytest.raises(genai.errors.ClientError) as denied:
        client.models.embed_content(model="a", contents="x")
    assert denied.value.code == 400 and "embeddings: true" in denied.value.message
    assert not harness.upstream.hits
