"""The Cohere `/v2/embed` and `/v1/embed` routes: conformance, dialect cases, official client.

The routes run the `/v1/embeddings` pipeline against the harness's
embedding endpoint `e`, an OpenAI-compatible model on a loopback fake.
That upstream is not a Cohere model, so the fields only a Cohere model
honours are refused here; their forwarding to a Cohere upstream is
covered in `test_embeddings_dialects_server.py`.
"""

import httpx
import pytest

from routellm.tests import optional
from routellm.tests.adapters.conformance import (
    COHERE_EMBEDDER,
    EMBEDDER,
    KEY,
    Embedded,
    EmbeddingSuite,
    EmbedDriver,
    Http,
    fake_vector,
)

pytestmark = pytest.mark.slow

AUTH = {"authorization": f"Bearer {KEY}"}


class CohereEmbedDriver(EmbedDriver):
    def build(self, model: str, inputs: list[str]) -> Http:
        return Http("POST", "/v2/embed", json={"model": model, "texts": inputs})

    def authorize(self, http: Http, key: str | None) -> Http:
        if key is not None:
            http.headers["authorization"] = f"Bearer {key}"
        return http

    def parse(self, response: httpx.Response) -> Embedded:
        body = response.json()
        assert body["response_type"] == "embeddings_by_type" and body["id"]
        assert set(body["embeddings"]) == {"float"}
        return Embedded(
            vectors=body["embeddings"]["float"],
            input_tokens=body["meta"]["billed_units"]["input_tokens"],
        )

    def parse_error(self, response: httpx.Response) -> str:
        body = response.json()
        assert set(body) <= {"message", "id"}, body
        return body["message"]

    def unsupported(self) -> Http:
        return Http(
            "POST", "/v2/embed", json={"model": EMBEDDER, "images": ["data:image/png;base64,AA"]}
        )


class TestCohereEmbed(EmbeddingSuite):
    driver = CohereEmbedDriver()


# -- dialect cases ------------------------------------------------------------


def embed(harness, path="/v2/embed", **body) -> httpx.Response:
    body.setdefault("model", EMBEDDER)
    if "inputs" not in body:
        body.setdefault("texts", ["hi"])
    return httpx.post(f"{harness.base}{path}", json=body, headers=AUTH, timeout=60)


def refused(response: httpx.Response, harness, *words: str) -> str:
    assert response.status_code == 400, response.text
    body = response.json()
    assert set(body) <= {"message", "id"}, body
    assert all(w in body["message"] for w in words), body["message"]
    assert not harness.upstream.hits
    return body["message"]


def test_texts_are_embedded_in_order_and_answered_by_type(harness):
    harness.upstream.usage = {"prompt_tokens": 4, "total_tokens": 4}
    response = embed(harness, texts=["a", "bb"], embedding_types=["float"])
    assert response.status_code == 200, response.text
    body = response.json()
    assert list(body) == ["id", "embeddings", "texts", "meta", "response_type"]
    assert body["embeddings"] == {"float": [fake_vector(0, "a"), fake_vector(1, "bb")]}
    assert body["texts"] == ["a", "bb"]
    assert body["meta"]["billed_units"] == {"input_tokens": 4}
    sent = harness.upstream.hits[-1][2]
    assert sent["input"] == ["a", "bb"] and sent["model"] == "model-e"
    assert "encoding_format" not in sent


def test_output_dimension_is_dimensions(harness):
    assert embed(harness, output_dimension=3).status_code == 200
    assert harness.upstream.hits[-1][2]["dimensions"] == 3


def test_single_text_inputs_are_embedded_as_texts(harness):
    inputs = [
        {"content": [{"type": "text", "text": "one"}]},
        {"content": [{"type": "text", "text": "two"}]},
    ]
    response = embed(harness, inputs=inputs)
    assert response.status_code == 200, response.text
    assert response.json()["texts"] == ["one", "two"]
    assert harness.upstream.hits[-1][2]["input"] == ["one", "two"]


def test_priority_and_null_fields_are_accepted_and_not_sent(harness):
    response = embed(harness, priority=3, input_type=None, images=None, embedding_types=None)
    assert response.status_code == 200, response.text
    sent = harness.upstream.hits[-1][2]
    assert not {"priority", "input_type", "images", "embedding_types"} & set(sent)


def test_truncate_is_accepted_and_not_sent_to_another_provider(harness):
    for value in ("NONE", "START", "END"):
        assert embed(harness, truncate=value).status_code == 200
    assert all("truncate" not in body for _, _, body in harness.upstream.hits)


def test_the_client_model_spelling_routes_unchanged(harness):
    response = embed(harness, model="E")
    assert response.status_code == 400
    assert "'E' names no configured tier or endpoint" in response.json()["message"]


@pytest.mark.parametrize(
    ("field", "value"),
    [("input_type", "search_query"), ("input_type", "classification"), ("max_tokens", 8)],
)
def test_a_vector_changing_field_is_refused_for_an_upstream_of_another_provider(
    harness, field, value
):
    message = refused(embed(harness, **{field: value}), harness, field, "Cohere", "'e'")
    assert "model-e" in message


@pytest.mark.parametrize("kind", ["int8", "uint8", "binary", "ubinary", "base64"])
def test_encodings_other_than_float_are_refused(harness, kind):
    refused(embed(harness, embedding_types=["float", kind]), harness, "embedding_types", kind)


@pytest.mark.parametrize(
    ("body", "words"),
    [
        ({"images": ["data:image/png;base64,AA"]}, ("images",)),
        (
            {"inputs": [{"content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
            ("inputs[0]", "image_url"),
        ),
        (
            {
                "inputs": [
                    {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
                ]
            },
            ("inputs[0]", "one text"),
        ),
        ({"inputs": [{"content": [{"type": "text", "text": "a"}], "x": 1}]}, ("x",)),
        ({"inputs": [], "texts": None}, ("inputs",)),
        ({"inputs": [{"content": [{"type": "text", "text": "a"}]}], "texts": ["b"]}, ("texts",)),
        ({"texts": []}, ("texts",)),
        ({"texts": "hi"}, ("texts",)),
        ({"texts": [1]}, ("texts",)),
        ({"model": ""}, ("model",)),
        ({"embedding_types": "float"}, ("embedding_types",)),
        ({"embedding_types": []}, ("embedding_types",)),
        ({"truncate": "MIDDLE"}, ("truncate",)),
        ({"output_dimension": 0}, ("output_dimension",)),
        ({"max_tokens": "8"}, ("max_tokens",)),
        ({"input_type": 3}, ("input_type",)),
        ({"connectors": []}, ("connectors",)),
    ],
)
def test_what_embed_cannot_carry_is_refused(harness, body, words):
    refused(embed(harness, **body), harness, *words)


def test_a_body_that_is_not_an_object_is_refused(harness):
    response = httpx.post(f"{harness.base}/v2/embed", json=["x"], headers=AUTH, timeout=60)
    assert response.status_code == 400 and "object" in response.json()["message"]


def test_v1_answers_floats_unless_types_are_asked(harness):
    plain = embed(harness, path="/v1/embed", texts=["a"])
    assert plain.status_code == 200, plain.text
    body = plain.json()
    assert body["response_type"] == "embeddings_floats"
    assert body["embeddings"] == [fake_vector(0, "a")]
    typed = embed(harness, path="/v1/embed", texts=["a"], embedding_types=["float"]).json()
    assert typed["response_type"] == "embeddings_by_type"
    assert typed["embeddings"] == {"float": [fake_vector(0, "a")]}


@pytest.mark.parametrize("field", ["inputs", "output_dimension", "max_tokens", "priority"])
def test_v1_refuses_the_v2_only_fields(harness, field):
    refused(embed(harness, path="/v1/embed", **{field: 1}), harness, field)


# -- the official client ------------------------------------------------------
#
# Against `ce`, a Cohere model on the harness's second fake: a real client
# sends `input_type` (the SDK makes it a required argument, and Cohere
# requires it for v3 and newer models), and that needs a Cohere upstream.


@pytest.fixture
def cohere(harness):
    def answer(body):
        texts = body.get("texts") or []
        return {
            "id": "c-1",
            "texts": texts,
            "response_type": "embeddings_by_type",
            "embeddings": {"float": [[9.0, float(len(t))] for t in texts]},
            "meta": {"billed_units": {"input_tokens": 5}},
        }

    harness.other.native = answer
    return optional.importorskip("cohere", "adapters")


def cohere_sent(harness) -> list[dict]:
    return [body for _, _, body in harness.other.hits]


def test_client_v2_embed(cohere, harness):
    client = cohere.ClientV2(api_key=KEY, base_url=harness.base)
    reply = client.embed(
        model=COHERE_EMBEDDER,
        input_type="search_query",
        texts=["a", "bb"],
        embedding_types=["float"],
    )
    assert reply.embeddings.float_ == [[9.0, 1.0], [9.0, 2.0]]
    assert reply.texts == ["a", "bb"]
    assert reply.meta.billed_units.input_tokens == 5
    (sent,) = cohere_sent(harness)
    assert sent["input_type"] == "search_query" and sent["texts"] == ["a", "bb"]


def test_client_v2_embed_dimension(cohere, harness):
    client = cohere.ClientV2(api_key=KEY, base_url=harness.base)
    reply = client.embed(
        model=COHERE_EMBEDDER, input_type="clustering", texts=["hello"], output_dimension=256
    )
    assert reply.embeddings.float_ == [[9.0, 5.0]]
    (sent,) = cohere_sent(harness)
    assert (sent["input_type"], sent["output_dimension"]) == ("clustering", 256)


def test_client_v1_embed(cohere, harness):
    client = cohere.Client(api_key=KEY, base_url=harness.base)
    reply = client.embed(model=COHERE_EMBEDDER, input_type="search_document", texts=["a"])
    assert reply.embeddings == [[9.0, 1.0]]
    assert cohere_sent(harness)[0]["input_type"] == "search_document"


def test_client_without_input_type_is_refused_for_a_cohere_model(cohere, harness):
    for client in (
        cohere.ClientV2(api_key=KEY, base_url=harness.base),
        cohere.Client(api_key=KEY, base_url=harness.base),
    ):
        with pytest.raises(cohere.errors.BadRequestError) as refused_:
            client.embed(model=COHERE_EMBEDDER, input_type=None, texts=["x"])
        assert refused_.value.body["message"].startswith("input_type is required")
    assert not cohere_sent(harness)


def test_client_errors(cohere, harness):
    client = cohere.ClientV2(api_key=KEY, base_url=harness.base)
    with pytest.raises(cohere.errors.BadRequestError) as refused_:
        client.embed(model=EMBEDDER, input_type="search_query", texts=["x"])
    assert "input_type" in refused_.value.body["message"]
    with pytest.raises(cohere.errors.BadRequestError):
        client.embed(
            model=COHERE_EMBEDDER, input_type="search_query", texts=["x"], embedding_types=["int8"]
        )
    with pytest.raises(cohere.errors.UnauthorizedError):
        cohere.ClientV2(api_key="sk-nope", base_url=harness.base).embed(
            model=COHERE_EMBEDDER, input_type="search_query", texts=["x"]
        )
    assert not harness.upstream.hits and not cohere_sent(harness)
