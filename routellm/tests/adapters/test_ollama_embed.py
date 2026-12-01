"""The Ollama native `/api/embed` route: conformance, dialect cases, official client.

The route runs the `/v1/embeddings` pipeline against the harness's
embedding endpoint `e`; every upstream is a fake on loopback.
"""

import httpx
import pytest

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

AUTH = {"authorization": f"Bearer {KEY}"}


class OllamaEmbedDriver(EmbedDriver):
    def build(self, model: str, inputs: list[str]) -> Http:
        return Http("POST", "/api/embed", json={"model": model, "input": inputs})

    def authorize(self, http: Http, key: str | None) -> Http:
        if key is not None:
            http.headers["authorization"] = f"Bearer {key}"
        return http

    def parse(self, response: httpx.Response) -> Embedded:
        body = response.json()
        assert body["total_duration"] >= 0 and body["load_duration"] == 0
        return Embedded(vectors=body["embeddings"], input_tokens=body["prompt_eval_count"])

    def parse_error(self, response: httpx.Response) -> str:
        return response.json()["error"]

    def unsupported(self) -> Http:
        return Http("POST", "/api/embed", json={"model": EMBEDDER, "input": "x", "bogus": 1})


class TestOllamaEmbed(EmbeddingSuite):
    driver = OllamaEmbedDriver()


# -- dialect cases ------------------------------------------------------------


def embed(harness, **body) -> httpx.Response:
    body.setdefault("model", EMBEDDER)
    body.setdefault("input", "hi")
    return httpx.post(f"{harness.base}/api/embed", json=body, headers=AUTH, timeout=60)


def refused(response: httpx.Response, harness, *words: str) -> None:
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert all(w in error for w in words), error
    assert not harness.upstream.hits


def test_a_string_input_is_one_vector_and_the_client_model_name_is_echoed(harness):
    response = embed(harness, model=f"{EMBEDDER}:latest", input="hello")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == f"{EMBEDDER}:latest"
    assert body["embeddings"] == [fake_vector(0, "hello")]
    assert harness.upstream.hits[-1][2]["input"] == "hello"


def test_dimensions_is_forwarded(harness):
    assert embed(harness, dimensions=3).status_code == 200
    assert harness.upstream.hits[-1][2]["dimensions"] == 3


def test_runner_knobs_keep_alive_and_truncate_are_accepted_and_ignored(harness):
    response = embed(harness, keep_alive="5m", truncate=False, options={"num_ctx": 2048})
    assert response.status_code == 200, response.text
    sent = harness.upstream.hits[-1][2]
    assert not {"keep_alive", "truncate", "options", "num_ctx"} & set(sent)


@pytest.mark.parametrize(
    ("body", "words"),
    [
        ({"options": {"temperature": 0.1}}, ("options.temperature",)),
        ({"options": "fast"}, ("options",)),
        ({"input": ""}, ("input",)),
        ({"input": []}, ("input",)),
        ({"input": [1, 2]}, ("input",)),
        ({"dimensions": 0}, ("dimensions",)),
        ({"dimensions": "8"}, ("dimensions",)),
        ({"suffix": "x"}, ("suffix",)),
    ],
)
def test_what_embed_cannot_carry_is_refused(harness, body, words):
    refused(embed(harness, **body), harness, *words)


def test_a_tier_reaching_no_embedding_endpoint_is_refused(harness):
    response = embed(harness, model="default")
    assert response.status_code == 400
    assert "no embedding endpoint" in response.json()["error"]
    assert not harness.upstream.hits and not harness.other.hits


# -- the official client ------------------------------------------------------


@pytest.fixture
def client(harness):
    ollama = optional.importorskip("ollama", "adapters")
    return ollama.Client(host=harness.base, headers=AUTH)


def test_client_embed(client, harness):
    harness.upstream.usage = {"prompt_tokens": 5, "total_tokens": 5}
    reply = client.embed(model=EMBEDDER, input=["a", "bb"])
    assert reply.model == EMBEDDER
    assert reply.embeddings == [fake_vector(0, "a"), fake_vector(1, "bb")]
    assert reply.prompt_eval_count == 5


def test_client_embed_one_string_with_dimensions(client, harness):
    reply = client.embed(model=EMBEDDER, input="hello", dimensions=3)
    assert reply.embeddings == [fake_vector(0, "hello")]
    assert harness.upstream.hits[-1][2]["dimensions"] == 3


def test_client_embed_errors(client, harness):
    ollama = optional.importorskip("ollama", "adapters")
    with pytest.raises(ollama.ResponseError) as refused_:
        client.embed(model="a", input="x")
    assert refused_.value.status_code == 400
    with pytest.raises(ollama.ResponseError) as denied:
        ollama.Client(host=harness.base).embed(model=EMBEDDER, input="x")
    assert denied.value.status_code == 401
