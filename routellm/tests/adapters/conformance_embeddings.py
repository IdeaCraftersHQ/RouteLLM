"""Conformance harness, embeddings: one set of cases per dialect embeddings route.

A dialect with an embeddings route supplies an `EmbedDriver` and
subclasses `EmbeddingSuite`; its cases run against the harness's
embedding endpoint `e` (`capabilities: embeddings: true`). Import both
from `routellm.tests.adapters.conformance`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import httpx
import pytest

from routellm.tests.adapters.conformance_harness import KEY, Harness, Http

# -- embeddings ---------------------------------------------------------------

#: The harness endpoint that embeds; the chat endpoints `a` and `b` do not.
EMBEDDER = "e"


@dataclass
class Embedded:
    """What a dialect's embedding answer says: one vector per input, in order."""

    vectors: list[list[float]] = field(default_factory=list)
    input_tokens: int | None = None


class EmbedDriver:
    """The client side of one dialect's embeddings route. Implement all five."""

    def build(self, model: str, inputs: list[str]) -> Http:
        """The request embedding `inputs` with `model`, without credentials."""
        raise NotImplementedError

    def authorize(self, http: Http, key: str | None) -> Http:
        raise NotImplementedError

    def parse(self, response: httpx.Response) -> Embedded:
        raise NotImplementedError

    def parse_error(self, response: httpx.Response) -> str:
        raise NotImplementedError

    def unsupported(self) -> Http:
        """A request carrying a field the route refuses."""
        raise NotImplementedError


def fake_vector(index: int, text: str) -> list[float]:
    """The vector `FakeUpstream` answers for input `text` at `index`."""
    return [float(index), float(len(text)), 0.5]


class EmbeddingSuite:
    """Subclass, set `driver` (an `EmbedDriver`), optionally `skip`.

    Every case runs the `/v1/embeddings` pipeline behind the dialect's
    route, so a refusal there (a model that does not embed) is the
    dialect's own error, and nothing reaches the upstream.
    """

    driver: EmbedDriver
    skip: dict[str, str] = {}  # noqa: RUF012

    @pytest.fixture(autouse=True)
    def _setup(self, harness: Harness, request):
        case = request.node.name.removeprefix("test_")
        if case in self.skip:
            pytest.skip(self.skip[case])
        self.h = harness

    def call(self, model: str, inputs: list[str], key: str | None = KEY) -> httpx.Response:
        return self.h.send(self.driver.authorize(self.driver.build(model, inputs), key))

    def embedded(self) -> list[dict]:
        return [b for p, _, b in self.h.upstream.hits if p.rstrip("/").endswith("/embeddings")]

    def test_embed_one(self):
        response = self.call(EMBEDDER, ["hello"])
        assert response.status_code == 200, response.text
        assert self.driver.parse(response).vectors == [fake_vector(0, "hello")]
        (body,) = self.embedded()
        assert body["model"] == "model-e" and body["input"] in ("hello", ["hello"])

    def test_embed_many_in_order(self):
        response = self.call(EMBEDDER, ["a", "bbb", "cc"])
        assert response.status_code == 200, response.text
        vectors = self.driver.parse(response).vectors
        assert vectors == [fake_vector(i, t) for i, t in enumerate(["a", "bbb", "cc"])]
        assert [b["input"] for b in self.embedded()] == [["a", "bbb", "cc"]]

    def test_embed_usage(self):
        self.h.upstream.usage = {"prompt_tokens": 7, "total_tokens": 7}
        response = self.call(EMBEDDER, ["a", "b"])
        assert response.status_code == 200, response.text
        assert self.driver.parse(response).input_tokens == 7

    def test_embed_decision_path_header(self):
        response = self.call(EMBEDDER, ["a"])
        assert response.status_code == 200, response.text
        path = json.loads(response.headers["x-routellm-path"])
        assert path == [{"tier": None}]

    def test_embed_chat_model_refused(self):
        response = self.call("a", ["a"])
        assert response.status_code == 400, response.text
        assert "embeddings: true" in self.driver.parse_error(response)
        assert not self.h.upstream.hits

    def test_embed_upstream_error(self):
        self.h.upstream.mode = "500"
        response = self.call(EMBEDDER, ["a"])
        assert response.status_code == 502, response.text
        assert "request id" in self.driver.parse_error(response)

    def test_embed_unauthorized(self):
        response = self.call(EMBEDDER, ["a"], key=None)
        assert response.status_code == 401, response.text
        assert self.driver.parse_error(response)
        assert not self.h.upstream.hits

    def test_embed_refuses_unsupported_field(self):
        response = self.h.send(self.driver.authorize(self.driver.unsupported(), KEY))
        assert response.status_code == 400, response.text
        assert self.driver.parse_error(response)
        assert not self.h.upstream.hits
