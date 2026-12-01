"""Intent detection that cannot run says so; it never pretends.

A provider outage, a timeout or a malformed answer from the embedding or
classification call is `IntentUnavailable`: no zero vector enters a
similarity, no `general` label is made up, nothing is cached, and the
controller routes the request by its addressed tier with
`intent_unavailable` on the path. A programming error propagates.
"""

import json
import logging
from types import SimpleNamespace
from typing import ClassVar

import litellm
import numpy as np
import pytest

import routellm.controller
from routellm.audit import Auditor, AuditRecord
from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.middleware.domain_intent_detector import DomainIntentDetector
from routellm.middleware.intent_model_selector import IntentModelMapping, IntentModelSelector
from routellm.routers.base import Router
from routellm.types import IntentUnavailable, ModelPair

DETECTOR_LOG = "routellm.middleware.domain_intent_detector"
SELECTOR_LOG = "routellm.middleware.intent_model_selector"


def _down(*_args, **_kwargs):
    raise litellm.exceptions.APIConnectionError(
        message="connection refused", llm_provider="openai", model="m"
    )


def _timeout(*_args, **_kwargs):
    raise litellm.exceptions.Timeout(message="too slow", model="m", llm_provider="openai")


def _rate_limited(*_args, **_kwargs):
    raise litellm.exceptions.RateLimitError(message="slow down", llm_provider="openai", model="m")


PROVIDER_FAILURES = [_down, _timeout, _rate_limited]


# --- embeddings ------------------------------------------------------------------------------


def _axis(width, index):
    vector = [0.0] * width
    vector[index] = 1.0
    return vector


class FakeEmbedder:
    """litellm.embedding stand-in: one axis per topic, a settable width.

    Texts starting with "FAIL" raise the configured failure; texts
    starting with "ODD" are answered at `odd_width`.
    """

    def __init__(self, width=4, failure=_down):
        self.width = width
        self.odd_width = width
        self.failure = failure
        self.calls = []

    def __call__(self, model, input):
        self.calls.append(input)
        if input.startswith("FAIL"):
            self.failure()
        width = self.odd_width if input.startswith("ODD") else self.width
        index = 0 if "contract" in input else 1
        return {"data": [{"embedding": _axis(width, index)}]}


@pytest.fixture
def embedder(monkeypatch):
    fake = FakeEmbedder()
    monkeypatch.setattr(litellm, "embedding", fake)
    return fake


def _detector(cache_path=None):
    detector = DomainIntentDetector(
        intent_mappings=[IntentModelMapping("legal"), IntentModelMapping("code")],
        embedding_model="some-embedder",
        cache_path=str(cache_path) if cache_path else None,
    )
    return detector


def _trained(cache_path=None):
    detector = _detector(cache_path)
    detector.add_examples("legal", ["a contract"])
    detector.add_examples("code", ["a function"])
    return detector


@pytest.mark.parametrize("failure", PROVIDER_FAILURES)
def test_an_embedding_outage_is_unavailable_not_a_zero_vector(embedder, failure):
    embedder.failure = failure
    detector = _trained()

    with pytest.raises(IntentUnavailable) as caught:
        detector._get_embedding("FAIL about a contract")

    assert caught.value.reason == type(_catch(failure)).__name__
    assert "FAIL about a contract" not in detector.embedding_cache


def test_an_embedding_outage_does_not_pick_the_first_intent(embedder):
    """Same-width zero vector used to tie every score at 0 and pick 'legal'."""
    detector = _trained()

    with pytest.raises(IntentUnavailable):
        detector.detect_intent("FAIL write a python function")
    with pytest.raises(IntentUnavailable):
        detector.get_intent_confidence("FAIL write a python function")


def test_a_working_embedding_still_classifies(embedder):
    detector = _trained()

    assert detector.detect_intent("draft a contract") == "legal"
    assert detector.detect_intent("write a function") == "code"


def test_a_failing_example_leaves_the_detector_as_it_was(embedder):
    detector = _trained()

    with pytest.raises(IntentUnavailable):
        detector.add_examples("legal", ["FAIL another contract"])

    assert detector.intent_examples["legal"] == ["a contract"]
    assert len(detector.intent_embeddings["legal"]) == 1


@pytest.mark.parametrize(
    "answer",
    [
        {"data": []},
        {"data": [{"embedding": []}]},
        {"data": [{"embedding": ["x", "y"]}]},
        {"data": [{"embedding": [[1.0, 2.0]]}]},
        {"data": [{"embedding": [float("nan"), 1.0]}]},
        {"nothing": True},
        None,
    ],
)
def test_a_malformed_embedding_answer_is_unavailable(monkeypatch, answer):
    monkeypatch.setattr(litellm, "embedding", lambda **_kw: answer)

    with pytest.raises(IntentUnavailable, match="malformed"):
        _detector()._get_embedding("hello")


def test_a_programming_error_in_the_embedding_path_propagates(monkeypatch):
    def broken(**_kw):
        raise AttributeError("'NoneType' object has no attribute 'model'")

    monkeypatch.setattr(litellm, "embedding", broken)

    with pytest.raises(AttributeError):
        _detector()._get_embedding("hello")


def test_a_registry_embedding_outage_is_unavailable(monkeypatch):
    from routellm.routers import embeddings

    monkeypatch.setattr(embeddings, "embed", _down)
    detector = DomainIntentDetector(intent_mappings=[])

    with pytest.raises(IntentUnavailable):
        detector._get_embedding("hello")


def test_a_model_switch_re_embeds_the_examples_instead_of_a_value_error(embedder):
    detector = _trained()
    embedder.width = 6

    assert detector.detect_intent("draft a contract") == "legal"
    widths = {v.shape[0] for vs in detector.intent_embeddings.values() for v in vs}
    assert widths == {6}


def test_widths_that_keep_disagreeing_are_unavailable_not_a_value_error(embedder):
    detector = _trained()
    embedder.odd_width = 6

    with pytest.raises(IntentUnavailable, match="width"):
        detector.detect_intent("ODD draft a contract")


# --- the embedding cache ---------------------------------------------------------------------


def test_a_failed_embedding_is_never_written_to_the_cache(embedder, tmp_path):
    path = tmp_path / "cache" / "embeddings.json"
    detector = _trained(path)

    with pytest.raises(IntentUnavailable):
        detector.add_examples("code", ["FAIL a function"])
    with pytest.raises(IntentUnavailable):
        detector.detect_intent("FAIL a prompt")
    detector.add_examples("code", ["a method"])

    stored = json.loads(path.read_text())
    assert not any(text.startswith("FAIL") for text in stored)
    assert all(np.any(vector) for vector in stored.values())


def test_a_cache_of_another_width_is_ignored_and_rebuilt_with_one_warning(
    embedder, tmp_path, caplog
):
    path = tmp_path / "embeddings.json"
    path.write_text(json.dumps({"a contract": [1.0, 0.0], "a function": [0.0, 1.0]}))

    with caplog.at_level(logging.WARNING):
        detector = _trained(path)
        intent = detector.detect_intent("draft a contract")
        other = detector.detect_intent("write a function")
        detector.add_examples("code", ["a method"])

    assert (intent, other) == ("legal", "code")
    warnings = [r for r in caplog.records if r.name == DETECTOR_LOG]
    assert len(warnings) == 1
    assert "width" in warnings[0].getMessage()
    assert {len(v) for v in detector.embedding_cache.values()} == {embedder.width}
    stored = json.loads(path.read_text())
    assert {len(v) for v in stored.values()} == {embedder.width}


def test_a_cache_mixing_widths_is_ignored_with_one_warning(tmp_path, caplog):
    path = tmp_path / "embeddings.json"
    path.write_text(json.dumps({"a": [1.0, 0.0], "b": [0.0, 1.0, 0.0]}))

    with caplog.at_level(logging.WARNING):
        detector = _detector(path)

    assert detector.embedding_cache == {}
    (record,) = [r for r in caplog.records if r.name == DETECTOR_LOG]
    assert "width" in record.getMessage()


# --- the classifier --------------------------------------------------------------------------


def _selector(**kwargs):
    return IntentModelSelector(
        intent_mappings=[IntentModelMapping(intent="legal", description="contracts")],
        intent_detection_model="some-model",
        intent_tiers={"legal": "legal"},
        **kwargs,
    )


def _answer(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _catch(raiser):
    try:
        raiser()
    except Exception as exc:
        return exc
    raise AssertionError("fake did not raise")


@pytest.mark.parametrize("failure", PROVIDER_FAILURES)
def test_a_classifier_outage_is_unavailable_not_general(monkeypatch, failure):
    calls = []

    def completion(**kw):
        calls.append(kw)
        failure()

    monkeypatch.setattr(litellm, "completion", completion)
    selector = _selector()

    for _ in range(2):
        with pytest.raises(IntentUnavailable) as caught:
            selector.detect_intent("draft a contract")
        assert caught.value.reason == type(_catch(failure)).__name__

    # A failure is not cached: the next request asks again.
    assert len(calls) == 2
    assert selector.intent_cache == {}


@pytest.mark.parametrize(
    "response",
    [
        _answer(None),
        _answer(42),
        SimpleNamespace(choices=[]),
        SimpleNamespace(),
    ],
)
def test_a_malformed_classifier_answer_is_unavailable(monkeypatch, response):
    monkeypatch.setattr(litellm, "completion", lambda **_kw: response)

    with pytest.raises(IntentUnavailable, match="malformed"):
        _selector().detect_intent("draft a contract")


def test_a_real_general_answer_is_still_general(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **_kw: _answer(" General\n"))

    assert _selector().detect_intent("hello") == "general"


def test_an_attribute_error_inside_the_classifier_call_propagates(monkeypatch):
    def broken(**_kw):
        raise AttributeError("'NoneType' object has no attribute 'model'")

    monkeypatch.setattr(litellm, "completion", broken)

    with pytest.raises(AttributeError):
        _selector().detect_intent("draft a contract")


def test_a_key_error_building_the_call_propagates(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **_kw: _answer("legal"))
    selector = _selector()

    def params():
        raise KeyError("api_key")

    selector._completion_params = params

    with pytest.raises(KeyError):
        selector.detect_intent("draft a contract")


@pytest.mark.parametrize("failure", PROVIDER_FAILURES)
def test_a_confidence_outage_is_unavailable(monkeypatch, failure):
    monkeypatch.setattr(litellm, "completion", lambda **_kw: failure())

    with pytest.raises(IntentUnavailable):
        _selector().analyze_intent_confidence("draft a contract")


@pytest.mark.parametrize("content", ["not json", "[1, 2]", None])
def test_a_malformed_confidence_answer_is_unavailable(monkeypatch, content):
    monkeypatch.setattr(litellm, "completion", lambda **_kw: _answer(content))

    with pytest.raises(IntentUnavailable, match="malformed"):
        _selector().analyze_intent_confidence("draft a contract")


def test_a_confidence_programming_error_propagates(monkeypatch):
    def broken(**_kw):
        raise TypeError("unexpected keyword")

    monkeypatch.setattr(litellm, "completion", broken)

    with pytest.raises(TypeError):
        _selector().analyze_intent_confidence("draft a contract")


def test_a_detector_outage_reaches_get_tier(embedder):
    selector = IntentModelSelector(
        intent_mappings=[],
        intent_detector=_trained(),
        intent_tiers={"legal": "legal"},
    )

    with pytest.raises(IntentUnavailable):
        selector.get_tier("FAIL draft a contract")


def test_a_tier_only_selector_does_not_classify_for_a_pair(monkeypatch):
    """With no pair to choose, get_model_pair makes no second call."""
    monkeypatch.setattr(litellm, "completion", _down)

    assert _selector().get_model_pair("draft a contract") is None


# --- the controller --------------------------------------------------------------------------

CONFIG = {
    "endpoints": {
        "cloud_strong": {"model": "gpt-4o"},
        "local_fast": {"model": "ollama_chat/qwen3:8b"},
    },
    "tiers": {
        "legal": {"strong": "cloud_strong", "weak": "local_fast"},
        "default": {
            "router": "hi",
            "threshold": 0.5,
            "strong": "cloud_strong",
            "weak": "local_fast",
        },
    },
}


class _Hi(Router):
    def calculate_strong_win_rate(self, prompt):
        return 0.9


@pytest.fixture
def hi_router(monkeypatch):
    monkeypatch.setitem(routellm.controller.ROUTER_CLS, "hi", lambda **kw: _Hi())


class _Raising:
    """Middleware whose hooks raise `error`."""

    def __init__(self, error, tier=True, pair=False):
        self.error = error
        self.tier = tier
        self.pair = pair

    def get_tier(self, prompt):
        if self.tier:
            raise self.error

    def get_model_pair(self, prompt):
        if self.pair:
            raise self.error


def _controller(middleware):
    return Controller(
        routers=["hi"],
        endpoints=EndpointRegistry.from_config(CONFIG),
        middleware=middleware,
        default_router="hi",
        default_threshold=0.5,
        progress_bar=False,
    )


@pytest.mark.parametrize("hook", ["tier", "pair"])
def test_an_unavailable_intent_routes_by_the_addressed_tier_and_says_so(hi_router, hook):
    middleware = _Raising(
        IntentUnavailable("APIConnectionError"), tier=hook == "tier", pair=hook == "pair"
    )

    picked, path, pair = _controller([middleware])._route("hi", {}, "default", None, None)

    assert picked == "cloud_strong"
    assert [entry["tier"] for entry in path] == ["default"]
    assert path[0]["intent_unavailable"] == "APIConnectionError"
    assert "tier_from" not in path[0]
    assert pair is None


def test_a_selector_outage_end_to_end_routes_by_default(hi_router, monkeypatch):
    monkeypatch.setattr(litellm, "completion", _timeout)

    _picked, path, _ = _controller([_selector()])._route(
        "draft a contract", {}, "default", None, None
    )

    assert [entry["tier"] for entry in path] == ["default"]
    assert path[0]["intent_unavailable"] == "Timeout"


def test_a_working_intent_carries_no_unavailable_mark(hi_router, monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **_kw: _answer("legal"))

    _picked, path, _ = _controller([_selector()])._route(
        "draft a contract", {}, "default", None, None
    )

    assert path[0]["tier"] == "legal"
    assert path[0]["tier_from"] == "intent"
    assert "intent_unavailable" not in path[0]


def test_an_unavailable_intent_on_a_flat_pair_is_recorded(monkeypatch):
    middleware = _Raising(IntentUnavailable("Timeout"), tier=False, pair=True)
    monkeypatch.setitem(routellm.controller.ROUTER_CLS, "random", lambda **kw: _Hi())
    controller = Controller(
        routers=["random"],
        strong_model="gpt-4o",
        weak_model="gpt-4o-mini",
        middleware=[middleware],
        progress_bar=False,
    )

    _picked, path, pair = controller._route("hi", {}, None, "random", 0.5)

    assert path[0]["intent_unavailable"] == "Timeout"
    assert pair == ModelPair(strong="gpt-4o", weak="gpt-4o-mini")


@pytest.mark.parametrize("error", [AttributeError("bug"), KeyError("bug"), TypeError("bug")])
def test_a_programming_error_in_a_middleware_propagates(hi_router, error):
    controller = _controller([_Raising(error)])

    with pytest.raises(type(error)):
        controller._route("hi", {}, "default", None, None)


def test_the_audit_event_carries_intent_unavailable():
    events = []

    class Sink:
        def emit(self, event):
            events.append(event)

        def close(self):
            pass

    class Res:
        _hidden_params: ClassVar[dict] = {
            "routellm_endpoint": "local_fast",
            "routellm_path": [{"tier": "default", "intent_unavailable": "Timeout"}],
        }

    Auditor(Sink(), b"k" * 32, enforce=True).emit(AuditRecord(request_id="r1"), "served", res=Res())

    assert events[0]["routing"]["intent_unavailable"] == "Timeout"
