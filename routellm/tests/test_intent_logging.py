"""Intent middleware failures go to the logger, never to stdout/stderr.

A failing embedding or classification call on the request path raises
`IntentUnavailable`; the message is a log record at warning level that
says the intent is unavailable, names the exception class and carries
neither the prompt nor the error text, which can echo the prompt or
part of a key.
"""

import logging

import litellm
import pytest

from routellm.middleware.domain_intent_detector import DomainIntentDetector
from routellm.middleware.intent_model_selector import IntentModelMapping, IntentModelSelector
from routellm.types import IntentUnavailable

PROMPT = "summarise the confidential merger memo"
SECRET = "sk-should-never-appear"


def _boom(*_args, **_kwargs):
    raise litellm.exceptions.APIConnectionError(
        message=f"upstream said no to {PROMPT!r} with key {SECRET}",
        llm_provider="openai",
        model="m",
    )


def _selector():
    return IntentModelSelector(
        intent_mappings=[IntentModelMapping(intent="legal", description="contracts")],
        intent_detection_model="some-model",
    )


def _records(caplog, name):
    return [r for r in caplog.records if r.name == name]


def _assert_quiet(capsys):
    out, err = capsys.readouterr()
    assert out == ""
    assert err == ""


def _assert_no_leak(caplog, exc=None):
    assert PROMPT not in caplog.text
    assert SECRET not in caplog.text
    if exc is not None:
        assert PROMPT not in str(exc)
        assert SECRET not in str(exc)


def _assert_unavailable(record):
    message = record.getMessage()
    assert record.levelno == logging.WARNING
    assert "unavailable" in message
    assert "APIConnectionError" in message
    assert "general" not in message


def test_a_failing_embedding_logs_a_warning_and_prints_nothing(monkeypatch, caplog, capsys):
    monkeypatch.setattr(litellm, "embedding", _boom)
    detector = DomainIntentDetector(intent_mappings=[], embedding_model="some-embedder")

    with caplog.at_level(logging.WARNING), pytest.raises(IntentUnavailable) as caught:
        detector._get_embedding(PROMPT)

    _assert_quiet(capsys)
    (record,) = _records(caplog, "routellm.middleware.domain_intent_detector")
    _assert_unavailable(record)
    _assert_no_leak(caplog, caught.value)


def test_a_failing_intent_call_logs_a_warning_and_prints_nothing(monkeypatch, caplog, capsys):
    monkeypatch.setattr(litellm, "completion", _boom)

    with caplog.at_level(logging.WARNING), pytest.raises(IntentUnavailable) as caught:
        _selector().detect_intent(PROMPT)

    _assert_quiet(capsys)
    (record,) = _records(caplog, "routellm.middleware.intent_model_selector")
    _assert_unavailable(record)
    _assert_no_leak(caplog, caught.value)


def test_a_failing_confidence_call_logs_a_warning_and_prints_nothing(monkeypatch, caplog, capsys):
    monkeypatch.setattr(litellm, "completion", _boom)

    with caplog.at_level(logging.WARNING), pytest.raises(IntentUnavailable) as caught:
        _selector().analyze_intent_confidence(PROMPT)

    _assert_quiet(capsys)
    (record,) = _records(caplog, "routellm.middleware.intent_model_selector")
    _assert_unavailable(record)
    _assert_no_leak(caplog, caught.value)


@pytest.mark.parametrize(
    "payload",
    ["{not json at all", "[1, 2", "[1, 2]", '{"a": ["x", "y"]}', '{"a": "text"}'],
)
def test_an_unreadable_cache_logs_a_warning_and_prints_nothing(tmp_path, caplog, capsys, payload):
    path = tmp_path / "cache.json"
    path.write_text(payload)

    with caplog.at_level(logging.WARNING):
        detector = DomainIntentDetector(intent_mappings=[], cache_path=str(path))

    assert detector.embedding_cache == {}
    _assert_quiet(capsys)
    (record,) = _records(caplog, "routellm.middleware.domain_intent_detector")
    assert record.levelno == logging.WARNING
