"""Intent middleware failures go to the logger, never to stdout/stderr.

A failing embedding or classification call on the request path falls
back (zero vector, "general") as before; the message is a log record at
warning level that names the exception class and carries neither the
prompt nor the error text, which can echo the prompt or part of a key.
"""

import logging
import sys

import numpy as np
import pytest

from routellm.middleware import intent_model_selector as ims
from routellm.middleware.domain_intent_detector import DomainIntentDetector
from routellm.middleware.intent_model_selector import IntentModelMapping, IntentModelSelector

PROMPT = "summarise the confidential merger memo"
SECRET = "sk-should-never-appear"


class UpstreamDown(RuntimeError):
    pass


def _boom(*_args, **_kwargs):
    raise UpstreamDown(f"upstream said no to {PROMPT!r} with key {SECRET}")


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


def _assert_no_leak(caplog):
    assert PROMPT not in caplog.text
    assert SECRET not in caplog.text


def test_a_failing_embedding_logs_a_warning_and_prints_nothing(monkeypatch, caplog, capsys):
    import litellm

    monkeypatch.setattr(litellm, "embedding", _boom)
    detector = DomainIntentDetector(intent_mappings=[], embedding_model="some-embedder")

    with caplog.at_level(logging.WARNING):
        vector = detector._get_embedding(PROMPT)

    assert not np.any(vector)
    _assert_quiet(capsys)
    (record,) = _records(caplog, "routellm.middleware.domain_intent_detector")
    assert record.levelno == logging.WARNING
    assert "UpstreamDown" in record.getMessage()
    _assert_no_leak(caplog)


def test_a_failing_intent_call_logs_a_warning_and_prints_nothing(monkeypatch, caplog, capsys):
    import litellm

    monkeypatch.setattr(litellm, "completion", _boom)

    with caplog.at_level(logging.WARNING):
        intent = _selector().detect_intent(PROMPT)

    assert intent == "general"
    _assert_quiet(capsys)
    (record,) = _records(caplog, "routellm.middleware.intent_model_selector")
    assert record.levelno == logging.WARNING
    assert "UpstreamDown" in record.getMessage()
    _assert_no_leak(caplog)


def test_a_failing_confidence_call_logs_a_warning_and_prints_nothing(monkeypatch, caplog, capsys):
    import litellm

    monkeypatch.setattr(litellm, "completion", _boom)

    with caplog.at_level(logging.WARNING):
        result = _selector().analyze_intent_confidence(PROMPT)

    assert result["best_match"] == "general"
    _assert_quiet(capsys)
    (record,) = _records(caplog, "routellm.middleware.intent_model_selector")
    assert record.levelno == logging.WARNING
    assert "UpstreamDown" in record.getMessage()
    _assert_no_leak(caplog)


def test_missing_litellm_is_logged_once_not_printed_per_call(monkeypatch, caplog, capsys):
    # A None entry in sys.modules makes `from litellm import ...` raise
    # ImportError.
    monkeypatch.setitem(sys.modules, "litellm", None)
    monkeypatch.setattr(ims, "_litellm_missing_logged", False, raising=False)
    selector = _selector()

    with caplog.at_level(logging.WARNING):
        assert selector.detect_intent(PROMPT) == "general"
        assert selector.detect_intent(PROMPT + " again") == "general"
        assert selector.analyze_intent_confidence(PROMPT)["error"] == "litellm not installed"

    _assert_quiet(capsys)
    hints = [
        r
        for r in _records(caplog, "routellm.middleware.intent_model_selector")
        if r.levelno == logging.ERROR
    ]
    assert len(hints) == 1
    assert "litellm is not installed" in hints[0].getMessage()
    _assert_no_leak(caplog)


@pytest.mark.parametrize("payload", ["{not json at all", "[1, 2"])
def test_an_unreadable_cache_logs_a_warning_and_prints_nothing(tmp_path, caplog, capsys, payload):
    path = tmp_path / "cache.json"
    path.write_text(payload)

    with caplog.at_level(logging.WARNING):
        detector = DomainIntentDetector(intent_mappings=[], cache_path=str(path))

    assert detector.embedding_cache == {}
    _assert_quiet(capsys)
    (record,) = _records(caplog, "routellm.middleware.domain_intent_detector")
    assert record.levelno == logging.WARNING
