"""The `secrets` recognizer: config, class raising, reporting, redaction parity."""

import asyncio
import json
import logging
import random

import pytest

from routellm.config import ConfigError
from routellm.decision.build import build_decision, check_secret_redaction
from routellm.decision.config import RecognizerSpec
from routellm.decision.recognizers import SecretsRecognizer, build_recognizer
from routellm.policy import parse_policy
from routellm.redact.config import _analyzer, build_redact_transform
from routellm.redact.gate import config_digest
from routellm.redact.harness_secrets import KINDS
from routellm.redact.placeholders import RedactContext, Redactor
from routellm.redact.recognizers import analyze_patterns
from routellm.redact.tokens import TokenStore
from routellm.secret_scan import BUILTIN_NAMES
from routellm.tests.decision_fakes import FakeTransport, make_classifier
from routellm.tests.test_decision_wiring import registry, section

TOKEN = KINDS["github_token"](random.Random("decision"))
ACME = {
    "name": "acme_token",
    "pattern": r"(?<![A-Za-z0-9_])acme_tok_([A-Za-z0-9]{32})(?![A-Za-z0-9_])",
    "group": 1,
}
ACME_BODY = "Zq3RvT8mK2xP9wLc4NbH7yJd5FgS6aE1"


def spec(**over):
    return RecognizerSpec.model_validate(
        {"name": "credentials", "type": "secrets", "class": "private", **over}
    )


def classify(recognizer, text):
    transport = FakeTransport()
    clf, _ = make_classifier(transport, [recognizer])
    return asyncio.run(clf.classify([{"role": "user", "content": text}])), transport


def test_a_secret_raises_the_class_without_the_model_and_reports_name_and_offsets():
    text = f"why does {TOKEN} fail"
    decision, transport = classify(build_recognizer(spec()), text)
    assert (decision.data_class, decision.source) == ("private", "recognizer")
    assert decision.detail == {
        "recognizer": "credentials",
        "pattern": "github_token",
        "start": text.index(TOKEN),
        "end": text.index(TOKEN) + len(TOKEN),
    }
    assert transport.calls == []
    assert TOKEN not in json.dumps(decision.as_dict())


def test_a_custom_matcher_raises_the_class_like_a_builtin():
    rec = build_recognizer(spec(disable=list(BUILTIN_NAMES), matchers=[ACME]))
    decision, _ = classify(rec, f"use acme_tok_{ACME_BODY} for billing")
    assert decision.detail["pattern"] == "acme_token"
    assert decision.data_class == "private"


def test_a_disabled_builtin_leaves_the_class_to_the_model():
    decision, transport = classify(build_recognizer(spec(disable=["github_token"])), TOKEN)
    assert decision.source == "model" and len(transport.calls) == 1


def test_no_log_record_holds_the_secret(caplog):
    caplog.set_level(logging.DEBUG)
    rec = build_recognizer(spec(matchers=[ACME]))
    classify(rec, f"{TOKEN} acme_tok_{ACME_BODY}")
    clf, _ = make_classifier(FakeTransport(ConnectionError("down")), [rec])
    asyncio.run(clf.classify([{"role": "user", "content": f"plain acme_tok_{ACME_BODY[:-1]}"}]))
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert TOKEN not in text and ACME_BODY not in text


@pytest.mark.parametrize(
    "rec, needle",
    [
        ({"matchers": [{**ACME, "pattern": "acme_(["}]}, "'acme_token': bad regular expression"),
        ({"matchers": [{**ACME, "pattern": "acme_.+"}]}, "'acme_token': pattern rejected"),
        ({"matchers": [{**ACME, "name": "jwt"}]}, "'jwt' repeats a built-in"),
        ({"disable": ["nope"]}, "'nope' is not a built-in"),
        ({"type": "regex", "patterns": ["x"], "disable": ["jwt"]}, "belong to type secrets"),
    ],
)
def test_bad_secrets_config_is_a_load_error(rec, needle):
    recognizers = [{"name": "credentials", "type": "secrets", "class": "private", **rec}]
    with pytest.raises(ValueError) as info:
        build_decision({"decision": section(recognizers=recognizers)}, registry())
    assert needle in str(info.value) and "credentials" in str(info.value)


# -- redaction ------------------------------------------------------------------------


def test_the_redact_analyzer_reports_secrets_and_the_redactor_swaps_them(tmp_path):
    text = f"token {TOKEN} and acme_tok_{ACME_BODY}"
    spans = [s.to_dict() for s in analyze_patterns(text, "en")]
    assert [text[s["start"] : s["end"]] for s in spans if s["category"] == "secret"] == [TOKEN]
    analyze = _analyzer({"engine": "patterns", "secrets": {"matchers": [ACME]}}, ("en",))
    redactor = Redactor(TokenStore(str(tmp_path / "t.db")), analyze=analyze)
    ctx = RedactContext(principal="p", request_id="r1", language="en")
    out, mapping = redactor.redact(text, ctx)
    assert out == "token [[SECRET_1]] and acme_tok_[[SECRET_2]]"
    assert redactor.restore(out, mapping, ctx) == text


def test_redact_secrets_is_validated_at_startup(tmp_path):
    raw = {"engine": "patterns", "store": {"path": str(tmp_path / "t.db")}}
    with pytest.raises(
        ConfigError, match=r"redact\.secrets\.matchers: secret matcher 'acme_token'"
    ):
        build_redact_transform({**raw, "secrets": {"matchers": [{**ACME, "pattern": "("}]}}, None)
    with pytest.raises(ConfigError, match="unknown key"):
        build_redact_transform({**raw, "secrets": {"enable": []}}, None)


def test_the_harness_digest_follows_the_secret_matchers():
    base = config_digest({"engine": "patterns"})
    assert config_digest({"engine": "patterns", "secrets": {}}) == base
    assert config_digest({"engine": "patterns", "secrets": {"disable": ["jwt"]}}) != base
    assert config_digest({"engine": "patterns", "secrets": {"matchers": [ACME]}}) != base


POLICY = {
    "classes": {
        "general": {"treatment": "raw", "reach": ["local", "cloud"], "tiers": ["default"]},
        "internal": {"treatment": "redact", "reach": ["local", "cloud"], "tiers": ["default"]},
        "private": {"treatment": "block", "reach": ["local"], "tiers": ["default"]},
    }
}


class _Clf:
    def __init__(self, *recs):
        self.recognizers = list(recs)


def test_a_redact_class_raised_by_a_matcher_the_redactor_lacks_is_refused():
    policy = parse_policy(POLICY, "p")
    rec = SecretsRecognizer(
        "credentials", "internal", build_recognizer(spec(matchers=[ACME])).scanner
    )
    with pytest.raises(ValueError, match="does not redact acme_token"):
        check_secret_redaction(_Clf(rec), policy, {"engine": "patterns"})
    check_secret_redaction(
        _Clf(rec), policy, {"engine": "patterns", "secrets": {"matchers": [ACME]}}
    )
    with pytest.raises(ValueError, match="does not redact jwt"):
        check_secret_redaction(
            _Clf(rec), policy, {"secrets": {"disable": ["jwt"], "matchers": [ACME]}}
        )
    # A block class is never redacted: nothing to match.
    blocked = build_recognizer(spec(matchers=[ACME]))
    check_secret_redaction(_Clf(blocked), policy, {"engine": "patterns"})


# -- the decision path on the redact corpus ---------------------------------------------


def test_the_decision_path_finds_every_corpus_secret_and_flags_one_known_negative():
    """The shipped corpus through the decision step, recognizers only.

    The redact harness measures the scanner on each document's text; this
    runs the same documents as chat messages through `DecisionClassifier`
    (message windowing, the `secrets` recognizer, the class it raises).
    One negative is raised, as measured: a Helm `existingSecret:` naming a
    secret, which no rule tells from `password:` holding a passphrase.
    """
    from routellm.decision.eval import NO_HIT, run_eval
    from routellm.redact.harness import load_corpus

    docs = load_corpus()
    secret = {d.id for d in docs if any(s["category"] == "secret" for s in d.spans)}
    rows = [
        {"text": d.text, "data_class": "private" if d.id in secret else "general"} for d in docs
    ]
    recognizer = build_recognizer(spec())
    clf, transport = make_classifier(FakeTransport(), [recognizer])
    report = asyncio.run(run_eval(clf, rows, use_model=False))
    assert transport.calls == []
    private = report["per_class"]["private"]
    assert private["support"] == 56 and private["recall"] == 1.0
    assert report["confusion"]["general"] == {NO_HIT: len(docs) - 57, "private": 1}
    assert round(private["precision"], 3) == 0.982
    flagged = [d.id for d in docs if d.id not in secret and recognizer.scanner.scan(d.text)]
    assert flagged == ["negatives-secret-meta-12"]
