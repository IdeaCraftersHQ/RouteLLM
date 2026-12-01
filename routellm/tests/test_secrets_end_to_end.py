"""Custom secret matchers from a config file, on real requests through the server.

One server subprocess (the redact harness world: policy, auth, audit,
cache, traces, a recording provider on loopback) gains a decision step
with two `secrets` recognizers read from its config file:

- `held_tokens` (class `held`, treatment block, local only): only the
  custom `vault_token` matcher;
- `credentials` (class `pii`, treatment redact): the built-ins less
  `github_token`, plus the custom `acme_token`. `redact.secrets` names
  the same, so the redactor swaps what the recognizer found.

The decision model answers `open` (raw) to anything no recognizer settles.
"""

import json
import random

import pytest

from routellm.redact.harness_checks import read_artifact
from routellm.redact.harness_secrets import KINDS
from routellm.redact.harness_world import run_world
from routellm.secret_scan import BUILTIN_NAMES

pytestmark = pytest.mark.slow

_RNG = random.Random("end-to-end")
ACME_BODY = "".join(
    _RNG.choice("ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789") for _ in range(32)
)
VAULT = "vlt." + "".join(_RNG.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(48))
GITHUB = KINDS["github_token"](_RNG)

ACME = {
    "name": "acme_token",
    "pattern": r"(?<![A-Za-z0-9_])acme_tok_([A-Za-z0-9]{32})(?![A-Za-z0-9_])",
    "group": 1,
    "min_entropy": 3.0,
}
VAULT_MATCHER = {
    "name": "vault_token",
    "pattern": r"(?<![A-Za-z0-9.])vlt\.[a-z0-9]{40,64}(?![A-Za-z0-9])",
}
SECRETS = {"disable": ["github_token"], "matchers": [ACME]}


def _adjust(config, work):
    policy = json.loads((work / "policy.json").read_text())
    policy["classes"]["held"] = {"treatment": "block", "reach": ["local"], "tiers": ["on_host"]}
    policy["principals"]["harness"]["classes"].append("held")
    (work / "policy.json").write_text(json.dumps(policy))
    config["endpoints"]["host_model"] = {
        "model": "openai/on-host",
        "api_base": "http://127.0.0.1:9/v1",
        "api_key_env": "FAKE_KEY",
        "tags": ["local", "jur:ca"],
    }
    config["tiers"]["on_host"] = {
        "router": "random",
        "threshold": 0.0,
        "strong": "host_model",
        "weak": "host_model",
    }
    config["endpoints"]["decider"] = {
        "model": "openai/decider",
        "api_base": "http://127.0.0.1:9/v1",
        "api_key_env": "FAKE_KEY",
        "tags": ["local", "jur:ca"],
        "extra": {
            "mock_response": json.dumps({"data_class": "open", "confidence": 0.9}),
            "max_retries": 0,
        },
    }
    config["decision"] = {
        "endpoint": "decider",
        "data_classes": {"open": "nothing sensitive", "pii": "credentials", "held": "vault"},
        "timeout_ms": 5000,
        "recognizers": [
            {
                "name": "held_tokens",
                "type": "secrets",
                "class": "held",
                "disable": list(BUILTIN_NAMES),
                "matchers": [VAULT_MATCHER],
            },
            {"name": "credentials", "type": "secrets", "class": "pii", **SECRETS},
        ],
    }


def _user(text):
    return [{"role": "user", "content": text}]


PLAN = {
    "redacted": {"class": "open", "messages": _user(f"Deploy with acme_tok_{ACME_BODY} today")},
    "blocked": {"class": "open", "messages": _user(f"Unseal with {VAULT} please")},
    "disabled": {"class": "open", "messages": _user(f"My token is {GITHUB}")},
    "control": {"class": "open", "messages": _user("Summarise the release notes")},
}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    redact = {"engine": "patterns", "secrets": SECRETS}
    return run_world(redact, PLAN, tmp_path_factory.mktemp("secrets-world"), adjust=_adjust)


def test_a_custom_matcher_in_a_redact_class_goes_out_redacted_and_comes_back(world):
    sent = "\n".join(world["scenarios"]["redacted"])
    assert sent and ACME_BODY not in sent
    assert "acme_tok_[[SECRET_1]]" in sent
    reply = world["replies"]["redacted"]
    assert reply == {"status": 200, "text": f"echo: Deploy with acme_tok_{ACME_BODY} today"}


def test_a_custom_matcher_in_a_block_class_is_refused_before_any_call(world):
    assert world["scenarios"]["blocked"] == []
    assert world["replies"]["blocked"]["status"] == 403


def test_a_disabled_builtin_no_longer_raises_the_class(world):
    # The model says `open` (raw), so the token goes out as written.
    assert GITHUB in "\n".join(world["scenarios"]["disabled"])
    assert world["replies"]["control"]["status"] == 200


def test_no_log_trace_cache_or_audit_holds_a_matched_secret(world):
    files = world["files"]
    artifacts = {
        "logs": "\n".join([read_artifact(files["logs"]), world["stdout"], world["stderr"]]),
        "traces": read_artifact(files["traces"]),
        "cache": read_artifact(files["cache"]),
        "audit": read_artifact(files["audit"]),
    }
    for name, text in artifacts.items():
        assert ACME_BODY not in text, name
        assert VAULT not in text, name
    # The match is reported by name, never by value.
    assert "acme_token" in artifacts["logs"] + artifacts["traces"] + artifacts["audit"]
