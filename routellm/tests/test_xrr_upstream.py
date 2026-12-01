"""The cassette harness itself (xrr_upstream.py): skip rules, modes, misses.

Everything but the last test runs without the xrr binary.
"""

import json
import urllib.error
import urllib.request

import pytest

from routellm.tests import optional
from routellm.tests import xrr_upstream as xu
from routellm.tests.cassette_world import MODEL


@pytest.fixture
def no_xrr(monkeypatch, tmp_path):
    monkeypatch.delenv(xu.ENV_BIN, raising=False)
    monkeypatch.delenv(optional.ENV, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    xu._probe.cache_clear()
    yield
    xu._probe.cache_clear()


def test_a_missing_binary_skips_and_says_how_to_install(no_xrr, monkeypatch):
    monkeypatch.delenv(xu.ENV_REQUIRE, raising=False)
    with pytest.raises(pytest.skip.Exception) as caught:
        xu.require_xrr()
    assert "xrr not found" in str(caught.value) and "DEVELOPING.md" in str(caught.value)


def test_a_missing_binary_fails_when_required(no_xrr, monkeypatch):
    monkeypatch.setenv(xu.ENV_REQUIRE, "1")
    # Catch a skip too: one escaping here would report this test skipped, not failed.
    with pytest.raises((pytest.fail.Exception, pytest.skip.Exception)) as caught:
        xu.require_xrr()
    assert caught.type is pytest.fail.Exception
    assert xu.ENV_REQUIRE in str(caught.value)


def test_a_missing_binary_fails_a_recording_run(no_xrr, monkeypatch):
    monkeypatch.delenv(xu.ENV_REQUIRE, raising=False)
    with pytest.raises(pytest.fail.Exception):
        xu.require_xrr(xu.RECORD)


def test_a_binary_without_http_serve_is_unusable(no_xrr, monkeypatch, tmp_path):
    old = tmp_path / "xrr"
    old.write_text("#!/bin/sh\necho 'usage: xrr run ...' >&2\nexit 2\n")
    old.chmod(0o755)
    monkeypatch.setenv(xu.ENV_BIN, str(old))
    binary, reason = xu.find_xrr()
    assert binary is None and "no `http serve`" in reason


def test_a_non_executable_xrr_bin_is_named(no_xrr, monkeypatch, tmp_path):
    monkeypatch.setenv(xu.ENV_BIN, str(tmp_path / "nope"))
    binary, reason = xu.find_xrr()
    assert binary is None and xu.ENV_BIN in reason


def test_replay_is_the_default(monkeypatch):
    monkeypatch.delenv(xu.ENV_MODE, raising=False)
    monkeypatch.delenv(xu.ENV_UPSTREAM, raising=False)
    assert xu.settings() == xu.Settings(xu.REPLAY, None)


def test_recording_refuses_to_start_without_an_explicit_upstream(monkeypatch):
    monkeypatch.setenv(xu.ENV_MODE, xu.RECORD)
    monkeypatch.delenv(xu.ENV_UPSTREAM, raising=False)
    monkeypatch.delenv("CI", raising=False)
    with pytest.raises(pytest.fail.Exception) as caught:
        xu.settings()
    assert xu.ENV_UPSTREAM in str(caught.value)


def test_ci_never_records(monkeypatch):
    monkeypatch.setenv(xu.ENV_MODE, xu.RECORD)
    monkeypatch.setenv(xu.ENV_UPSTREAM, "http://127.0.0.1:9")
    monkeypatch.setenv("CI", "true")
    with pytest.raises(pytest.fail.Exception) as caught:
        xu.settings()
    assert "CI only replays" in str(caught.value)


def test_an_unknown_mode_is_refused(monkeypatch):
    monkeypatch.setenv(xu.ENV_MODE, "passthrough")
    with pytest.raises(pytest.fail.Exception):
        xu.settings()


def test_cassettes_live_per_suite_and_test():
    path = xu.cassette_dir("test_s", "test_x[a b/c]")
    assert path == xu.CASSETTES / "test_s" / "test_x-a-b-c"


def test_scrubbed_show_answer_keeps_only_what_litellm_reads():
    body = {
        "modelfile": "FROM /some/local/path/blobs/sha256-x",
        "license": "...",
        "template": "{{ tools }}",
        "capabilities": ["tools"],
        "details": {"family": "f"},
        "model_info": {"f.context_length": 8, "general.basename": "b"},
        "modified_at": "2026-01-01T00:00:00Z",
    }
    assert xu.SCRUB_ANSWERS["/api/show"](body) == {
        "template": "{{ tools }}",
        "capabilities": ["tools"],
        "details": {"family": "f"},
        "model_info": {"f.context_length": 8},
    }


def test_a_miss_fails_the_test_with_the_nearest_recorded_request(tmp_path):
    """Replay of a committed cassette, asked something it never recorded."""
    binary = xu.require_xrr()
    recorded = xu.cassette_dir(
        "test_cassette_usage", "test_cost_and_tokens_are_computed_from_the_real_usage"
    )
    proxy = xu.XrrUpstream(binary, recorded, tmp_path, xu.Settings(xu.REPLAY, None)).start()
    body = {"model": MODEL, "messages": [{"role": "user", "content": "never recorded"}]}
    request = urllib.request.Request(
        proxy.url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as answered:
        urllib.request.urlopen(request, timeout=30)
    assert answered.value.code == 424

    with pytest.raises(pytest.fail.Exception) as caught:
        proxy.check()
    message = str(caught.value)
    assert "miss: POST /v1/chat/completions route chat" in message
    assert "nearest recorded" in message and "Reply with the single word: ready." in message
    with pytest.raises(pytest.fail.Exception):
        proxy.close()
