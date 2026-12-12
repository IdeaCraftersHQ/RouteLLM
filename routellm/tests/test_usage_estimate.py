"""Usage estimation when an upstream reports none: `access.on_missing_usage`.

Pure functions and an in-memory ledger; no upstream is called and no
network is reachable. Server behaviour is in `test_usage_estimate_server.py`.
"""

import logging
import socket
from types import SimpleNamespace

import pytest

from routellm import cost, usage_estimate
from routellm.access import build_access
from routellm.config import ConfigError
from routellm.endpoints import EndpointRegistry
from routellm.quota_store import QuotaStore
from routellm.usage_estimate import UsageEstimation, UsageEstimatorSpec

TIER_PATH = [{"tier": "default"}]
PRICES = {"a": {"price": {"input": 1.0, "output": 2.0}}}  # USD per 1M tokens
HELLO = "hello world"  # 2 tokens (o200k_base and cl100k_base), 11 chars
JAPANESE = "日本語のテキストです"  # 7 tokens o200k_base, 9 cl100k_base, 10 chars


def _registry(extra=None):
    endpoints = {
        "a": {"model": "openai/m-a", "price": {"input": 1.0, "output": 2.0}},
        "b": {"model": "openai/m-b", "price": {"input": 1.0, "output": 2.0}},
        "free": {"model": "openai/m-free", "free": True},
        "bare": {"model": "openai/m-bare"},
    }
    for name, more in (extra or {}).items():
        endpoints[name] = {**endpoints[name], **more}
    return EndpointRegistry.from_config(
        {
            "endpoints": endpoints,
            "tiers": {"default": {"router": "random", "strong": "a", "weak": "b"}},
        }
    )


def _host(policy="estimate", default=None, extra=None, resolve=None):
    endpoints = _registry(extra)
    host = SimpleNamespace(endpoints=endpoints, _catalog_records={}, default_model_pair=None)
    host.usage_estimation = UsageEstimation.build(
        policy, default or UsageEstimatorSpec(), endpoints, resolve=resolve
    )
    return host


def _res(endpoint, usage=None, text=HELLO, cached=False):
    return SimpleNamespace(
        usage=usage,
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        _hidden_params={
            "routellm_endpoint": endpoint,
            "routellm_path": TIER_PATH,
            "routellm_cached": cached,
        },
    )


def _charge(host, endpoint, usage=None, input_text="Say hi to the world", text=HELLO):
    ledger = cost.Ledger()
    fields = cost.charge_response(
        host, _res(endpoint, usage, text), "p", ledger=ledger, input_text=input_text
    )
    return fields, ledger.snapshot()[("p", endpoint)]


def _usd(tokens_in, tokens_out):
    return (tokens_in * 1.0 + tokens_out * 2.0) / 1e6


# --- on_missing_usage -------------------------------------------------------------------------


def test_estimate_charges_the_price_times_the_estimated_tokens_and_flags_the_entry():
    fields, entry = _charge(_host("estimate"), "a")
    # "Say hi to the world" is 5 tokens and "hello world" 2, both under o200k_base.
    assert fields["cost_usd"] == pytest.approx(_usd(5, 2))
    assert (entry.tokens_in, entry.tokens_out) == (5, 2)
    assert entry.unpriced == 0 and entry.estimated == 1
    assert entry.cost_usd == pytest.approx(_usd(5, 2))
    assert entry.estimators == ("tiktoken",)


def test_the_default_estimator_is_tiktoken_o200k_base():
    assert UsageEstimatorSpec().type == "tiktoken"
    assert UsageEstimatorSpec().encoding is None  # o200k_base unless the config names one
    _, entry = _charge(_host(), "a", text=JAPANESE)
    assert entry.tokens_out == 7  # chars would say 3
    assert entry.estimators == ("tiktoken",)


def test_reported_usage_is_never_estimated():
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50)
    fields, entry = _charge(_host("estimate"), "a", usage)
    assert fields["cost_usd"] == pytest.approx(_usd(100, 50))
    assert entry.estimated == 0 and entry.estimators == ()


def test_partial_usage_estimates_only_the_missing_side():
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=None)
    fields, entry = _charge(_host("estimate"), "a", usage)
    assert (entry.tokens_in, entry.tokens_out) == (100, 2)
    assert fields["cost_usd"] == pytest.approx(_usd(100, 2))
    assert entry.estimated == 1


def test_block_keeps_the_lockout_record_unpriced_and_unestimated():
    fields, entry = _charge(_host("block"), "a")
    assert fields["cost_usd"] is None
    assert entry.unpriced == 1 and entry.estimated == 0 and entry.cost_usd == 0.0


def test_allow_records_the_request_with_no_charge_and_no_unpriced_mark():
    fields, entry = _charge(_host("allow"), "a")
    assert fields["cost_usd"] == 0.0
    assert entry.requests == 1 and entry.unpriced == 0 and entry.estimated == 0
    assert entry.cost_usd == 0.0


@pytest.mark.parametrize("policy", ["estimate", "block", "allow"])
def test_a_free_endpoint_is_always_zero_and_never_triggers_anything(policy):
    fields, entry = _charge(_host(policy), "free")
    assert fields["cost_usd"] == 0.0
    assert entry.unpriced == 0 and entry.estimated == 0


@pytest.mark.parametrize("policy", ["estimate", "block", "allow"])
def test_an_endpoint_with_no_price_stays_unpriced(policy):
    fields, entry = _charge(_host(policy), "bare")
    assert fields["cost_usd"] is None
    assert entry.unpriced == 1 and entry.estimated == 0


def test_stream_estimate_uses_the_accumulated_text_and_the_request_input():
    host = _host("estimate")
    ledger = cost.Ledger()
    seen = []
    done = cost.stream_charger(
        host,
        SimpleNamespace(_hidden_params={"routellm_endpoint": "a", "routellm_path": TIER_PATH}),
        "p",
        lambda *a, **k: seen.append(k),
        ledger=ledger,
        input_text="Say hi to the world",
    )
    done("served", None, None, None, output_text=HELLO)
    entry = ledger.snapshot()[("p", "a")]
    assert (entry.tokens_in, entry.tokens_out, entry.estimated) == (5, 2, 1)
    assert seen[0]["cost_usd"] == pytest.approx(_usd(5, 2))


def test_a_stream_that_failed_before_any_text_is_not_estimated():
    host = _host("estimate")
    ledger = cost.Ledger()
    res = SimpleNamespace(_hidden_params={"routellm_endpoint": "a", "routellm_path": TIER_PATH})
    cost.stream_charger(host, res, "p", None, ledger=ledger, input_text="hi")(
        "failed", "stream_error", None, None, output_text=""
    )
    entry = ledger.snapshot()[("p", "a")]
    assert entry.estimated == 0 and entry.unpriced == 1


def test_media_without_text_output_prices_the_input_only():
    host = _host("estimate")
    settled = host.usage_estimation.settle(
        host, "a", None, None, input_text=HELLO, output_text=None
    )
    assert (settled.tokens_in, settled.tokens_out) == (2, 0)
    assert settled.cost_usd == pytest.approx(_usd(2, 0))
    assert settled.estimator == "tiktoken"


# --- estimators -------------------------------------------------------------------------------


def test_chars_is_length_over_four_rounded_up():
    assert usage_estimate.CharsEstimator().count("a" * 9) == 3
    assert usage_estimate.CharsEstimator().count("") == 0
    _, entry = _charge(_host(default=UsageEstimatorSpec(type="chars")), "a")
    assert (entry.tokens_in, entry.tokens_out) == (5, 3)  # ceil(19/4), ceil(11/4)
    assert entry.estimators == ("chars",)


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [("o200k_base", 7), ("cl100k_base", 9), (None, 7)],
)
def test_tiktoken_counts_known_strings(encoding, expected):
    spec = UsageEstimatorSpec(type="tiktoken", encoding=encoding)
    estimator = usage_estimate.build_estimator(spec)
    assert estimator.count(JAPANESE) == expected
    assert estimator.count(HELLO) == 2
    assert estimator.count("tiktoken is great!") == 6


def test_tiktoken_loads_with_no_network_and_no_cache(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the estimator reached for the network")

    empty = tmp_path / "empty-cache"
    empty.mkdir()
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(empty))
    monkeypatch.setenv("DATA_GYM_CACHE_DIR", str(empty))
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr("tiktoken.load.read_file", refuse)
    monkeypatch.setattr(usage_estimate, "_ENCODINGS", {})  # a cold start
    for encoding, expected in (("o200k_base", 7), ("cl100k_base", 9)):
        spec = UsageEstimatorSpec(type="tiktoken", encoding=encoding)
        assert usage_estimate.build_estimator(spec).count(JAPANESE) == expected
    assert list(empty.iterdir()) == []  # nothing was cached, nothing downloaded


def test_the_vendored_encodings_match_their_published_hash():
    import hashlib

    for name, digest in usage_estimate.VENDORED_ENCODINGS.items():
        data = (usage_estimate.DATA_DIR / f"{name}.tiktoken").read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest


def test_an_encoding_that_is_not_vendored_stops_startup():
    with pytest.raises(ConfigError, match=r"r50k_base.*o200k_base"):
        usage_estimate.build_estimator(UsageEstimatorSpec(type="tiktoken", encoding="r50k_base"))


def _tokenizer_json(path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"hello": 0, "world": 1, "[UNK]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path))
    return path


def test_hf_counts_with_a_local_tokenizer_json(tmp_path):
    path = _tokenizer_json(tmp_path / "tokenizer.json")
    spec = UsageEstimatorSpec(type="hf", tokenizer=str(path))
    estimator = usage_estimate.build_estimator(spec)
    assert estimator.count("hello world hello") == 3
    assert estimator.count("") == 0
    host = _host(default=spec)
    _, entry = _charge(host, "a")
    assert entry.estimators == ("hf",) and entry.tokens_out == 2


def test_hf_refuses_startup_when_the_tokenizer_file_is_missing(tmp_path):
    spec = UsageEstimatorSpec(type="hf", tokenizer=str(tmp_path / "nope.json"))
    with pytest.raises(ConfigError, match=r"nope.json"):
        usage_estimate.build_estimator(spec)
    with pytest.raises(ConfigError, match=r"nope.json"):
        UsageEstimation.build("estimate", spec, _registry())


def test_hf_tokenizer_path_resolves_against_the_config_layer(tmp_path):
    _tokenizer_json(tmp_path / "tokenizer.json")
    spec = UsageEstimatorSpec(type="hf", tokenizer="tokenizer.json")
    seen = []

    def resolve(key, value):
        seen.append((key, value))
        return tmp_path / value

    assert usage_estimate.build_estimator(spec, resolve).count("hello") == 1
    assert seen == [("usage_estimator.tokenizer", "tokenizer.json")]


class _FakeAnthropic:
    """A loopback `count_tokens` endpoint: records each call, answers `reply` or `status`."""

    def __init__(self, reply=77, status=200, delay=0.0):
        import json
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.calls, outer = [], self
        self.reply, self.status, self.delay = reply, status, delay

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.calls.append((self.path, dict(self.headers), body))
                time.sleep(outer.delay)
                data = json.dumps({"input_tokens": outer.reply}).encode()
                self.send_response(outer.status)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def anthropic(monkeypatch):
    monkeypatch.setenv("FAKE_ANTHROPIC_KEY", "sk-ant-fake")
    fake = _FakeAnthropic()
    yield fake
    fake.close()


def _anthropic_host(fake, **spec):
    endpoints = EndpointRegistry.from_config(
        {
            "endpoints": {
                "a": {
                    "model": "anthropic/claude-test",
                    "api_base": fake.base,
                    "api_key_env": "FAKE_ANTHROPIC_KEY",
                    "price": {"input": 1.0, "output": 2.0},
                }
            },
            "tiers": {"default": {"router": "random", "strong": "a", "weak": "a"}},
        }
    )
    host = SimpleNamespace(endpoints=endpoints, _catalog_records={}, default_model_pair=None)
    host.usage_estimation = UsageEstimation.build(
        "estimate", UsageEstimatorSpec(type="provider_api", **spec), endpoints
    )
    return host


def test_provider_api_uses_the_exact_count_the_provider_returns(anthropic):
    anthropic.reply = 77
    _, entry = _charge(_anthropic_host(anthropic), "a")
    assert entry.tokens_in == 77  # not the 5 tiktoken would say
    assert entry.tokens_out == 2  # the answer is counted locally
    assert entry.estimators == ("provider_api", "tiktoken")
    (path, _headers, body) = anthropic.calls[0]
    assert path == "/v1/messages/count_tokens"
    assert body["model"] == "claude-test"
    assert body["messages"] == [{"role": "user", "content": "Say hi to the world"}]


def test_provider_api_sends_the_endpoints_own_credential(anthropic):
    _charge(_anthropic_host(anthropic), "a")
    headers = {k.lower(): v for k, v in anthropic.calls[0][1].items()}
    assert headers["x-api-key"] == "sk-ant-fake"
    assert headers["anthropic-version"] == "2023-06-01"


@pytest.mark.parametrize("status", [500, 429])
def test_provider_api_falls_back_to_the_local_count_on_an_error(anthropic, caplog, status):
    anthropic.status = status
    host = _anthropic_host(anthropic)
    with caplog.at_level(logging.WARNING, logger="routellm.usage_estimate"):
        _, first = _charge(host, "a")
        _, second = _charge(host, "a")
    assert first.tokens_in == 5 and first.estimators == ("tiktoken",)
    assert second.tokens_in == 5
    assert len([r for r in caplog.records if "provider_api" in r.getMessage()]) == 1


def test_provider_api_falls_back_when_the_call_times_out(anthropic):
    anthropic.delay = 1.0
    _, entry = _charge(_anthropic_host(anthropic, timeout_ms=100), "a")
    assert entry.tokens_in == 5 and entry.estimators == ("tiktoken",)


def test_provider_api_falls_back_when_the_credential_is_unset(anthropic, monkeypatch):
    host = _anthropic_host(anthropic)
    monkeypatch.delenv("FAKE_ANTHROPIC_KEY")
    _, entry = _charge(host, "a")
    assert entry.tokens_in == 5 and anthropic.calls == []


def test_provider_api_refuses_startup_for_another_provider(anthropic):
    spec = UsageEstimatorSpec(type="provider_api")
    endpoints = _registry({"b": {"usage_estimator": {"type": "provider_api"}}})
    with pytest.raises(ConfigError, match=r"anthropic.*'b'.*'openai'"):
        UsageEstimation.build("estimate", spec, endpoints)


def test_provider_api_as_the_default_counts_only_for_anthropic_endpoints(anthropic):
    host = _anthropic_host(anthropic)
    assert host.usage_estimation.policy == "estimate"  # builds with the other-provider rule
    spec = UsageEstimatorSpec(type="provider_api")
    UsageEstimation.build("estimate", spec, _registry())  # openai endpoints count locally


def test_a_tokenizer_that_raises_falls_back_to_chars_and_logs_once(monkeypatch, caplog):
    def boom(self, text):
        raise RuntimeError("tokenizer broke")

    monkeypatch.setattr(usage_estimate.TiktokenEstimator, "count", boom)
    host = _host()
    with caplog.at_level(logging.WARNING, logger="routellm.usage_estimate"):
        _, first = _charge(host, "a")
        _, second = cost.Ledger(), _charge(host, "a")[1]
    assert (first.tokens_in, first.tokens_out) == (5, 3)  # chars: ceil(19/4), ceil(11/4)
    assert first.estimators == ("chars",)
    assert second.estimators == ("chars",)
    warned = [r for r in caplog.records if "tokenizer broke" in r.getMessage()]
    assert len(warned) == 1


def test_an_endpoint_can_override_the_default_estimator():
    host = _host(extra={"b": {"usage_estimator": {"type": "chars"}}})
    _, on_default = _charge(host, "a", text=JAPANESE)
    _, overridden = _charge(host, "b", text=JAPANESE)
    assert on_default.tokens_out == 7 and on_default.estimators == ("tiktoken",)
    assert overridden.tokens_out == 3 and overridden.estimators == ("chars",)


def test_an_endpoint_override_may_be_a_bare_type_name():
    endpoints = _registry({"b": {"usage_estimator": "chars"}})
    assert endpoints.get("b").usage_estimator == UsageEstimatorSpec(type="chars")
    assert endpoints.get("a").usage_estimator is None


# --- config -----------------------------------------------------------------------------------


def test_access_defaults_to_estimate_with_the_default_estimator():
    cfg = build_access({"access": {"default": {"budget": {"usd": 1}}}}).config
    assert cfg.on_missing_usage == "estimate"
    assert cfg.usage_estimator == UsageEstimatorSpec()


def test_access_takes_on_missing_usage_and_a_global_estimator():
    cfg = build_access(
        {
            "access": {
                "on_missing_usage": "block",
                "usage_estimator": {"type": "tiktoken", "encoding": "cl100k_base"},
            }
        }
    ).config
    assert cfg.on_missing_usage == "block"
    assert cfg.usage_estimator.encoding == "cl100k_base"


@pytest.mark.parametrize(
    "bad",
    [
        {"on_missing_usage": "ignore"},
        {"usage_estimator": {"type": "magic"}},
        {"usage_estimator": {"type": "hf"}},  # needs a tokenizer path
        {"usage_estimator": {"type": "chars", "encoding": "o200k_base"}},
        {"usage_estimator": {"type": "tiktoken", "tokenizer": "x.json"}},
        {"usage_estimator": {"type": "chars", "extra": 1}},
    ],
)
def test_access_refuses_a_bad_estimator_section(bad):
    with pytest.raises(ConfigError):
        build_access({"access": bad})


def test_build_usage_estimation_reads_the_access_section_and_the_endpoints(tmp_path):
    access = build_access({"access": {"on_missing_usage": "allow"}})
    estimation = usage_estimate.build_usage_estimation(access, _registry())
    assert estimation.policy == "allow"
    assert usage_estimate.build_usage_estimation(None, _registry()) is None


def test_an_endpoint_override_that_cannot_load_stops_startup(tmp_path):
    endpoints = _registry(
        {"b": {"usage_estimator": {"type": "hf", "tokenizer": str(tmp_path / "gone.json")}}}
    )
    with pytest.raises(ConfigError, match=r"gone.json"):
        usage_estimate.build_usage_estimation(build_access({"access": {}}), endpoints)


# --- text ---------------------------------------------------------------------------------------


def test_request_text_counts_text_parts_only():
    messages = [
        {"role": "system", "content": "be brief"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "input_audio", "input_audio": {"data": "ZZZZ", "format": "wav"}},
            ],
        },
    ]
    text = usage_estimate.request_text(messages)
    assert "be brief" in text and "what is this" in text
    assert "AAAA" not in text and "ZZZZ" not in text
    assert usage_estimate.request_text("a plain prompt") == "a plain prompt"
    assert usage_estimate.request_text(None) == ""


def test_stream_chunks_and_responses_yield_their_text():
    chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="ab"))])
    assert usage_estimate.chunk_text(chunk) == "ab"
    assert usage_estimate.chunk_text(SimpleNamespace(choices=[])) == ""
    assert usage_estimate.response_text(_res("a", text="whole answer")) == "whole answer"


# --- the report -------------------------------------------------------------------------------


def test_the_spend_report_counts_estimated_against_reported(tmp_path):
    from routellm.admin_reports import build_report, format_report_table

    store = QuotaStore(tmp_path / "q" / "quota.db")
    kw = {"period": "2026-12", "principal": "alice", "kind": "user", "endpoint": "a"}
    store.record_spend(**kw, provider="p1", credential="c1", tokens_in=3, tokens_out=3, cost_usd=1)
    store.record_spend(
        **kw,
        provider="p1",
        credential="c1",
        tokens_in=5,
        tokens_out=2,
        cost_usd=1,
        estimator="tiktoken",
    )
    store.charge("alice", "2026-12", 3, 3, 1.0)
    store.charge("alice", "2026-12", 5, 2, 1.0, estimated=True)
    (row,) = store.spend_rows(period="2026-12")
    assert row.requests == 2 and row.estimated == 1 and row.estimator == "tiktoken"
    assert store.usage("alice", "2026-12").estimated == 1

    for by in ("user", "provider"):
        rows = build_report(store, by=by, period="2026-12", granularity="month")
        assert rows[0]["estimated"] == 1
        assert "ESTIMATED" in format_report_table(by, "2026-12", rows)
    store.close()


def test_a_zero_filled_usage_on_an_answer_with_text_counts_as_missing():
    # litellm fills a missing usage with zeros; the answer plainly cost something.
    zero = SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    _, entry = _charge(_host("estimate"), "a", zero)
    assert entry.estimated == 1 and (entry.tokens_in, entry.tokens_out) == (5, 2)
    fields, entry = _charge(_host("block"), "a", zero)
    assert fields["cost_usd"] is None and entry.unpriced == 1
