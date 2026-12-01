"""Per-principal quotas through the real app.

Each case runs in a subprocess through the audit suite's harness (one
process serves one app) against local fake upstreams that
report 3 prompt and 3 completion tokens. The quota's clock is pinned
from the case body, so periods and minutes are under the test's control.
"""

import importlib.util
from datetime import UTC, datetime

import pytest

from routellm.tests.test_audit_server import KEY_A, KEY_B, _run
from routellm.tests.test_auth_client_header_server import HDR, KEYS, PROXY
from routellm.tests.test_request_cost_server import (
    CACHE_COST,
    CACHE_PRICED,
    CACHE_USAGE,
    COST,
    PRICED,
    WEAK_TIERS,
)

pytestmark = pytest.mark.slow

NO_CACHE = {"cache": {"enabled": False}}
# The refusal counter is checked only where the metrics extra is installed.
HAVE_METRICS = importlib.util.find_spec("prometheus_client") is not None
MID_MINUTE = datetime(2026, 11, 15, 12, 0, 15, tzinfo=UTC).timestamp()  # 45 s to the minute
MONTH_END = datetime(2026, 11, 30, 23, 59, 30, tzinfo=UTC).timestamp()  # 30 s to December
DECEMBER = datetime(2026, 12, 1, tzinfo=UTC).timestamp()

_HELPERS = """
import dataclasses
NOW = [{now!r}]
if server.app.state.quota is not None:
    server.app.state.quota.clock = lambda: NOW[0]
def usage(principal="team-a", period="2026-11"):
    return dataclasses.asdict(server.app.state.quota.store.usage(principal, period))
def hits():
    return len(A.hits) + len(B.hits)
def chat(key, body=None, **hdr):
    h = H(key, **{{"X-Data-Class": "open", **hdr}})
    r = client.post("/v1/chat/completions", json=body or BODY, headers=h)
    return [r.status_code, r.headers.get("retry-after"), r.json()]
"""


def principals(limits, **more):
    return {
        "principals": {
            "team-a": {"classes": ["open", "internal"], "limits": limits},
            "team-b": {"classes": ["open"]},
            **more,
        }
    }


def run(tmp_path, body, limits, *, now, config_extra=None, **kw):
    extra = {"quota": {"path": str(tmp_path / "q" / "quota.db")}, **(config_extra or {})}
    return _run(
        tmp_path,
        _HELPERS.format(now=now) + body,
        policy_extra=principals(limits) if limits is not None else kw.pop("policy_extra"),
        config_extra=extra,
        **kw,
    )


def refused(out, reason):
    return [e for e in out["events"] if e["outcome"] == "refused" and e["reason"] == reason]


def test_rate_limit_refuses_with_retry_after_and_admits_in_the_next_minute(tmp_path):
    out = run(
        tmp_path,
        f"""
sent = [chat("{KEY_A}") for _ in range(3)]
after_refusal = hits()
other = [chat("{KEY_B}")[0] for _ in range(3)]
NOW[0] += 45
later = [chat("{KEY_A}")[0], chat("{KEY_A}")[0]]
msg = client.post("/v1/messages", json={{"model": "default", "max_tokens": 16,
    "messages": [{{"role": "user", "content": "hi"}}]}},
    headers={{"x-api-key": "{KEY_A}", "anthropic-version": "2023-06-01", "X-Data-Class": "open"}})
scrape = client.get("/metrics", headers=H("{KEY_A}")).text
emit({{"sent": sent, "after_refusal": after_refusal, "other": other, "later": later,
       "msg": [msg.status_code, msg.headers.get("retry-after"), msg.json()],
       "scrape": scrape, "events": events(), "usage": usage(), "hits": hits()}})
""",
        {"requests_per_minute": 2},
        now=MID_MINUTE,
        config_extra={**NO_CACHE, **({"metrics": {"enabled": True}} if HAVE_METRICS else {})},
    )
    (s1, _, _), (s2, _, _), (s3, retry, body) = out["sent"]
    assert [s1, s2, s3] == [200, 200, 429]
    assert retry == "45"
    assert body["object"] == "error" and body["code"] == "quota_rate"
    assert body["type"] == "rate_limit_error" and "2 requests per minute" in body["message"]
    # The refused request reached no upstream and was not charged.
    assert out["after_refusal"] == 2
    assert out["other"] == [200, 200, 200]
    assert out["later"] == [200, 200]
    status, retry, body = out["msg"]
    # The clock now sits on a minute boundary: a full minute to wait.
    assert status == 429 and retry == "60" and body["error"]["type"] == "rate_limit_error"
    assert out["hits"] == 2 + 3 + 2
    assert out["usage"]["requests"] == 4
    rate = refused(out, "quota:rate")
    assert [(e["principal"], e["status"], e["route"]) for e in rate] == [
        ("team-a", 429, "chat"),
        ("team-a", 429, "chat"),
    ]
    if HAVE_METRICS:
        assert 'routellm_quota_refusals_total{reason="rate"} 2.0' in out["scrape"]
    assert "team-a" not in out["scrape"]


_BUDGET = f"""
first = [chat("{KEY_A}")[0], chat("{KEY_A}")[0]]
spent = usage()
third = chat("{KEY_A}")
before_december = hits()
NOW[0] = {DECEMBER!r}
december = chat("{KEY_A}")[0]
emit({{"first": first, "spent": spent, "third": third, "before_december": before_december,
       "december": december, "after": usage(), "dec": usage(period="2026-12"),
       "events": events()}})
"""


def test_budget_refuses_until_the_next_period_and_survives_a_restart(tmp_path):
    limits = {"budget_usd": 1e-5}  # two requests to `b` (6e-6 each) cross it
    kw = {"ep_extra": PRICED, "config_extra": {**WEAK_TIERS, **NO_CACHE}}
    out = run(tmp_path, _BUDGET, limits, now=MONTH_END, **kw)
    assert out["first"] == [200, 200]
    assert out["spent"]["cost_usd"] == pytest.approx(2 * COST["b"])
    status, retry, body = out["third"]
    assert (status, retry, body["code"]) == (429, "30", "quota_budget")
    assert out["before_december"] == 2
    assert out["after"]["requests"] == 2  # the refusal charged nothing
    assert out["december"] == 200 and out["dec"]["requests"] == 1
    (event,) = refused(out, "quota:budget")
    assert event["status"] == 429 and event["principal"] == "team-a"

    # A new process on the same file still sees November's spend.
    again = run(
        tmp_path,
        f'emit({{"sent": chat("{KEY_A}"), "hits": hits(), "usage": usage()}})',
        limits,
        now=MONTH_END,
        **kw,
    )
    assert again["sent"][0] == 429 and again["sent"][1] == "30"
    assert again["hits"] == 0
    assert again["usage"]["cost_usd"] == pytest.approx(2 * COST["b"])


def test_stream_is_charged_at_its_end_and_a_cache_hit_counts_at_zero(tmp_path):
    out = run(
        tmp_path,
        f"""
body = {{**BODY, "stream": True, "stream_options": {{"include_usage": True}}}}
with client.stream("POST", "/v1/chat/completions", json=body,
                   headers=H("{KEY_A}", **{{"X-Data-Class": "open"}})) as r:
    lines = list(r.iter_lines())
streamed = usage()
cached = [chat("{KEY_A}")[0], chat("{KEY_A}")[0]]
emit({{"streamed": streamed, "cached": cached, "usage": usage(), "events": events()}})
""",
        {"budget_usd": 1.0},
        now=MONTH_END,
        ep_extra=PRICED,
        config_extra=WEAK_TIERS,
    )
    streamed = out["streamed"]
    assert streamed["requests"] == 1 and (streamed["tokens_in"], streamed["tokens_out"]) == (3, 3)
    assert streamed["cost_usd"] == pytest.approx(COST["b"])
    assert out["cached"] == [200, 200]
    assert out["events"][-1]["cache"] == "hit"
    assert out["usage"]["requests"] == 3
    assert out["usage"]["cost_usd"] == pytest.approx(2 * COST["b"])


def test_budget_is_charged_the_cached_rate_cost(tmp_path):
    # 1190e-6 per request at the cached rates; 2040e-6 had they been input.
    # A 3e-3 budget is crossed by the third request at cached rates, so the
    # fourth is refused; at the input price the third would already be.
    out = run(
        tmp_path,
        f"""
B.usage = {CACHE_USAGE!r}
sent = [chat("{KEY_A}")[0] for _ in range(4)]
emit({{"sent": sent, "usage": usage()}})
""",
        {"budget_usd": 3e-3},
        now=MONTH_END,
        ep_extra=CACHE_PRICED,
        config_extra={**WEAK_TIERS, **NO_CACHE},
    )
    assert out["sent"] == [200, 200, 200, 429]
    assert out["usage"]["requests"] == 3
    assert out["usage"]["cost_usd"] == pytest.approx(3 * CACHE_COST["b"])


def test_unpriced_requests_are_counted_but_never_reach_the_budget(tmp_path):
    out = run(
        tmp_path,
        f'emit({{"sent": [chat("{KEY_A}")[0] for _ in range(3)], "usage": usage()}})',
        {"budget_usd": 1e-9},
        now=MONTH_END,
        config_extra=NO_CACHE,
    )
    assert out["sent"] == [200, 200, 200]
    assert out["usage"]["requests"] == 3 and out["usage"]["unpriced"] == 3
    assert out["usage"]["cost_usd"] == 0.0 and out["usage"]["tokens_in"] == 9


def test_a_proxy_client_is_limited_under_its_own_principal(tmp_path):
    policy = {
        "principals": {
            "proxy/web": {"classes": ["open"], "limits": {"requests_per_minute": 1}},
            "proxy/batch": {"classes": ["open"], "limits": {"requests_per_minute": 5}},
            "proxy": {"classes": ["open"]},
            "plain": {"classes": ["open"]},
        }
    }
    out = run(
        tmp_path,
        f"""
web = [chat("{PROXY}", **{{"{HDR}": "web"}})[0] for _ in range(2)]
batch = [chat("{PROXY}", **{{"{HDR}": "batch"}})[0] for _ in range(2)]
bare = [chat("{PROXY}")[0] for _ in range(3)]
emit({{"web": web, "batch": batch, "bare": bare, "events": events()}})
""",
        None,
        now=MID_MINUTE,
        config_extra=NO_CACHE,
        keys_text=KEYS,
        policy_extra=policy,
    )
    assert out["web"] == [200, 429]
    assert out["batch"] == [200, 200] and out["bare"] == [200, 200, 200]
    assert [e["principal"] for e in refused(out, "quota:rate")] == ["proxy/web"]


def test_compare_is_admitted_and_charged_like_a_chat(tmp_path):
    out = run(
        tmp_path,
        f"""
def compare():
    r = client.post("/v1/compare", json={{**BODY, "models": ["a", "b"]}},
                    headers=H("{KEY_A}", **{{"X-Data-Class": "open"}}))
    return [r.status_code, r.headers.get("retry-after")]
first = compare()
charged = usage()
second = compare()
emit({{"first": first, "charged": charged, "second": second, "hits": hits(),
       "events": events()}})
""",
        {"requests_per_minute": 1, "budget_usd": 1.0},
        now=MID_MINUTE,
        ep_extra=PRICED,
        config_extra=NO_CACHE,
    )
    assert out["first"] == [200, None]
    assert out["charged"]["requests"] == 1
    assert out["charged"]["cost_usd"] == pytest.approx(COST["a"] + COST["b"])
    assert (out["charged"]["tokens_in"], out["charged"]["tokens_out"]) == (6, 6)
    assert out["second"] == [429, "45"]
    assert out["hits"] == 2
    (event,) = refused(out, "quota:rate")
    assert event["route"] == "compare" and event["status"] == 429


def test_no_limits_open_no_store_and_limits_need_a_quota_path(tmp_path):
    plain = {"principals": {"team-a": {"classes": ["open"]}, "team-b": {"classes": ["open"]}}}
    out = run(
        tmp_path,
        f'emit({{"quota": server.app.state.quota is None, "sent": chat("{KEY_A}")[0]}})',
        None,
        now=MID_MINUTE,
        policy_extra=plain,
    )
    assert out == {"quota": True, "sent": 200}
    assert not (tmp_path / "q").exists()

    result = _run(
        tmp_path,
        'emit({"started": True})',
        policy_extra=principals({"requests_per_minute": 1}),
        expect_ok=False,
    )
    assert result.returncode != 0 and "@@RESULT@@" not in result.stdout
    assert "quota.path" in result.stderr and "principals.team-a.limits" in result.stderr
