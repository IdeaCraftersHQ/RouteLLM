"""Per-principal quotas: policy `limits`, the SQLite store, admission and charging.

No server here; the cases through the real app are in `test_quota_server.py`.
"""

import copy
import os
import stat
import threading
from datetime import UTC, datetime

import pytest

from routellm.config import ConfigError
from routellm.cost import Ledger
from routellm.policy import PolicyError, parse_policy
from routellm.quota import (
    Quota,
    QuotaConfig,
    QuotaError,
    QuotaStore,
    build_quota,
    period_end,
    period_key,
)

POLICY = {
    "classes": {"open": {"treatment": "raw", "reach": ["local"], "tiers": ["default"]}},
    "principals": {
        "team-a": {"classes": ["open"], "limits": {"budget_usd": 1.0, "requests_per_minute": 2}},
        "team-b": {"classes": ["open"]},
    },
}


def policy(**principals):
    raw = copy.deepcopy(POLICY)
    raw["principals"].update(principals)
    return parse_policy(raw, "p.yaml")


def at(*parts) -> float:
    return datetime(*parts, tzinfo=UTC).timestamp()


class Clock:
    def __init__(self, now: float):
        self.now = now

    def __call__(self) -> float:
        return self.now


# --- policy `limits` ------------------------------------------------------------


def test_limits_parse_with_month_default():
    limits = policy().principal_limits("team-a")
    assert limits.budget_usd == 1.0 and limits.requests_per_minute == 2
    assert limits.budget_period == "month"
    assert policy().principal_limits("team-b") is None
    assert policy().principal_limits(None) is None
    assert policy().principal_limits("nobody") is None


@pytest.mark.parametrize(
    "limits,match",
    [
        ({"budget_usd": 1, "burst": 3}, "burst"),
        ({"budget_usd": -1}, "budget_usd"),
        ({"requests_per_minute": 0}, "requests_per_minute"),
        ({"requests_per_minute": 1.5}, "requests_per_minute"),
        ({"budget_usd": 1, "budget_period": "week"}, "budget_period"),
        ({}, "limits"),
        ({"budget_period": "day"}, "limits"),
        ("lots", "limits"),
    ],
)
def test_invalid_limits_are_refused(limits, match):
    with pytest.raises(PolicyError, match=match):
        policy(**{"team-c": {"classes": ["open"], "limits": limits}})


def test_sub_principal_limits_resolve_like_its_classes():
    # A proxy's client is its own principal (`proxy/web`): the policy keys
    # it by that exact name, for its classes and its limits alike.
    pol = policy(
        **{
            "proxy": {"classes": ["open"], "limits": {"requests_per_minute": 9}},
            "proxy/web": {"classes": ["open"], "limits": {"requests_per_minute": 1}},
            "proxy/batch": {"classes": ["open"]},
        }
    )
    assert pol.principal_limits("proxy/web").requests_per_minute == 1
    assert pol.principal_limits("proxy").requests_per_minute == 9
    assert pol.principal_limits("proxy/batch") is None
    assert pol.principal_allows("proxy/batch", "open")


# --- periods ------------------------------------------------------------------


def test_periods_are_calendar_utc():
    now = at(2026, 12, 31, 23, 59, 30)
    assert period_key("month", now) == "2026-12"
    assert period_key("day", now) == "2026-12-31"
    assert period_end("month", now) == at(2027, 1, 1)
    assert period_end("day", now) == at(2027, 1, 1)
    assert period_end("month", at(2026, 2, 10)) == at(2026, 3, 1)
    assert period_end("day", at(2026, 2, 10, 5)) == at(2026, 2, 11)


# --- the store ------------------------------------------------------------------


def test_store_file_is_private_and_a_symlink_is_refused(tmp_path):
    path = tmp_path / "q" / "quota.db"
    QuotaStore(path).close()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700

    link = tmp_path / "q" / "link.db"
    link.symlink_to(path)
    with pytest.raises(QuotaError, match=r"link\.db"):
        QuotaStore(link)

    wide = tmp_path / "wide"
    wide.mkdir(mode=0o755)
    os.chmod(wide, 0o755)
    with pytest.raises(QuotaError, match="0700"):
        QuotaStore(wide / "quota.db")


def test_a_new_store_on_the_same_file_continues_the_count(tmp_path):
    path = tmp_path / "q" / "quota.db"
    first = QuotaStore(path)
    first.charge("team-a", "2026-11", 3, 4, 0.25)
    assert first.count_request("team-a", 100, limit=2)
    first.close()

    second = QuotaStore(path)
    second.charge("team-a", "2026-11", 3, 4, 0.5)
    usage = second.usage("team-a", "2026-11")
    assert (usage.requests, usage.tokens_in, usage.tokens_out) == (2, 6, 8)
    assert usage.cost_usd == pytest.approx(0.75) and usage.unpriced == 0
    assert second.spent("team-a", "2026-11") == pytest.approx(0.75)
    # The minute window survives too: one more fits under 2, then none.
    assert second.count_request("team-a", 100, limit=2)
    assert not second.count_request("team-a", 100, limit=2)


def test_principals_and_periods_do_not_share_counters(tmp_path):
    store = QuotaStore(tmp_path / "q" / "quota.db")
    store.charge("team-a", "2026-11", 1, 1, 0.5)
    store.charge("team-b", "2026-11", 1, 1, 0.1)
    store.charge("team-a", "2026-12", 1, 1, 0.2)
    assert store.spent("team-a", "2026-11") == pytest.approx(0.5)
    assert store.spent("team-b", "2026-11") == pytest.approx(0.1)
    assert store.spent("team-a", "2026-12") == pytest.approx(0.2)
    assert store.spent("team-c", "2026-11") == 0.0
    assert store.count_request("team-a", 7, limit=1)
    assert store.count_request("team-b", 7, limit=1)
    assert not store.count_request("team-a", 7, limit=1)


def test_unpriced_charge_counts_the_request_and_tokens_but_no_cost(tmp_path):
    store = QuotaStore(tmp_path / "q" / "quota.db")
    store.charge("team-a", "2026-11", 5, 6, None)
    store.charge("team-a", "2026-11", None, None, 0.0)  # a cache hit
    usage = store.usage("team-a", "2026-11")
    assert (usage.requests, usage.tokens_in, usage.tokens_out, usage.unpriced) == (2, 5, 6, 1)
    assert usage.cost_usd == 0.0


def test_two_stores_on_one_file_lose_no_updates(tmp_path):
    path = tmp_path / "q" / "quota.db"
    stores = [QuotaStore(path), QuotaStore(path)]
    per_thread, limit = 50, 30
    admitted = []

    def work(store):
        for _ in range(per_thread):
            store.charge("team-a", "2026-11", 1, 2, 0.01)
            admitted.append(store.count_request("team-a", 5, limit=limit))

    threads = [threading.Thread(target=work, args=(s,)) for s in stores for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    usage = stores[0].usage("team-a", "2026-11")
    total = per_thread * len(threads)
    assert usage.requests == total and usage.tokens_out == 2 * total
    assert usage.cost_usd == pytest.approx(0.01 * total)
    assert sum(admitted) == limit


# --- admission and charging --------------------------------------------------------


MID_MINUTE = at(2026, 11, 30, 12, 0, 15)


def quota(tmp_path, pol=None, now=MID_MINUTE):
    pol = pol or policy()
    limits = {p: s.limits for p, s in pol.principals.items() if s.limits is not None}
    return Quota(QuotaStore(tmp_path / "q" / "quota.db"), limits, clock=Clock(now))


def test_rate_refuses_the_next_request_in_the_minute_and_admits_in_the_next(tmp_path):
    q = quota(tmp_path)
    assert q.admit("team-a") is None and q.admit("team-a") is None
    refusal = q.admit("team-a")
    assert refusal.reason == "quota:rate" and refusal.retry_after == 45
    assert "2 requests per minute" in refusal.message
    # team-b has no limits: never refused, never counted.
    assert all(q.admit("team-b") is None for _ in range(5))
    assert q.admit(None) is None
    q.clock.now += 45
    assert q.admit("team-a") is None


def test_budget_refuses_once_spent_until_the_next_period(tmp_path):
    q = quota(tmp_path, now=at(2026, 11, 30, 23, 59, 30))
    q.charge("team-a", 3, 3, 0.6)
    assert q.admit("team-a") is None
    q.charge("team-a", 3, 3, 0.4)
    refusal = q.admit("team-a")
    assert refusal.reason == "quota:budget" and refusal.retry_after == 30
    assert "1.00" in refusal.message and "month" in refusal.message
    q.clock.now = at(2026, 12, 1)
    assert q.admit("team-a") is None


def test_daily_budget_resets_at_utc_midnight(tmp_path):
    pol = policy(
        **{"team-c": {"classes": ["open"], "limits": {"budget_usd": 0.1, "budget_period": "day"}}}
    )
    q = quota(tmp_path, pol, now=at(2026, 11, 30, 18))
    q.charge("team-c", 1, 1, 0.1)
    assert q.admit("team-c").retry_after == 6 * 3600
    q.clock.now = at(2026, 12, 1, 0, 0, 1)
    assert q.admit("team-c") is None


def test_unpriced_requests_never_reach_a_budget(tmp_path):
    q = quota(tmp_path)
    for _ in range(3):
        q.charge("team-a", 10, 10, None)
    assert q.admit("team-a") is None
    usage = q.store.usage("team-a", "2026-11")
    assert usage.requests == 3 and usage.unpriced == 3 and usage.cost_usd == 0.0


def test_budget_refusal_does_not_use_up_the_minute(tmp_path):
    q = quota(tmp_path)
    q.charge("team-a", 1, 1, 5.0)
    for _ in range(4):
        assert q.admit("team-a").reason == "quota:budget"
    q.clock.now = at(2026, 12, 1)
    assert q.admit("team-a") is None and q.admit("team-a") is None


def test_charging_ledger_records_both_with_the_same_numbers(tmp_path):
    q = quota(tmp_path)
    ledger = Ledger()
    tee = q.charging(ledger)
    tee.record("team-a", "b", 3, 4, 0.5)
    tee.record("team-b", "b", 3, 4, 0.5)
    snap = ledger.snapshot()
    assert snap[("team-a", "b")].cost_usd == 0.5 and snap[("team-b", "b")].requests == 1
    usage = q.store.usage("team-a", "2026-11")
    assert (usage.requests, usage.tokens_in, usage.tokens_out) == (1, 3, 4)
    assert usage.cost_usd == 0.5
    # A principal with no limits is not counted at all.
    assert q.store.usage("team-b", "2026-11").requests == 0


# --- configuration ---------------------------------------------------------------


def test_no_limits_opens_no_store(tmp_path):
    pol = parse_policy({**POLICY, "principals": {"team-b": {"classes": ["open"]}}}, "p.yaml")
    path = tmp_path / "q" / "quota.db"
    assert build_quota(QuotaConfig(path=str(path)), pol) is None
    assert build_quota(QuotaConfig(), None) is None
    assert not path.parent.exists()


def test_limits_without_quota_path_stop_startup():
    with pytest.raises(ConfigError) as exc:
        build_quota(QuotaConfig(), policy())
    assert "quota.path" in str(exc.value) and "principals.team-a.limits" in str(exc.value)


def test_relative_quota_path_resolves_against_the_config_file(tmp_path):
    q = build_quota(QuotaConfig(path="state/quota.db"), policy(), str(tmp_path / "config.yaml"))
    assert q.store.path == tmp_path / "state" / "quota.db" and q.store.path.exists()
    q.close()


def test_quota_section_is_validated_and_pinned():
    from routellm.layer_pins import PINNED_KEYS
    from routellm.server_config import SERVER_SECTIONS, build_quota_config

    assert "quota" in SERVER_SECTIONS and "quota" in PINNED_KEYS
    assert build_quota_config({}).path is None
    assert build_quota_config({"quota": {"path": "q.db"}}).path == "q.db"
    with pytest.raises(ConfigError, match="quota"):
        build_quota_config({"quota": {"path": "q.db", "ttl": 3}})
    with pytest.raises(ConfigError, match="quota"):
        build_quota_config({"quota": "q.db"})
