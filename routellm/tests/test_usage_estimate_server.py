"""`access.on_missing_usage` through the real app, against fake upstreams.

One child interpreter per case (see `access_policy_world`). The priced chat
endpoint answers without usage; the case then reads the app's ledger and
the quota store.
"""

import pytest

from routellm.tests.access_policy_world import NEXT_ENDPOINTS, access_run

pytestmark = pytest.mark.slow

GROUPED = {"sales": ["sales"]}

SETUP = """
import dataclasses
fakes["chat_cheap"].no_usage = True
fakes["chat_cheap"].stream_usage = False
def ledger():
    return {f"{k[0]}|{k[1]}": dataclasses.asdict(v)
            for k, v in server.app.state.ledger.snapshot().items()}
def spend():
    rows = server.app.state.quota.store.spend_rows()
    return [dataclasses.asdict(r) for r in rows]
def usage():
    return dataclasses.asdict(server.app.state.quota.store.usage("sales", "%s"))
"""

BUDGET = {"groups": {"sales": {"budget": {"usd": 0.01}}}}


def _run(tmp_path, body, access, **kw):
    import time

    setup = SETUP % time.strftime("%Y-%m", time.gmtime())
    return access_run(tmp_path, setup + body, {**BUDGET, **access}, groups=GROUPED, **kw)


def test_estimate_charges_a_non_streamed_answer_and_flags_it(tmp_path):
    out = _run(
        tmp_path,
        """
r = post("sales", "cheap_dear")
second = post("sales", "cheap_dear")
emit({"c": [r.status_code, second.status_code], "ledger": ledger(), "spend": spend(),
      "usage": usage()})
""",
        {"on_missing_usage": "estimate"},
    )
    assert out["c"] == [200, 200]
    entry = out["ledger"]["sales|chat_cheap"]
    assert entry["estimated"] == 2 and entry["unpriced"] == 0 and entry["cost_usd"] > 0
    assert entry["estimators"] == ["tiktoken"]
    assert entry["tokens_in"] > 0 and entry["tokens_out"] > 0
    (row,) = out["spend"]
    assert row["estimated"] == 2 and row["estimator"] == "tiktoken" and row["unpriced"] == 0
    assert out["usage"]["estimated"] == 2 and out["usage"]["cost_usd"] > 0


def test_estimate_is_the_default(tmp_path):
    out = _run(
        tmp_path,
        'post("sales", "cheap_dear"); emit({"ledger": ledger()})',
        {},
    )
    assert out["ledger"]["sales|chat_cheap"]["estimated"] == 1


def test_estimate_charges_a_streamed_answer_from_its_text(tmp_path):
    out = _run(
        tmp_path,
        """
r = post("sales", "cheap_dear", body={"stream": True})
emit({"status": r.status_code, "ledger": ledger()})
""",
        {"on_missing_usage": "estimate"},
    )
    assert out["status"] == 200
    entry = out["ledger"]["sales|chat_cheap"]
    assert entry["estimated"] == 1 and entry["tokens_out"] > 0 and entry["cost_usd"] > 0


def test_block_locks_the_caller_out_after_the_unpriced_request(tmp_path):
    out = _run(
        tmp_path,
        """
first = post("sales", "cheap_dear")
second = post("sales", "cheap_dear")
emit({"c": [first.status_code, second.status_code], "ledger": ledger()})
""",
        {"on_missing_usage": "block"},
    )
    assert out["c"] == [200, 429]
    entry = out["ledger"]["sales|chat_cheap"]
    assert entry["unpriced"] == 1 and entry["estimated"] == 0


def test_allow_records_no_charge_and_does_not_lock_out(tmp_path):
    out = _run(
        tmp_path,
        """
c = [post("sales", "cheap_dear").status_code for _ in range(3)]
emit({"c": c, "ledger": ledger()})
""",
        {"on_missing_usage": "allow"},
    )
    assert out["c"] == [200, 200, 200]
    entry = out["ledger"]["sales|chat_cheap"]
    assert entry["cost_usd"] == 0 and entry["unpriced"] == 0 and entry["estimated"] == 0


def test_a_free_endpoint_with_no_usage_is_never_charged_or_locked_out(tmp_path):
    endpoints = {**NEXT_ENDPOINTS, "gen_local": {**NEXT_ENDPOINTS["gen_local"], "free": True}}
    out = _run(
        tmp_path,
        """
fakes["gen_local"].no_usage = True
c = [post("sales", "general").status_code for _ in range(3)]
emit({"c": c, "ledger": ledger()})
""",
        {"on_missing_usage": "block"},
        endpoints=endpoints,
    )
    assert out["c"] == [200, 200, 200]
    entry = out["ledger"]["sales|gen_local"]
    assert entry["unpriced"] == 0 and entry["estimated"] == 0 and entry["cost_usd"] == 0


def test_an_endpoint_with_no_price_is_still_refused_up_front(tmp_path):
    out = _run(
        tmp_path,
        """
r = post("sales", "general")
emit({"status": r.status_code, "body": r.text, "hits": hits()})
""",
        {"on_missing_usage": "estimate"},
    )
    assert out["status"] == 403 and "access:budget_unpriced" in out["body"]
    assert out["hits"] == {}


def test_a_media_route_with_a_unit_price_keeps_its_unit_price(tmp_path):
    out = _run(
        tmp_path,
        """
r = img("sales", "img_med")
emit({"status": r.status_code, "ledger": ledger()})
""",
        {"on_missing_usage": "estimate", "groups": {"sales": {"budget": {"usd": 5}}}},
    )
    assert out["status"] == 200
    entry = out["ledger"]["sales|img_med"]
    assert entry["cost_usd"] == pytest.approx(0.04) and entry["estimated"] == 0


def test_an_endpoint_override_picks_its_own_estimator(tmp_path):
    endpoints = {
        **NEXT_ENDPOINTS,
        "chat_cheap": {**NEXT_ENDPOINTS["chat_cheap"], "usage_estimator": {"type": "chars"}},
    }
    out = _run(
        tmp_path,
        'post("sales", "cheap_dear"); emit({"ledger": ledger()})',
        {"usage_estimator": {"type": "tiktoken", "encoding": "cl100k_base"}},
        endpoints=endpoints,
    )
    assert out["ledger"]["sales|chat_cheap"]["estimators"] == ["chars"]


def test_startup_refuses_an_hf_estimator_whose_tokenizer_is_missing(tmp_path):
    done = _run(
        tmp_path,
        "emit({})",
        {"usage_estimator": {"type": "hf", "tokenizer": str(tmp_path / "gone" / "tokenizer.json")}},
        expect_ok=False,
    )
    assert done.returncode != 0
    assert "gone/tokenizer.json" in done.stderr


def test_startup_refuses_an_endpoint_estimator_that_cannot_load(tmp_path):
    endpoints = {
        **NEXT_ENDPOINTS,
        "chat_cheap": {
            **NEXT_ENDPOINTS["chat_cheap"],
            "usage_estimator": {"type": "hf", "tokenizer": str(tmp_path / "gone.json")},
        },
    }
    done = _run(tmp_path, "emit({})", {}, endpoints=endpoints, expect_ok=False)
    assert done.returncode != 0 and "gone.json" in done.stderr
