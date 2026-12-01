"""A streamed request is priced whether or not its client asked for usage.

The gateway asks the upstream for usage on every streamed call and keeps
the usage-only chunk from a client that did not ask: that client reads
the stream it would have read had the gateway passed its request through
untouched, and the one that asked reads the usage chunk as before. The
reference stream is what LiteLLM itself yields for the client's own
request, against the same fake upstream.

Cases run in a subprocess through the audit suite's harness (one process
serves one app) against local fake upstreams that report 3 prompt and 3
completion tokens. Nothing leaves the machine.
"""

import re

import pytest

from routellm.tests.test_audit_server import KEY_A, _run
from routellm.tests.test_quota_server import MONTH_END
from routellm.tests.test_quota_server import run as run_quota
from routellm.tests.test_request_cost_server import _LEDGER, COST, PRICED, WEAK_TIERS, _ledger

pytestmark = pytest.mark.slow

NOT_ASKED = {"absent": None, "false": {"include_usage": False}}

_STREAM = """
import asyncio, litellm
OPTIONS = {options!r}
h = H("{key}", **{{"X-Data-Class": "open"}})
body = {{**BODY, "stream": True, **({{}} if OPTIONS is None else {{"stream_options": OPTIONS}})}}
with client.stream("POST", "/v1/chat/completions", json=body, headers=h) as r:
    lines = [ln for ln in r.iter_lines() if ln]
asked = [hit[2].get("stream_options") for hit in A.hits + B.hits]
async def reference():
    kw = {{}} if OPTIONS is None else {{"stream_options": OPTIONS}}
    s = await litellm.acompletion(model="openai/model-b", messages=MESSAGES, api_base=B.base,
                                  api_key="sk-fake", stream=True, max_retries=0, **kw)
    return ["data: " + c.model_dump_json() async for c in s] + ["data: [DONE]"]
ref = asyncio.run(reference())
emit({{"events": events(), "ledger": ledger(), "lines": lines, "asked": asked, "ref": ref}})
"""


def _stream(tmp_path, options, setup=""):
    return _run(
        tmp_path,
        _LEDGER + setup + _STREAM.format(key=KEY_A, options=options),
        ep_extra=PRICED,
        config_extra=WEAK_TIERS,
    )


def _clock_free(lines):
    """The lines with LiteLLM's per-call `created` stamp blanked."""
    return [re.sub(r'"created":\d+', '"created":0', ln) for ln in lines]


def _outcome(out):
    (outcome,) = [e for e in out["events"] if e.get("phase") == "outcome"]
    return outcome


@pytest.mark.parametrize("options", NOT_ASKED.values(), ids=NOT_ASKED.keys())
def test_a_client_that_did_not_ask_reads_no_usage_and_the_stream_is_priced(tmp_path, options):
    out = _stream(tmp_path, options)

    # The upstream was asked, the client's own options kept beside it.
    assert out["asked"] == [{**(options or {}), "include_usage": True}]
    # The client reads what LiteLLM yields for its own request: no usage
    # chunk, and no `usage` field on any chunk.
    assert _clock_free(out["lines"]) == _clock_free(out["ref"])
    assert not any('"usage"' in ln for ln in out["lines"])
    assert out["lines"][-1] == "data: [DONE]"

    outcome = _outcome(out)
    assert outcome["outcome"] == "served"
    assert (outcome["tokens_in"], outcome["tokens_out"]) == (3, 3)
    assert outcome["cost_usd"] == pytest.approx(COST["b"])
    assert outcome["baseline_cost_usd"] == pytest.approx(COST["a"])
    entry = _ledger(out)[("team-a", "b")]
    assert (entry["tokens_in"], entry["tokens_out"], entry["unpriced"]) == (3, 3, 0)
    assert entry["cost_usd"] == pytest.approx(COST["b"])


def test_a_client_that_asked_reads_the_stream_unchanged(tmp_path):
    out = _stream(tmp_path, {"include_usage": True})

    assert out["asked"] == [{"include_usage": True}]
    assert _clock_free(out["lines"]) == _clock_free(out["ref"])
    usage = [ln for ln in out["lines"] if '"usage"' in ln]
    assert len(usage) == 1 and '"prompt_tokens":3' in usage[0]
    assert _outcome(out)["cost_usd"] == pytest.approx(COST["b"])


def test_a_count_litellm_makes_up_is_relayed_to_a_client_that_asked_but_never_priced(tmp_path):
    out = _stream(tmp_path, {"include_usage": True}, setup="B.stream_usage = False\n")

    # The upstream sent no usage; LiteLLM's own count reaches the client
    # as it always has, and the audit and the ledger record no cost.
    assert _clock_free(out["lines"]) == _clock_free(out["ref"])
    assert any('"usage"' in ln for ln in out["lines"])
    outcome = _outcome(out)
    assert outcome["tokens_in"] is None and outcome["cost_usd"] is None
    assert _ledger(out)[("team-a", "b")]["unpriced"] == 1


def test_a_quota_counts_the_tokens_of_a_stream_whose_client_did_not_ask(tmp_path):
    out = run_quota(
        tmp_path,
        f"""
body = {{**BODY, "stream": True}}
with client.stream("POST", "/v1/chat/completions", json=body,
                   headers=H("{KEY_A}", **{{"X-Data-Class": "open"}})) as r:
    lines = list(r.iter_lines())
emit({{"usage": usage(), "lines": lines}})
""",
        {"budget_usd": 1.0},
        now=MONTH_END,
        ep_extra=PRICED,
        config_extra={**WEAK_TIERS, "cache": {"enabled": False}},
    )
    assert not any('"usage"' in ln for ln in out["lines"])
    used = out["usage"]
    assert used["requests"] == 1 and (used["tokens_in"], used["tokens_out"]) == (3, 3)
    assert used["cost_usd"] == pytest.approx(COST["b"])
