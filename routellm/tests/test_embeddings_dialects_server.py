"""The Cohere and Gemini embedding routes run the `/v1/embeddings` pipeline, in the real app.

Same subprocess harness as `test_embeddings_server.py`. Two more
endpoints sit on fakes that answer in a provider's own shape: a Cohere
model and a Gemini model, so what only that provider honours
(`input_type`, `taskType`, `title`, ...) can be seen reaching it.
"""

import pytest

from routellm.tests.test_audit_server import KEY_A, prompt_hmac
from routellm.tests.test_embeddings_server import _run

pytestmark = pytest.mark.slow

_NATIVE_ENDPOINTS = """
from routellm.tests.fake_upstream import FakeUpstream as _Fake
UP["CO"], UP["GE"] = _Fake("CO"), _Fake("GE")
UP["CO"].native = lambda b: {
    "id": "c-1", "texts": b.get("texts"), "response_type": "embeddings_by_type",
    "embeddings": {"float": [[9.0, float(len(t))] for t in b.get("texts") or []]},
    "meta": {"billed_units": {"input_tokens": 11}},
}
UP["GE"].native = lambda b: {"embeddings": [{"values": [8.0, float(i)]} for i, _ in enumerate(b["requests"])]}
def _native(model, up):
    return {"model": model, "api_base": UP[up].base, "api_key_env": "FAKE_KEY",
            "tags": ["local", "jur:ca"], "capabilities": {"embeddings": True},
            "extra": {"max_retries": 0}, "price": {"input": 1.0, "output": 0.0}}
cfg["endpoints"]["emb_cohere"] = _native("cohere/embed-v4.0", "CO")
cfg["endpoints"]["emb_gemini"] = _native("gemini/gemini-embedding-001", "GE")
# A Cohere model on Bedrock: SigV4 with dummy credentials, to the fake.
os.environ.update(AWS_ACCESS_KEY_ID="AKIDFAKE", AWS_SECRET_ACCESS_KEY="fake",
                  AWS_REGION_NAME="us-east-1")
UP["BC"] = _Fake("BC")
UP["BC"].native = lambda b: {
    "id": "b-1", "texts": b.get("texts"), "response_type": "embeddings_by_type",
    "embeddings": {"float": [[7.0, float(len(t))] for t in b.get("texts") or []]},
}
cfg["endpoints"]["emb_bedrock_cohere"] = {
    **_native("bedrock/cohere.embed-v4:0", "BC"), "api_key_env": None}
open(os.environ["ROUTELLM_SYSTEM_CONFIG"], "w").write(json.dumps(cfg))
"""

_HELPERS = """
def cohere(body, cls="open", key=KEY, path="/v2/embed", **h):
    r = client.post(path, json=body, headers=H(key, cls, **h))
    return [r.status_code, r.json()]
def gemini(model, body, cls="open", key=KEY, method="batchEmbedContents", **h):
    headers = {"x-goog-api-key": key, **({"X-Data-Class": cls} if cls else {}), **h}
    r = client.post(f"/v1beta/models/{model}:{method}", json=body, headers=headers)
    return [r.status_code, r.json()]
def req(model, text, **more):
    return {"model": "models/" + model, "content": {"parts": [{"text": text}]}, **more}
"""


def _go(tmp_path, body: str):
    script = (_HELPERS + body).replace("KEY", repr(KEY_A))
    return _run(tmp_path, script, setup=_NATIVE_ENDPOINTS)


def test_the_cohere_routes_run_this_pipeline(tmp_path):
    out, _ = _go(
        tmp_path,
        """
sent = {
    "served": cohere({"model": "emb_local", "texts": ["a", "bb"]}),
    "reach": cohere({"model": "emb_cloud", "texts": ["x"]}, cls="internal"),
    "gate": cohere({"model": "emb_gated", "texts": ["x"]}),
    "loop": cohere({"model": "emb_local", "texts": ["x"]}, **{"X-RouteLLM-Hop": "1"}),
    "no_key": cohere({"model": "emb_local", "texts": ["x"]}, key="sk-nope"),
    "decode": cohere({"model": "emb_local", "texts": ["x"], "embedding_types": ["int8"]}),
    "other_provider": cohere({"model": "emb_local", "texts": ["x"], "input_type": "search_query"}),
    "v1": cohere({"model": "emb_local", "texts": ["a"]}, path="/v1/embed"),
}
emit({"sent": sent, "events": events(), "L": len(UP["L"].hits),
      "others": {n: len(UP[n].hits) for n in ("C", "G", "CO", "GE")}})
""",
    )
    sent = out["sent"]
    assert {k: v[0] for k, v in sent.items()} == {
        "served": 200,
        "reach": 403,
        "gate": 403,
        "loop": 508,
        "no_key": 401,
        "decode": 400,
        "other_provider": 400,
        "v1": 200,
    }
    assert sent["served"][1]["embeddings"] == {"float": [[0.0, 1.0, 0.5], [1.0, 2.0, 0.5]]}
    assert sent["served"][1]["meta"]["billed_units"] == {"input_tokens": 2}
    assert sent["reach"][1]["message"].startswith("policy:internal:reach: 'emb_cloud'")
    assert sent["gate"][1]["message"].startswith("gate:gated:")
    assert "input_type" in sent["other_provider"][1]["message"]
    assert out["L"] == 2 and out["others"] == {"C": 0, "G": 0, "CO": 0, "GE": 0}
    events = out["events"]
    assert {e["route"] for e in events} == {"embeddings"}
    served = events[0]
    assert (served["outcome"], served["endpoint"]) == ("served", "emb_local")
    assert served["prompt_hmac"] == prompt_hmac("a\nbb")
    assert served["tokens_in"] == 2
    assert served["cost_usd"] == pytest.approx(2 * 2.0 / 1e6)
    assert [(e["outcome"], e["reason"]) for e in events[1:7]] == [
        ("refused", "policy_denied"),
        ("refused", "policy_denied"),
        ("refused", "loop_detected"),
        ("refused", "unauthorized"),
        ("refused", "unsupported_field"),
        ("refused", "routing_error"),
    ]


def test_cohere_fields_reach_a_cohere_upstream(tmp_path):
    out, _ = _go(
        tmp_path,
        """
sent = cohere({"model": "emb_cohere", "texts": ["a", "bbb"], "input_type": "search_query",
               "truncate": "START", "max_tokens": 64, "output_dimension": 256,
               "embedding_types": ["float"], "priority": 1})
bare = {
    "v2": cohere({"model": "emb_cohere", "texts": ["a"]}),
    "v2_null": cohere({"model": "emb_cohere", "texts": ["a"], "input_type": None}),
    "v1": cohere({"model": "emb_cohere", "texts": ["a"]}, path="/v1/embed"),
}
emit({"sent": sent, "bare": bare, "CO": [h[2] for h in UP["CO"].hits], "events": events()})
""",
    )
    status, body = out["sent"]
    assert status == 200, body
    assert body["embeddings"] == {"float": [[9.0, 1.0], [9.0, 3.0]]}
    assert body["meta"]["billed_units"] == {"input_tokens": 11}
    (first,) = out["CO"]
    assert first == {
        "model": "embed-v4.0",
        "texts": ["a", "bbb"],
        "input_type": "search_query",
        "truncate": "START",
        "max_tokens": 64,
        "output_dimension": 256,
    }
    # No input_type for a Cohere model: refused, since litellm would send
    # its own default; nothing reaches the upstream.
    for name, (status, refusal) in out["bare"].items():
        assert status == 400, name
        assert refusal["message"].startswith("input_type is required"), name
        assert "'emb_cohere'" in refusal["message"]
    served = out["events"][0]
    assert (served["endpoint"], served["tokens_in"]) == ("emb_cohere", 11)
    assert served["cost_usd"] == pytest.approx(11 * 1.0 / 1e6)
    assert [(e["outcome"], e["reason"]) for e in out["events"][1:]] == [
        ("refused", "routing_error")
    ] * 3


def test_the_gemini_routes_run_this_pipeline(tmp_path):
    out, _ = _go(
        tmp_path,
        """
sent = {
    "served": gemini("emb_local", {"requests": [req("emb_local", "a"), req("emb_local", "bb")]}),
    "single": gemini("emb_local", {"content": {"parts": [{"text": "a"}]}}, method="embedContent"),
    "reach": gemini("emb_cloud", {"requests": [req("emb_cloud", "x")]}, cls="internal"),
    "gate": gemini("emb_gated", {"requests": [req("emb_gated", "x")]}),
    "loop": gemini("emb_local", {"requests": [req("emb_local", "x")]}, **{"X-RouteLLM-Hop": "1"}),
    "no_key": gemini("emb_local", {"requests": [req("emb_local", "x")]}, key="sk-nope"),
    "decode": gemini("emb_local", {"requests": [req("emb_local", "x"),
                                                req("other", "y")]}),
    "other_provider": gemini("emb_local", {"requests": [req("emb_local", "x", taskType="CLUSTERING")]}),
}
emit({"sent": sent, "events": events(), "L": len(UP["L"].hits),
      "others": {n: len(UP[n].hits) for n in ("C", "G", "CO", "GE")}})
""",
    )
    sent = out["sent"]
    assert {k: v[0] for k, v in sent.items()} == {
        "served": 200,
        "single": 200,
        "reach": 403,
        "gate": 403,
        "loop": 508,
        "no_key": 401,
        "decode": 400,
        "other_provider": 400,
    }
    assert sent["served"][1] == {
        "embeddings": [{"values": [0.0, 1.0, 0.5]}, {"values": [1.0, 2.0, 0.5]}],
        "usageMetadata": {"promptTokenCount": 2},
    }
    assert sent["reach"][1]["error"]["message"].startswith("policy:internal:reach: 'emb_cloud'")
    assert sent["reach"][1]["error"]["status"] == "PERMISSION_DENIED"
    assert sent["gate"][1]["error"]["message"].startswith("gate:gated:")
    assert "taskType" in sent["other_provider"][1]["error"]["message"]
    assert out["L"] == 2 and out["others"] == {"C": 0, "G": 0, "CO": 0, "GE": 0}
    events = out["events"]
    assert {e["route"] for e in events} == {"embeddings"}
    served = events[0]
    assert (served["outcome"], served["endpoint"]) == ("served", "emb_local")
    assert served["prompt_hmac"] == prompt_hmac("a\nbb")
    assert served["cost_usd"] == pytest.approx(2 * 2.0 / 1e6)
    assert [(e["outcome"], e["reason"]) for e in events[2:8]] == [
        ("refused", "policy_denied"),
        ("refused", "policy_denied"),
        ("refused", "loop_detected"),
        ("refused", "unauthorized"),
        ("refused", "unsupported_field"),
        ("refused", "routing_error"),
    ]


def test_gemini_fields_reach_a_gemini_upstream(tmp_path):
    out, _ = _go(
        tmp_path,
        """
body = {"requests": [req("emb_gemini", "a", taskType="RETRIEVAL_DOCUMENT", title="Doc",
                         outputDimensionality=8),
                     req("emb_gemini", "bb", embedContentConfig={"taskType": "RETRIEVAL_DOCUMENT",
                         "title": "Doc", "outputDimensionality": 8})]}
sent = gemini("emb_gemini", body)
emit({"sent": sent, "GE": [(h[0], h[2]) for h in UP["GE"].hits], "events": events()})
""",
    )
    status, body = out["sent"]
    assert status == 200, body
    ((path, upstream),) = out["GE"]
    assert "/models/gemini-embedding-001:batchEmbedContents" in path
    assert [r["content"]["parts"] for r in upstream["requests"]] == [
        [{"text": "a"}],
        [{"text": "bb"}],
    ]
    assert {
        (r["taskType"], r["title"], r["outputDimensionality"]) for r in upstream["requests"]
    } == {("RETRIEVAL_DOCUMENT", "Doc", 8)}
    assert [e["values"] for e in body["embeddings"]] == [[8.0, 0.0], [8.0, 1.0]]
    assert "usageMetadata" not in body
    assert out["events"][0]["endpoint"] == "emb_gemini"


#: Ten words: any count of them is far from what the fake upstreams report.
_TEN = "one two three four five six seven eight nine ten"


def test_a_count_the_upstream_reported_is_never_replaced_by_an_estimate(tmp_path):
    # Every upstream here reports 7777 input tokens (or nothing). What the
    # gateway records and answers is that figure or nothing, never a
    # count litellm made up from the input.
    out, _ = _go(
        tmp_path,
        f"""
TEN = {_TEN!r}
UP["GE"].native = lambda b: {{
    "embeddings": [{{"values": [8.0, float(i)]}} for i, _ in enumerate(b["requests"])],
    "usageMetadata": {{"promptTokenCount": 7777, "totalTokenCount": 7777}},
}}
def co(meta):
    UP["CO"].native = lambda b: {{
        "id": "c-2", "texts": b["texts"], "response_type": "embeddings_by_type",
        "embeddings": {{"float": [[9.0, 0.0] for _ in b["texts"]]}}, **meta}}
sent = {{
    "batch": gemini("emb_gemini", {{"requests": [req("emb_gemini", TEN), req("emb_gemini", TEN)]}}),
    "single": gemini("emb_gemini", {{"content": {{"parts": [{{"text": TEN}}]}}}},
                     method="embedContent"),
}}
r = client.post("/v1/embeddings", json={{"model": "emb_gemini", "input": TEN}}, headers=H(KEY))
sent["openai"] = [r.status_code, r.json()]
co({{}})
sent["cohere_unreported"] = cohere({{"model": "emb_cohere", "texts": [TEN],
                                    "input_type": "search_query"}})
co({{"meta": {{"billed_units": {{"input_tokens": 7777}}}}}})
sent["cohere_reported"] = cohere({{"model": "emb_cohere", "texts": [TEN],
                                  "input_type": "search_query"}})
ledger = {{e: [v.requests, v.tokens_in, v.cost_usd, v.unpriced]
          for (p, e), v in server.app.state.ledger.snapshot().items()}}
emit({{"sent": sent, "events": events(), "ledger": ledger}})
""",
    )
    sent, events = out["sent"], out["events"]
    assert {k: v[0] for k, v in sent.items()} == dict.fromkeys(sent, 200)
    for name in ("batch", "single"):
        assert "usageMetadata" not in sent[name][1], name
    assert sent["openai"][1]["usage"] == {"prompt_tokens": 0, "total_tokens": 0}
    assert sent["openai"][1]["routellm"]["cost_usd"] is None
    assert "billed_units" not in sent["cohere_unreported"][1]["meta"]
    assert sent["cohere_reported"][1]["meta"]["billed_units"] == {"input_tokens": 7777}
    assert [(e["endpoint"], e["tokens_in"], e["cost_usd"]) for e in events] == [
        ("emb_gemini", None, None),
        ("emb_gemini", None, None),
        ("emb_gemini", None, None),
        ("emb_cohere", None, None),
        ("emb_cohere", 7777, pytest.approx(7777 * 1.0 / 1e6)),
    ]
    assert out["ledger"]["emb_gemini"] == [3, 0, 0.0, 3]
    assert out["ledger"]["emb_cohere"] == [2, 7777, pytest.approx(7777 / 1e6), 1]


def test_cohere_fields_reach_a_cohere_model_on_bedrock(tmp_path):
    out, _ = _go(
        tmp_path,
        """
sent = cohere({"model": "emb_bedrock_cohere", "texts": ["a", "bbb"],
               "input_type": "search_query", "truncate": "END", "output_dimension": 256})
refused = {
    "max_tokens": cohere({"model": "emb_bedrock_cohere", "texts": ["a"],
                          "input_type": "search_query", "max_tokens": 64}),
    "no_input_type": cohere({"model": "emb_bedrock_cohere", "texts": ["a"]}),
}
emit({"sent": sent, "refused": refused, "BC": [(h[0], h[2]) for h in UP["BC"].hits],
      "events": events()})
""",
    )
    status, body = out["sent"]
    assert status == 200, body
    assert body["embeddings"] == {"float": [[7.0, 1.0], [7.0, 3.0]]}
    assert "billed_units" not in body["meta"]
    ((path, upstream),) = out["BC"]
    assert path.endswith("/model/cohere.embed-v4%3A0/invoke")
    assert upstream == {
        "input_type": "search_query",
        "texts": ["a", "bbb"],
        "truncate": "END",
        "output_dimension": 256,
    }
    refused = out["refused"]
    assert refused["max_tokens"][0] == 400
    assert "max_tokens" in refused["max_tokens"][1]["message"]
    assert refused["no_input_type"][0] == 400
    assert refused["no_input_type"][1]["message"].startswith("input_type is required")
    assert [(e["endpoint"], e["tokens_in"]) for e in out["events"][:1]] == [
        ("emb_bedrock_cohere", None)
    ]


def test_a_gemini_batch_in_groups_is_one_request_for_quota_cost_and_audit(tmp_path):
    out, _ = _go(
        tmp_path,
        """
mixed = {"requests": [req("emb_local", "a", outputDimensionality=3),
                      req("emb_local", "bb", outputDimensionality=4),
                      req("emb_local", "ccc", outputDimensionality=3)]}
sent = {"ok": gemini("emb_local", mixed)}
UP["L"].mode = lambda b: "500" if b.get("dimensions") == 4 else "ok"
sent["later_fails"] = gemini("emb_local", mixed)
UP["L"].mode = "ok"
sent["gemini"] = gemini("emb_gemini", {"requests": [
    req("emb_gemini", "q", taskType="RETRIEVAL_QUERY"),
    req("emb_gemini", "dd", taskType="RETRIEVAL_DOCUMENT", title="T"),
    req("emb_gemini", "q2", taskType="RETRIEVAL_QUERY")]})
ledger = {e: [v.requests, v.tokens_in, v.cost_usd, v.unpriced]
          for (p, e), v in server.app.state.ledger.snapshot().items()}
emit({"sent": sent, "events": events(), "ledger": ledger,
      "L": [h[2] for h in UP["L"].hits], "GE": [h[2] for h in UP["GE"].hits]})
""",
    )
    sent, events = out["sent"], out["events"]
    assert sent["ok"][0] == 200, sent["ok"]
    assert [e["values"] for e in sent["ok"][1]["embeddings"]] == [
        [0.0, 1.0, 0.5],
        [0.0, 2.0, 0.5],
        [1.0, 3.0, 0.5],
    ]
    assert sent["later_fails"][0] == 502
    assert set(sent["later_fails"][1]) == {"error"}
    assert [(b["input"], b["dimensions"]) for b in out["L"]] == [
        (["a", "ccc"], 3),
        (["bb"], 4),
        (["a", "ccc"], 3),
        (["bb"], 4),
    ]
    # One audit event per client request, its tokens and cost the sum of
    # every call it made: also when a later call failed.
    served, failed, grouped = events
    assert (served["outcome"], served["tokens_in"]) == ("served", 3)
    assert served["cost_usd"] == pytest.approx(3 * 2.0 / 1e6)
    assert (failed["outcome"], failed["reason"], failed["tokens_in"]) == (
        "failed",
        "provider_error",
        2,
    )
    assert failed["cost_usd"] == pytest.approx(2 * 2.0 / 1e6)
    assert out["ledger"]["emb_local"] == [2, 5, pytest.approx(5 * 2.0 / 1e6), 0]
    # Gemini fields per group, vectors back in request order.
    assert sent["gemini"][0] == 200, sent["gemini"]
    assert [
        (
            [r["content"]["parts"][0]["text"] for r in b["requests"]],
            {(r.get("taskType"), r.get("title")) for r in b["requests"]},
        )
        for b in out["GE"]
    ] == [
        (["q", "q2"], {("RETRIEVAL_QUERY", None)}),
        (["dd"], {("RETRIEVAL_DOCUMENT", "T")}),
    ]
    assert [e["values"] for e in sent["gemini"][1]["embeddings"]] == [
        [8.0, 0.0],
        [8.0, 0.0],
        [8.0, 1.0],
    ]
    assert (grouped["endpoint"], grouped["tokens_in"]) == ("emb_gemini", None)
