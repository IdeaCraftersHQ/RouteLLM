"""The Cohere and Gemini embedding routes run the `/v1/embeddings` pipeline, in the real app.

Same subprocess harness as `test_embeddings_server.py`. Two more
endpoints sit on fakes that answer in a provider's own shape: a Cohere
model and a Gemini model, so what only that provider honours
(`input_type`, `taskType`, `title`, ...) can be seen reaching it.
"""

import json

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
bare = cohere({"model": "emb_cohere", "texts": ["a"]})
emit({"sent": sent, "bare": bare, "CO": [h[2] for h in UP["CO"].hits], "events": events()})
""",
    )
    status, body = out["sent"]
    assert status == 200, body
    assert body["embeddings"] == {"float": [[9.0, 1.0], [9.0, 3.0]]}
    assert body["meta"]["billed_units"] == {"input_tokens": 11}
    first, bare = out["CO"]
    assert first == {
        "model": "embed-v4.0",
        "texts": ["a", "bbb"],
        "input_type": "search_query",
        "truncate": "START",
        "max_tokens": 64,
        "output_dimension": 256,
    }
    # No input_type from the client: litellm sends its own default to a Cohere model.
    assert out["bare"][0] == 200 and bare["input_type"] == "search_document"
    served = out["events"][0]
    assert (served["endpoint"], served["tokens_in"]) == ("emb_cohere", 11)
    assert served["cost_usd"] == pytest.approx(11 * 1.0 / 1e6)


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
    "decode": gemini("emb_local", {"requests": [req("emb_local", "x", title="A"),
                                                req("emb_local", "y", title="B")]}),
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


def test_gemini_fields_reach_a_gemini_upstream_and_usage_is_what_the_gateway_got(tmp_path):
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
    # The fake Gemini answer carries no usage; what the gateway recorded
    # (litellm's own count) is in the audit, and the answer repeats it as is.
    served = out["events"][0]
    assert served["endpoint"] == "emb_gemini"
    tokens = served["tokens_in"]
    assert body.get("usageMetadata", {}).get("promptTokenCount") == (tokens or None)
    assert json.dumps(body).count("promptTokenCount") <= 1
