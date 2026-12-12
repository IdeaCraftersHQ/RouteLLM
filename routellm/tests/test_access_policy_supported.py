"""Access-policy scenarios S1-S11 expressed with config that exists today.

What exists: class policy `principals.<name>.{classes,projects}`, class
`reach`/`tiers`, `policy_routing` policies (`tiers`, `deny_tags`,
`allow_tags`, `data_class` floor, `default_policy`), per-endpoint
`extra`, endpoint tags for provider and credential, `egress_gates`.
In this mechanism a "group" is a principal (one key), a "layer" is a
routing policy the caller selects with a header, and each policy is a
flat, self-contained list. It stays valid beside `access:`; the same
scenarios on `access:` layers are in `test_access_policy_layers.py`, and
what `access:` still lacks is in `test_access_policy_gaps.py`.
"""

import pytest

from routellm.tests.access_policy_world import (
    CLOUD_TIERS,
    ENDPOINTS,
    LOCAL_TIERS,
    TIERS,
    classes,
    routing,
    run,
)

pytestmark = pytest.mark.slow


def world(
    tmp_path, body, *, policies, rules, principals, a=None, c=None, expect_ok=True, gates=(), **kw
):
    """Run `body` in the shared world with these routing policies and principals."""
    return run(
        tmp_path,
        body,
        endpoints=ENDPOINTS,
        tiers=TIERS,
        policy={
            "classes": classes(a=a or LOCAL_TIERS, c=c or LOCAL_TIERS + CLOUD_TIERS),
            "principals": principals,
        },
        config={
            "policy_routing": routing(policies, rules),
            **({"egress_gates": list(gates)} if gates else {}),
        },
        expect_ok=expect_ok,
        **kw,
    )


ALL_CLASSES = ["a", "b", "c"]

# --- S1: receipt OCR, class A, service layer allows local OCR -----------------------------------


S1_POLICIES = {
    "default": {"tiers": ["general"]},
    "svc-receipts": {"data_class": "a", "tiers": ["general", "ocr"]},
}


def test_s1_service_allowed_local_ocr_routes_local_and_nobody_else_reaches_it(tmp_path):
    out = world(
        tmp_path,
        """
ok = post("svc-receipts", "auto", cls="a", project="svc-receipts")
a_hits = hits(); reset()
stranger = post("walkin", "ocr")                       # default layer: no OCR tier
spoof = post("walkin", "auto", project="svc-receipts")  # a layer the caller may not select
emit({"ok": ok.status_code, "hits": a_hits, "stranger": stranger.status_code,
      "spoof": spoof.status_code, "after": hits()})
""",
        policies=S1_POLICIES,
        rules=[("svc-receipts", "ocr")],
        principals={
            "svc-receipts": {"classes": ["a"], "projects": ["svc-receipts"]},
            "walkin": {"classes": ["c"]},
        },
    )
    assert out["ok"] == 200 and out["hits"] == {"ocr_local": 1}
    assert out["stranger"] == 403 and out["spoof"] == 403 and out["after"] == {}


def test_s1_local_down_never_falls_back_to_an_external_ocr(tmp_path):
    out = world(
        tmp_path,
        """
fakes["ocr_local"].mode = "500"
down = post("svc-receipts", "auto", cls="a", project="svc-receipts")
ext = post("svc-receipts", "ocr_ext", cls="a", project="svc-receipts")  # class A: no cloud tier
emit({"down": down.status_code, "ext": ext.status_code, "hits": hits()})
""",
        policies={**S1_POLICIES, "svc-receipts": {"data_class": "a", "tiers": ["ocr", "ocr_ext"]}},
        rules=[("svc-receipts", "ocr")],
        principals={"svc-receipts": {"classes": ["a"], "projects": ["svc-receipts"]}},
    )
    assert out["down"] == 502  # upstream failure surfaced; no other class is tried
    assert out["ext"] == 403
    assert "ocr_cloud" not in out["hits"]


# --- S2 / S3: image generation per group, credential, quality, class ceiling ---------------------

IMG_POLICIES = {
    "default": {"tiers": ["general"]},
    "sales": {"tiers": ["general", "img_sales"]},
    "hr": {"tiers": ["general", "img_hr"]},
}
IMG_RULES = [("sales", "img_sales"), ("hr", "img_hr")]
IMG_PRINCIPALS = {
    "sales": {"classes": ["c"], "projects": ["sales"]},
    "hr": {"classes": ["a", "c"], "projects": ["hr"]},
    "walkin": {"classes": ["c"]},
}


def test_s2_sales_image_goes_through_openai_marketing_credential_at_high_quality(tmp_path):
    out = world(
        tmp_path,
        """
ok = post("sales", "auto", project="sales")
mine = {"hits": hits(), "auth": auth("img_hi"), "body": sent("img_hi")}
reset()
other = post("walkin", "img_sales")               # a tier outside the default layer
emit({"ok": ok.status_code, **mine, "other": other.status_code, "after": hits()})
""",
        policies=IMG_POLICIES,
        rules=IMG_RULES,
        principals=IMG_PRINCIPALS,
    )
    assert out["ok"] == 200 and out["hits"] == {"img_hi": 1}
    assert out["auth"] == ["Bearer sk-openai-marketing"]
    assert out["body"][0]["quality"] == "high"
    assert out["other"] == 403 and out["after"] == {}


def test_s3_hr_image_is_medium_quality_and_class_a_is_refused_by_the_ceiling(tmp_path):
    out = world(
        tmp_path,
        """
ok = post("hr", "auto", project="hr")
mine = {"hits": hits(), "auth": auth("img_med"), "body": sent("img_med")}
reset()
secret = post("hr", "auto", cls="a", project="hr")   # allowed tier, class A: cloud is out of reach
emit({"ok": ok.status_code, **mine, "secret": secret.status_code, "after": hits()})
""",
        policies=IMG_POLICIES,
        rules=IMG_RULES,
        principals=IMG_PRINCIPALS,
    )
    assert out["ok"] == 200 and out["hits"] == {"img_med": 1}
    assert out["auth"] == ["Bearer sk-openai-main"]
    assert out["body"][0]["quality"] == "medium"
    assert out["secret"] == 403 and out["after"] == {}


# --- S4: caller selects one of several layers; nothing merges them ------------------------------

S4_POLICIES = {
    "default": {"tiers": ["general"]},
    "interns": {"tiers": ["general"]},  # no openai tier = openai denied
    "sales": {"tiers": ["general", "img_sales"]},
}


def test_s4_a_member_of_two_groups_gets_whichever_layer_the_caller_names(tmp_path):
    out = world(
        tmp_path,
        """
via_interns = post("interns", "auto", project="interns")
a = hits(); reset()
via_sales = post("interns", "auto", project="sales")
emit({"via_interns": via_interns.status_code, "a": a,
      "via_sales": via_sales.status_code, "b": hits()})
""",
        policies=S4_POLICIES,
        rules=[("sales", "img_sales"), ("interns", "general")],
        principals={"interns": {"classes": ["c"], "projects": ["interns", "sales"]}},
    )
    assert out["via_interns"] == 200 and out["a"] == {"gen_local": 1}
    assert out["via_sales"] == 200 and out["b"] == {"img_hi": 1}


# --- S5: per-principal model params through per-endpoint `extra` ---------------------------------


def test_s5_params_per_principal_by_endpoint_with_the_request_able_to_override(tmp_path):
    out = world(
        tmp_path,
        """
post("finance", "auto", project="finance")
post("bob", "auto", project="finance")
post("alice", "auto", project="fin-alice")
r = post("finance", "auto", project="finance", body={"temperature": 1.0})
emit({"group": sent("fin_group"), "user": sent("fin_user"), "status": r.status_code})
""",
        policies={
            "default": {"tiers": ["general"]},
            "finance": {"tiers": ["general", "fin_grp"]},
            "fin-alice": {"tiers": ["general", "fin_usr"]},
        },
        rules=[("finance", "fin_grp"), ("fin-alice", "fin_usr")],
        principals={
            "finance": {"classes": ["c"], "projects": ["finance"]},
            "proxy/bob": {"classes": ["c"], "projects": ["finance"]},
            "proxy/alice": {"classes": ["c"], "projects": ["fin-alice"]},
        },
    )
    group, user = out["group"], out["user"]
    assert [b.get("temperature") for b in group] == [0.4, 0.4, 1.0]  # request wins: no `final`
    assert [(b.get("temperature"), b.get("max_tokens")) for b in user] == [(0.2, 16000)]


# --- S6 / S11: credentials of one provider ------------------------------------------------------

CRED_POLICIES = {
    "default": {"tiers": ["general", "or_pair"], "deny_tags": ["cred:evals"]},
    "engineering": {"tiers": ["general", "or_pair"]},
}


def test_s6_s11_denying_one_credential_leaves_only_the_other_in_use(tmp_path):
    out = world(
        tmp_path,
        """
post("walkin", "or_pair")
a = hits(); b = auth("or_main")
reset()
post("engineering", "or_pair", project="engineering")
emit({"default": a, "default_auth": b, "eng": hits(), "eng_auth": auth("or_evals")})
""",
        policies=CRED_POLICIES,
        rules=[],
        principals={
            "walkin": {"classes": ["c"]},
            "engineering": {"classes": ["c"], "projects": ["engineering"]},
        },
    )
    assert out["default"] == {"or_main": 1}
    assert out["default_auth"] == ["Bearer sk-or-main"]
    assert out["eng"] == {"or_evals": 1}
    assert out["eng_auth"] == ["Bearer sk-or-evals"]


def test_s11_one_model_behind_two_credentials_follows_the_denied_one(tmp_path):
    out = world(
        tmp_path,
        """
post("hr", "img_pair", project="hr")
a = hits(); b = auth("img_main")
reset()
post("sales", "img_pair", project="sales")
emit({"hr": a, "hr_auth": b, "sales": hits(), "sales_auth": auth("img_mkt")})
""",
        policies={
            "default": {"tiers": ["general"]},
            "hr": {"tiers": ["general", "img_pair"], "deny_tags": ["cred:marketing"]},
            "sales": {"tiers": ["general", "img_pair"]},
        },
        rules=[("hr", "img_pair"), ("sales", "img_pair")],
        principals={
            "hr": {"classes": ["c"], "projects": ["hr"]},
            "sales": {"classes": ["c"], "projects": ["sales"]},
        },
    )
    assert out["hr"] == {"img_main": 1} and out["hr_auth"] == ["Bearer sk-openai-main"]
    assert out["sales"] == {"img_mkt": 1} and out["sales_auth"] == ["Bearer sk-openai-marketing"]


def test_provider_deny_by_tag_removes_every_credential_of_it(tmp_path):
    out = world(
        tmp_path,
        """
r = post("walkin", "or_pair")
emit({"status": r.status_code, "hits": hits()})
""",
        policies={
            "default": {"tiers": ["general", "or_pair"], "deny_tags": ["provider:openrouter"]},
        },
        rules=[],
        principals={"walkin": {"classes": ["c"]}},
    )
    assert out["status"] == 403 and out["hits"] == {}


# --- S7 / rule 6: ceilings stand above every layer ----------------------------------------------


def test_s7_user_layer_allows_a_public_provider_class_c_only(tmp_path):
    out = world(
        tmp_path,
        """
c = post("alice", "auto", cls="c", project="alice")
h1 = hits(); reset()
a = post("alice", "auto", cls="a", project="alice")
emit({"c": c.status_code, "h1": h1, "a": a.status_code, "h2": hits()})
""",
        policies={
            "default": {"tiers": ["general"]},
            "alice": {"tiers": ["general", "img_pair"]},
        },
        rules=[("alice", "img_pair")],
        principals={"proxy/alice": {"classes": ["a", "c"], "projects": ["alice"]}},
    )
    assert out["c"] == 200 and out["h1"] == {"img_mkt": 1}
    assert out["a"] == 403 and out["h2"] == {}


def test_a_layer_cannot_widen_a_class_past_its_reach_it_stops_startup(tmp_path):
    result = world(
        tmp_path,
        "emit({})",
        policies={"default": {"tiers": ["general"]}},
        rules=[],
        principals={"walkin": {"classes": ["a"]}},
        a=[*LOCAL_TIERS, "img_pair"],  # class A listing a cloud tier
        expect_ok=False,
    )
    assert result.returncode != 0
    assert "class 'a'" in result.stderr and "'cloud'" in result.stderr


# --- S10: a principal with no group, and automations, take the default layer --------------------


def test_s10_walk_in_user_and_unknown_project_header_resolve_the_default_layer(tmp_path):
    out = world(
        tmp_path,
        """
plain = post("walkin", "auto")
unknown = post("walkin", "auto", project="nobody-knows")
claimed = post("walkin", "auto", project="sales")
emit({"plain": plain.status_code, "unknown": unknown.status_code,
      "claimed": claimed.status_code, "hits": hits()})
""",
        policies={
            "default": {"tiers": ["general"]},
            "sales": {"tiers": ["general", "img_sales"]},
        },
        rules=[("sales", "img_sales")],
        principals={"walkin": {"classes": ["c"]}},
    )
    assert out["plain"] == 200 and out["unknown"] == 200
    assert out["claimed"] == 403  # `sales` is not in walkin's projects
    assert out["hits"] == {"gen_local": 2}
