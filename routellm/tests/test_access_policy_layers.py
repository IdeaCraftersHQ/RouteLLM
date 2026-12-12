"""Access-policy scenarios S1-S11 and rules 1-8 on the `access:` layers, end to end.

Every case boots the real app (`create_app`) against counting fake upstreams
with the real `next` syntax: `credentials:` units, `access:` layers
(`default` -> `groups` | `fallback` -> `users` | `services`), `final`,
budgets, `params`. Image and OCR scenarios go through the gated routes
`/v1/images/generations` and `/v1/ocr`; chat scenarios through
`/v1/chat/completions`. Names are generic.

Where `next` behaves differently from the wanted model, the pinned
behaviour and the strict xfail live in `test_access_policy_gaps.py`.
"""

import json
import time

import pytest

from routellm.tests.access_policy_world import (
    CREDENTIALS,
    NEXT_ALL,
    NEXT_ENDPOINTS,
    NEXT_LOCAL,
    NEXT_TIERS,
    access_run,
    classes,
    run,
    sha,
)

pytestmark = pytest.mark.slow

GROUPED = {n: [n] for n in ("sales", "hr", "interns", "engineering", "finance")}

# --- S1: receipt OCR service ---------------------------------------------------------------------

OCR_ONLY_FOR_SERVICE = {
    "default": {"deny": {"models": ["ocr_local", "ocr_cloud"]}},
    "services": {"svc-receipts": {"allow": {"models": ["ocr_local"]}}},
}


def test_s1_service_layer_reaches_local_ocr_by_identity_and_nobody_else_does(tmp_path):
    out = access_run(
        tmp_path,
        """
ok = ocr("svc-receipts", "ocr_local", cls="a")
mine = {"hits": hits(), "auth": auth("ocr_local")}
reset()
stranger = ocr("walkin", "ocr_local")
emit({"ok": ok.status_code, **mine, "stranger": stranger.status_code, "after": hits()})
""",
        OCR_ONLY_FOR_SERVICE,
        kinds={"svc-receipts": "service"},
    )
    assert out["ok"] == 200 and out["hits"] == {"ocr_local": 1}
    assert out["stranger"] == 403 and out["after"] == {}


def test_s1_local_down_never_falls_back_to_the_external_ocr(tmp_path):
    out = access_run(
        tmp_path,
        """
fakes["ocr_local"].mode = "500"
down = ocr("svc-receipts", "ocr_local", cls="a")
ext = ocr("svc-receipts", "ocr_cloud", cls="a")      # class A never reaches the cloud
emit({"down": down.status_code, "ext": ext.status_code, "hits": hits()})
""",
        {"services": {"svc-receipts": {"allow": {"models": ["ocr_local", "ocr_cloud"]}}}},
        kinds={"svc-receipts": "service"},
    )
    assert out["down"] == 502 and out["ext"] == 403
    assert "ocr_cloud" not in out["hits"]


def test_s1_a_service_named_user_key_does_not_take_the_service_layer(tmp_path):
    out = access_run(
        tmp_path,
        """
r = ocr("svc-receipts", "ocr_local", cls="a")
emit({"status": r.status_code, "hits": hits()})
""",
        OCR_ONLY_FOR_SERVICE,
        kinds={"svc-receipts": "user"},
    )
    assert out["status"] == 403 and out["hits"] == {}


def test_s1_a_key_without_a_kind_stops_startup_and_names_its_principal(tmp_path):
    result = access_run(
        tmp_path,
        "emit({})",
        OCR_ONLY_FOR_SERVICE,
        keys_extra=f'  - key_sha256: "{sha("sk-nokind")}"\n    principal: nokind-bot\n',
        expect_ok=False,
    )
    assert result.returncode != 0
    assert "nokind-bot" in result.stderr and "kind" in result.stderr


def test_s1_service_key_from_the_rotatable_store_takes_its_service_layer(tmp_path):
    from routellm.service_keys import ServiceKeyStore

    db = tmp_path / "keys" / "service_keys.db"
    db.parent.mkdir(mode=0o700)
    store = ServiceKeyStore(db)
    token, _ = store.issue("svc-receipts")
    store.close()
    out = access_run(
        tmp_path,
        f"""
ok = ocr(None, "ocr_local", cls="a", token={token!r})
emit({{"ok": ok.status_code, "hits": hits()}})
""",
        OCR_ONLY_FOR_SERVICE,
        config={
            "auth": {"keys_file": str(tmp_path / "keys.yaml"), "service_keys_db": str(db)},
        },
    )
    assert out["ok"] == 200 and out["hits"] == {"ocr_local": 1}


# --- S2 / S3: image generation by group: credential, quality, pool, ceiling ------------------------

IMG_LAYERS = {
    "default": {"deny": {"credentials": ["openai/marketing", "openai/main"]}},
    "groups": {
        "sales": {
            "allow": {"credentials": ["openai/marketing"]},
            "params": {"quality": "high"},
        },
        "hr": {
            "allow": {"credentials": ["openai/main"]},
            "params": {"quality": "medium"},
        },
    },
}


def test_s2_s3_each_group_images_use_their_credential_and_quality_on_one_model(tmp_path):
    out = access_run(
        tmp_path,
        """
s = img("sales", "img_two"); sa = auth("img_two"); sb = sent("img_two"); reset()
h = img("hr", "img_two"); ha = auth("img_two"); hb = sent("img_two"); reset()
w = img("walkin", "img_two")
emit({"s": s.status_code, "sa": sa, "sq": sb[0]["quality"],
      "h": h.status_code, "ha": ha, "hq": hb[0]["quality"],
      "w": w.status_code, "after": hits()})
""",
        IMG_LAYERS,
        groups=GROUPED,
    )
    assert (out["s"], out["sa"], out["sq"]) == (200, ["Bearer sk-openai-marketing"], "high")
    assert (out["h"], out["ha"], out["hq"]) == (200, ["Bearer sk-openai-main"], "medium")
    assert out["w"] == 403 and out["after"] == {}


def test_s2_quality_is_a_default_the_client_overrides_unless_the_layer_locks_it(tmp_path):
    soft = access_run(
        tmp_path,
        'img("sales", "img_hi", quality="low"); emit({"q": sent("img_hi")[0]["quality"]})',
        {"groups": {"sales": {"params": {"quality": "high"}}}},
        groups=GROUPED,
    )
    locked = access_run(
        tmp_path,
        'img("sales", "img_hi", quality="low"); emit({"q": sent("img_hi")[0]["quality"]})',
        {"groups": {"sales": {"params": {"quality": "high"}, "final": ["params.quality"]}}},
        groups=GROUPED,
    )
    assert soft["q"] == "low" and locked["q"] == "high"


def test_s3_hr_class_a_image_is_refused_by_the_ceiling_whatever_the_layer_allows(tmp_path):
    out = access_run(
        tmp_path,
        """
r = img("hr", "img_two", cls="a")
emit({"status": r.status_code, "hits": hits()})
""",
        {"groups": {"hr": {"allow": {"providers": ["*"], "credentials": ["*"]}, "final": True}}},
        groups=GROUPED,
    )
    assert out["status"] == 403 and out["hits"] == {}


def test_s2_s3_a_final_pool_in_usd_stops_its_group_and_not_the_other(tmp_path):
    # per_image 0.04: 0.04, 0.08 admitted; the 3rd lands at 0.12 >= 0.10; the 4th is refused.
    out = access_run(
        tmp_path,
        """
sales = [img("sales", "img_two").status_code for _ in range(4)]
hr = [img("hr", "img_two").status_code for _ in range(2)]
last = img("sales", "img_two")
emit({"sales": sales, "hr": hr, "code": last.json().get("code")})
""",
        {
            "groups": {
                "sales": {"budget": {"usd": 0.10, "final": True}},
                "hr": {"budget": {"usd": 0.10, "final": True}},
            },
        },
        groups=GROUPED,
    )
    assert out["sales"] == [200, 200, 200, 429] and out["hr"] == [200, 200]
    assert out["code"] == "quota_group_budget"


# --- budget backstop: a usd budget cannot let unpriceable traffic through ----------------------------


def test_a_usd_only_budget_refuses_an_endpoint_that_states_no_price(tmp_path):
    out = access_run(
        tmp_path,
        """
local = post("sales", "general")
priced = post("sales", "cheap_dear")
emit({"local": local.status_code, "body": local.json(), "priced": priced.status_code,
      "hits": hits()})
""",
        {"groups": {"sales": {"budget": {"usd": 0.01, "final": True}}}},
        groups=GROUPED,
    )
    assert out["local"] == 403 and out["priced"] == 200
    assert out["hits"] == {"chat_cheap": 1}  # the unpriced local model never saw the request
    assert "access:budget_unpriced" in json.dumps(out["body"])


def test_a_requests_limit_beside_usd_counts_the_unpriced_traffic(tmp_path):
    out = access_run(
        tmp_path,
        'emit({"c": [post("sales", "general").status_code for _ in range(4)]})',
        {"groups": {"sales": {"budget": {"usd": 0.01, "requests": 2, "final": True}}}},
        groups=GROUPED,
    )
    assert out["c"] == [200, 200, 429, 429]


def test_a_free_endpoint_is_not_held_to_a_usd_only_budget(tmp_path):
    endpoints = {**NEXT_ENDPOINTS, "gen_local": {**NEXT_ENDPOINTS["gen_local"], "free": True}}
    out = access_run(
        tmp_path,
        'emit({"c": [post("sales", "general").status_code for _ in range(3)]})',
        {"groups": {"sales": {"budget": {"usd": 0.01}}}},
        groups=GROUPED,
        endpoints=endpoints,
    )
    assert out["c"] == [200, 200, 200]


# --- S4: one principal, several groups ---------------------------------------------------------------

INTERN_SALES = {
    "interns": {"deny": {"providers": ["openai"]}},
    "sales": {"allow": {"providers": ["openai"]}},
}


def test_s4_intern_in_interns_and_sales_allow_wins_across_groups(tmp_path):
    out = access_run(
        tmp_path,
        'r = img("interns", "img_hi"); emit({"s": r.status_code, "hits": hits()})',
        {"groups": INTERN_SALES},
        groups={"interns": ["interns", "sales"]},
    )
    assert out["s"] == 200 and out["hits"] == {"img_hi": 1}


def test_s4_the_same_intern_without_the_sales_group_is_denied(tmp_path):
    out = access_run(
        tmp_path,
        'r = img("interns", "img_hi"); emit({"s": r.status_code, "hits": hits()})',
        {"groups": INTERN_SALES},
        groups={"interns": ["interns"]},
    )
    assert out["s"] == 403 and out["hits"] == {}


def test_s4_a_final_deny_in_one_group_beats_the_allow_of_the_other(tmp_path):
    layers = {
        "interns": {"deny": {"providers": ["openai"]}, "final": ["deny.providers"]},
        "sales": {"allow": {"providers": ["openai"]}},
    }
    out = access_run(
        tmp_path,
        'r = img("interns", "img_hi"); emit({"s": r.status_code, "hits": hits()})',
        {"groups": layers},
        groups={"interns": ["interns", "sales"]},
    )
    assert out["s"] == 403 and out["hits"] == {}


def test_s4_groups_come_from_the_oidc_groups_claim_and_the_user_layer_from_the_oid(tmp_path):
    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa
    from jwt.algorithms import RSAAlgorithm

    issuer, audience = "https://idp.example.test/v2.0", "routellm-gateway"
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = {**json.loads(RSAAlgorithm.to_jwk(priv.public_key())), "kid": "k1", "use": "sig"}
    jwks = tmp_path / "jwks.json"
    jwks.write_text(json.dumps({"keys": [jwk]}))

    def token(oid, groups):
        claims = {
            "iss": issuer,
            "aud": audience,
            "oid": oid,
            "exp": int(time.time()) + 300,
            "groups": groups,
        }
        return jwt.encode(claims, priv, algorithm="RS256", headers={"kid": "k1"})

    both, only = (
        token("oid-intern", ["gid-interns", "gid-sales"]),
        token("oid-plain", ["gid-interns"]),
    )
    out = access_run(
        tmp_path,
        f"""
a = img(None, "img_hi", token={both!r}); h1 = hits(); reset()
b = img(None, "img_hi", token={only!r})
emit({{"both": a.status_code, "h1": h1, "only": b.status_code, "h2": hits()}})
""",
        {"groups": INTERN_SALES},
        principals=["oid-intern", "oid-plain"],
        config={
            "auth": {
                "keys_file": str(tmp_path / "keys.yaml"),
                "oidc": {
                    "issuer": issuer,
                    "audience": audience,
                    "jwks_file": str(jwks),
                    "group_ids": {"gid-interns": "interns", "gid-sales": "sales"},
                },
            }
        },
    )
    assert out["both"] == 200 and out["h1"] == {"img_hi": 1}
    assert out["only"] == 403 and out["h2"] == {}


def test_rule3_allow_wins_over_deny_within_one_layer_and_a_lower_deny_beats_an_upper_allow(
    tmp_path,
):
    out = access_run(
        tmp_path,
        """
same = img("walkin", "img_hi"); a = hits(); reset()
lower = img("sales", "img_hi")
emit({"same": same.status_code, "a": a, "lower": lower.status_code, "after": hits()})
""",
        {
            "default": {"allow": {"providers": ["openai"]}},
            "groups": {"sales": {"deny": {"providers": ["openai"]}}},
            "users": {
                "walkin": {"allow": {"providers": ["openai"]}, "deny": {"providers": ["openai"]}}
            },
        },
        groups={"sales": ["sales"]},
    )
    assert out["same"] == 200 and out["a"] == {"img_hi": 1}
    assert out["lower"] == 403 and out["after"] == {}


# --- S5: params per group and per user on one model ---------------------------------------------------


def test_s5_user_params_override_the_group_params_key_by_key(tmp_path):
    out = access_run(
        tmp_path,
        """
post("finance", "general"); post("walkin", "general")
emit({"bodies": sent("gen_local")})
""",
        {
            "groups": {"finance": {"params": {"temperature": 0.4, "top_p": 0.8}}},
            "users": {"walkin": {"params": {"temperature": 0.2, "max_tokens": 16000}}},
        },
        groups={"finance": ["finance"], "walkin": ["finance"]},
    )
    group, user = out["bodies"]
    assert (group["temperature"], group["top_p"]) == (0.4, 0.8) and "max_tokens" not in group
    assert (user["temperature"], user["top_p"], user["max_tokens"]) == (0.2, 0.8, 16000)


def test_s5_a_locked_group_param_cannot_be_changed_by_user_or_request(tmp_path):
    out = access_run(
        tmp_path,
        """
post("walkin", "general", body={"temperature": 1.0})
emit({"bodies": sent("gen_local")})
""",
        {
            "groups": {
                "finance": {"params": {"temperature": 0.4}, "final": ["params.temperature"]}
            },
            "users": {"walkin": {"params": {"temperature": 0.9}}},
        },
        groups={"walkin": ["finance"]},
    )
    assert out["bodies"][0]["temperature"] == 0.4


def test_rule8_a_layer_param_overrides_the_catalogue_endpoint_param(tmp_path):
    endpoints = {
        **NEXT_ENDPOINTS,
        "gen_local": {**NEXT_ENDPOINTS["gen_local"], "extra": {"temperature": 0.4}},
    }
    out = access_run(
        tmp_path,
        'post("walkin", "general"); post("sales", "general"); emit({"t": [b.get("temperature") for b in sent("gen_local")]})',
        {"groups": {"sales": {"params": {"temperature": 0.9}}}},
        groups={"sales": ["sales"]},
        endpoints=endpoints,
    )
    assert out["t"] == [0.4, 0.9]


# --- S6 / S11: credentials of one provider -------------------------------------------------------------


def test_s6_group_allow_overrides_the_default_deny_of_a_credential(tmp_path):
    out = access_run(
        tmp_path,
        """
post("walkin", "or_pair"); a = hits(); reset()
post("engineering", "or_pair"); emit({"others": a, "eng": hits(), "auth": auth("or_evals")})
""",
        {
            "default": {"deny": {"credentials": ["openrouter/evals"]}},
            "groups": {"engineering": {"allow": {"credentials": ["openrouter/evals"]}}},
        },
        groups=GROUPED,
    )
    assert out["others"] == {"or_main": 1} and out["eng"] == {"or_evals": 1}
    assert out["auth"] == ["Bearer sk-or-evals"]


def test_s6_a_final_default_deny_holds_against_every_group(tmp_path):
    out = access_run(
        tmp_path,
        'post("engineering", "or_pair"); emit({"eng": hits()})',
        {
            "default": {
                "deny": {"credentials": ["openrouter/evals"]},
                "final": ["deny.credentials"],
            },
            "groups": {"engineering": {"allow": {"credentials": ["openrouter/evals"]}}},
        },
        groups=GROUPED,
    )
    assert out["eng"] == {"or_main": 1}


def test_s6_a_final_list_entry_holds_while_its_siblings_stay_overridable(tmp_path):
    out = access_run(
        tmp_path,
        """
eng = post("engineering", "or_pair")
mine = hits()
reset()
walkin = post("walkin", "or_pair")
emit({"eng": eng.status_code, "hits": mine, "walkin": walkin.status_code})
""",
        {
            "default": {
                "deny": {
                    "credentials": [{"id": "openrouter/evals", "final": True}, "openrouter/main"]
                }
            },
            "groups": {
                "engineering": {"allow": {"credentials": ["openrouter/evals", "openrouter/main"]}}
            },
        },
        groups=GROUPED,
    )
    # evals stays denied for the group that allows both; main was freed by it.
    assert (out["eng"], out["hits"]) == (200, {"or_main": 1})
    assert out["walkin"] == 403


def test_s11_one_model_behind_two_credentials_follows_the_allowed_one(tmp_path):
    out = access_run(
        tmp_path,
        """
img("hr", "img_two"); a = auth("img_two"); reset()
img("sales", "img_two"); emit({"hr": a, "sales": auth("img_two")})
""",
        {
            "groups": {
                "hr": {"deny": {"credentials": ["openai/marketing"]}},
                "sales": {"deny": {"credentials": ["openai/main"]}},
            }
        },
        groups=GROUPED,
    )
    assert out["hr"] == ["Bearer sk-openai-main"] and out["sales"] == ["Bearer sk-openai-marketing"]


def test_s11_denying_both_credentials_or_the_provider_refuses_the_model(tmp_path):
    both = access_run(
        tmp_path,
        'r = img("walkin", "img_two"); emit({"s": r.status_code, "hits": hits()})',
        {"default": {"deny": {"credentials": ["openai/marketing", "openai/main"]}}},
    )
    provider = access_run(
        tmp_path,
        'r = img("walkin", "img_two"); emit({"s": r.status_code, "hits": hits()})',
        {"default": {"deny": {"providers": ["openai"]}}},
    )
    assert both["s"] == 403 and both["hits"] == {}
    assert provider["s"] == 403 and provider["hits"] == {}


# --- S7 / rule 6: ceilings stand above every layer ----------------------------------------------------

EVERYTHING = {
    "allow": {"providers": ["*"], "credentials": ["*"], "models": ["*"], "classes": ["*"]}
}


def test_s7_a_final_allow_everything_layer_still_meets_the_class_ceiling(tmp_path):
    out = access_run(
        tmp_path,
        """
c = chat_as(K["walkin"], "chat_cloud", cls="c"); h1 = hits(); reset()
a = chat_as(K["walkin"], "chat_cloud", cls="a"); h2 = hits(); reset()
i = img("walkin", "img_hi", cls="a"); o = ocr("walkin", "ocr_cloud", cls="a")
emit({"c": c.status_code, "h1": h1, "a": a.status_code, "h2": h2,
      "img": i.status_code, "ocr": o.status_code, "after": hits()})
""",
        {"users": {"walkin": {**EVERYTHING, "final": True}}},
    )
    assert out["c"] == 200 and out["h1"] == {"gen_cloud": 1}
    assert (out["a"], out["img"], out["ocr"]) == (403, 403, 403) and out["after"] == {}


def test_s7_a_layer_can_only_narrow_what_the_class_allows(tmp_path):
    out = access_run(
        tmp_path,
        'r = chat_as(K["walkin"], "general", cls="a"); emit({"s": r.status_code, "hits": hits()})',
        {"default": {"deny": {"classes": ["a"]}}},
    )
    assert out["s"] == 403 and out["hits"] == {}


def test_s7_a_class_listing_a_cloud_tier_for_class_a_stops_startup(tmp_path):
    result = run(
        tmp_path,
        "emit({})",
        endpoints=NEXT_ENDPOINTS,
        tiers=NEXT_TIERS,
        policy={"classes": classes(a=[*NEXT_LOCAL, "chat_cloud"], c=NEXT_ALL), "principals": {}},
        config={"credentials": CREDENTIALS, "access": {}},
        expect_ok=False,
    )
    assert result.returncode != 0 and "'cloud'" in result.stderr


# --- S8: group order ------------------------------------------------------------------------------------

PARAM_GROUPS = {
    "sales": {"params": {"temperature": 0.9}},
    "hr": {"params": {"temperature": 0.1}},
}


def _temperature(tmp_path, access, member_of):
    out = access_run(
        tmp_path,
        'post("walkin", "general"); emit({"t": sent("gen_local")[0]["temperature"]})',
        access,
        groups={"walkin": member_of},
    )
    return out["t"]


def test_s8_group_order_names_the_winner_whatever_order_the_key_lists_the_groups(tmp_path):
    for member_of in (["hr", "sales"], ["sales", "hr"]):
        assert (
            _temperature(
                tmp_path, {"group_order": ["sales", "hr"], "groups": PARAM_GROUPS}, member_of
            )
            == 0.9
        )
        assert (
            _temperature(
                tmp_path, {"group_order": ["hr", "sales"], "groups": PARAM_GROUPS}, member_of
            )
            == 0.1
        )


def test_s8_without_group_order_the_declaration_order_decides(tmp_path):
    assert _temperature(tmp_path, {"groups": PARAM_GROUPS}, ["hr", "sales"]) == 0.9


def test_s8_a_locked_param_beats_the_group_order(tmp_path):
    groups = {
        **PARAM_GROUPS,
        "hr": {"params": {"temperature": 0.1}, "final": ["params.temperature"]},
    }
    assert (
        _temperature(tmp_path, {"group_order": ["sales", "hr"], "groups": groups}, ["sales", "hr"])
        == 0.1
    )


# --- S9 / rule 5: budgets and pools -----------------------------------------------------------------------

POOLS = {
    "groups": {
        "sales": {"budget": {"requests": 2}},
        "hr": {"budget": {"requests": 2, "final": True}},
    },
    "users": {"sales": {"budget": {"requests": 3}}, "hr": {"budget": {"requests": 10}}},
}


def test_s9_a_pool_that_is_not_final_hands_over_to_the_own_budget_a_final_one_blocks(tmp_path):
    out = access_run(
        tmp_path,
        """
codes = lambda who, n: [post(who, "general").status_code for _ in range(n)]
emit({"sales": codes("sales", 4), "hr": codes("hr", 3)})
""",
        POOLS,
        groups=GROUPED,
    )
    assert out["sales"] == [200, 200, 200, 429]
    assert out["hr"] == [200, 200, 429]


def test_s9_the_refusals_name_their_cause(tmp_path):
    out = access_run(
        tmp_path,
        """
for _ in range(3): post("sales", "general")
for _ in range(2): post("hr", "general")
s, h = post("sales", "general"), post("hr", "general")
emit({"sales": s.json()["code"], "hr": h.json()["code"], "retry": "Retry-After" in h.headers})
""",
        POOLS,
        groups=GROUPED,
    )
    assert out == {"sales": "quota_budget", "hr": "quota_group_budget", "retry": True}


def test_rule5_spend_counts_against_the_user_and_each_group_pool(tmp_path):
    db = tmp_path / "quota.db"
    out = access_run(
        tmp_path,
        f"""
import sqlite3
for _ in range(3): post("sales", "general")
con = sqlite3.connect({str(db)!r})
emit({{"usage": con.execute("select principal, requests from usage").fetchall(),
      "pools": con.execute("select group_name, requests from group_usage order by 1").fetchall()}})
""",
        {
            "groups": {
                "sales": {"budget": {"requests": 10}},
                "interns": {"budget": {"requests": 10}},
            },
            "users": {"sales": {"budget": {"requests": 5}}},
        },
        groups={"sales": ["sales", "interns"]},
        config={"quota": {"path": str(db)}},
    )
    assert out["usage"] == [["sales", 3]]
    assert out["pools"] == [["interns", 3], ["sales", 3]]


def test_rule5_the_own_budget_binds_even_when_the_pool_has_room(tmp_path):
    out = access_run(
        tmp_path,
        'emit({"c": [post("sales", "general").status_code for _ in range(3)]})',
        {
            "groups": {"sales": {"budget": {"requests": 100}}},
            "users": {"sales": {"budget": {"requests": 2}}},
        },
        groups=GROUPED,
    )
    assert out["c"] == [200, 200, 429]


def test_rule2_a_final_budget_above_can_be_lowered_below_but_not_raised(tmp_path):
    out = access_run(
        tmp_path,
        """
emit({"raised": [post("walkin", "general").status_code for _ in range(3)],
      "lowered": [post("sales", "general").status_code for _ in range(2)]})
""",
        {
            "default": {"budget": {"requests": 2, "final": True}},
            "users": {"walkin": {"budget": {"requests": 10}}, "sales": {"budget": {"requests": 1}}},
        },
    )
    assert out["raised"] == [200, 200, 429]
    assert out["lowered"] == [200, 429]


def test_rule5_requests_per_minute_limit_is_enforced_per_caller(tmp_path):
    out = access_run(
        tmp_path,
        'emit({"c": [post("walkin", "general").status_code for _ in range(4)], "o": post("sales", "general").status_code})',
        {"users": {"walkin": {"rate_limit": {"rpm": 2}}}},
    )
    assert out["c"] == [200, 200, 429, 429] and out["o"] == 200


# --- S10: a principal with no group, and automations ---------------------------------------------------


def test_s10_walk_in_takes_default_then_fallback_a_member_skips_the_fallback(tmp_path):
    out = access_run(
        tmp_path,
        """
w = ocr("walkin", "ocr_local")
m = ocr("hr", "ocr_local")
emit({"walkin": w.status_code, "member": m.status_code, "hits": hits()})
""",
        {
            "default": {"deny": {"models": ["ocr_local"]}},
            "fallback": {"deny": {"models": ["ocr_local"]}},
            "groups": {"hr": {"allow": {"models": ["ocr_local"]}}},
        },
        groups=GROUPED,
    )
    assert (out["walkin"], out["member"]) == (403, 200) and out["hits"] == {"ocr_local": 1}


def test_s10_the_fallback_budget_applies_only_to_callers_without_a_configured_group(tmp_path):
    out = access_run(
        tmp_path,
        """
emit({"walkin": [post("walkin", "general").status_code for _ in range(3)],
      "other": [post("hr", "general").status_code for _ in range(3)]})
""",
        {"fallback": {"budget": {"requests": 2}}},
        groups={"hr": ["not-configured"]},
    )
    assert out["walkin"] == [200, 200, 429] and out["other"] == [200, 200, 429]


def test_s10_a_service_without_groups_takes_the_fallback_before_its_own_layer(tmp_path):
    out = access_run(
        tmp_path,
        """
s = ocr("svc-receipts", "ocr_local", cls="a"); w = ocr("walkin", "ocr_local")
emit({"svc": s.status_code, "walkin": w.status_code})
""",
        {
            "default": {"deny": {"models": ["*"]}},
            "fallback": {"allow": {"models": ["ocr_local"]}},
            "services": {"svc-receipts": {"deny": {"models": ["ocr_cloud"]}}},
        },
        kinds={"svc-receipts": "service"},
    )
    assert out == {"svc": 200, "walkin": 200}


# --- rule 7: allow/deny on provider, credential, model, cost ----------------------------------------------


def test_rule7_model_rules_match_the_addressed_tier_the_endpoint_and_the_model_id(tmp_path):
    for addressed, denied in (
        ("ocr_local_t", "ocr_local_t"),
        ("ocr_local_t", "ocr_local"),
        ("ocr_local_t", "mistral/ocr-local"),
        ("ocr_local", "mistral/ocr-local"),
    ):
        out = access_run(
            tmp_path,
            f'r = ocr("walkin", {addressed!r}); emit({{"s": r.status_code}})',
            {"default": {"deny": {"models": [denied]}}},
        )
        assert out["s"] == 403, (addressed, denied)
    out = access_run(
        tmp_path,
        'r = post("walkin", "general"); emit({"s": r.status_code, "h": hits()})',
        {"default": {"deny": {"models": ["general"]}}},
    )
    assert out["s"] == 403 and out["h"] == {}


def test_rule7_price_ceiling_skips_the_dearer_model_of_a_tier(tmp_path):
    out = access_run(
        tmp_path,
        'r = post("walkin", "cheap_dear"); emit({"s": r.status_code, "h": hits()})',
        {"default": {"deny": {"price_over": {"output": 2.0}}}},
    )
    assert out["s"] == 200 and out["h"] == {"chat_cheap": 1}


def test_rule7_unit_price_ceiling_applies_to_the_ocr_route_per_page(tmp_path):
    out = access_run(
        tmp_path,
        """
a = ocr("walkin", "ocr_local"); b = ocr("walkin", "ocr_cloud")
emit({"local": a.status_code, "cloud": b.status_code, "hits": hits()})
""",
        {"default": {"deny": {"price_over": {"per_page": 0.002}}}},
    )
    assert (out["local"], out["cloud"]) == (200, 403) and out["hits"] == {"ocr_local": 1}


def test_rule7_unit_price_ceiling_applies_to_the_image_route_per_image(tmp_path):
    out = access_run(
        tmp_path,
        """
a = img("walkin", "img_med"); b = img("walkin", "img_hi")
emit({"med": a.status_code, "hi": b.status_code, "hits": hits()})
""",
        {"default": {"deny": {"price_over": {"per_image": 0.05}}}},
    )
    assert (out["med"], out["hi"]) == (200, 403) and out["hits"] == {"img_med": 1}


def test_rule7_a_final_price_ceiling_cannot_be_raised_by_a_group(tmp_path):
    layers = {
        "default": {"deny": {"price_over": {"per_image": 0.05}}, "final": ["deny.price_over"]},
        "groups": {"sales": {"deny": {"price_over": {"per_image": 1.0}}}},
    }
    out = access_run(
        tmp_path,
        'r = img("sales", "img_hi"); emit({"s": r.status_code})',
        layers,
        groups=GROUPED,
    )
    assert out["s"] == 403


def test_rule7_a_credential_allow_does_not_lift_a_provider_deny(tmp_path):
    out = access_run(
        tmp_path,
        'r = post("sales", "or_pair"); emit({"s": r.status_code, "hits": hits()})',
        {
            "default": {"deny": {"providers": ["openrouter"]}},
            "groups": {"sales": {"allow": {"credentials": ["openrouter/main"]}}},
        },
        groups=GROUPED,
    )
    assert out["s"] == 403 and out["hits"] == {}


# --- rule 8: the catalogue is one set of models; layers narrow and tune it --------------------------------


def test_rule8_layers_address_the_one_catalogue_by_its_names(tmp_path):
    out = access_run(
        tmp_path,
        """
a = post("sales", "general"); b = post("hr", "general")
emit({"a": a.status_code, "b": b.status_code, "hits": hits()})
""",
        {
            "groups": {
                "sales": {"allow": {"models": ["general"]}},
                "hr": {"allow": {"models": ["general"]}, "params": {"temperature": 0.3}},
            }
        },
        groups=GROUPED,
    )
    assert (out["a"], out["b"]) == (200, 200) and out["hits"] == {"gen_local": 2}
