"""Hierarchical access policy scenarios and strict-schema validation tests.

Covers the three-tier access model (`default` -> `groups` or `fallback` ->
`users` or `services`) with `final`, allow-wins peer merges, `group_order`,
`params`, group/user budgets, and `deny.price_over` ceilings, alongside
regression checks keeping `policy_routing` and `policy.yaml` strict.
"""

import pytest

from routellm.auth import load_keys_file
from routellm.config import ConfigError
from routellm.policy import PolicyError, parse_policy
from routellm.policy_routing import PolicyRoutingError, build_policy_routing
from routellm.tests.access_policy_world import (
    CLOUD_TIERS,
    ENDPOINTS,
    LOCAL_TIERS,
    TIERS,
    classes,
    routing,
    run,
    sha,
)

slow = pytest.mark.slow


# --- strict schema boundaries and validation ----------------------------------------------------


@pytest.mark.parametrize("key", ["groups", "budget", "params", "final", "extends", "allow", "deny"])
def test_a_routing_policy_refuses_every_key_the_hierarchy_needs(key):
    section = routing({"default": {"tiers": ["general"], key: {}}})
    with pytest.raises(PolicyRoutingError, match=key):
        build_policy_routing({"policy_routing": section})


@pytest.mark.parametrize("key", ["groups", "budget", "params", "final", "users"])
def test_a_policy_principal_refuses_every_key_the_hierarchy_needs(key):
    raw = {
        "classes": classes(a=["t"], c=["t"]),
        "principals": {"p": {"classes": ["c"], key: {}}},
    }
    with pytest.raises(PolicyError, match=key):
        parse_policy(raw, "p.yaml")


def test_a_key_names_the_groups_of_its_principal_and_rejects_invalid_group_names(tmp_path):
    keys = tmp_path / "keys.yaml"
    keys.write_text(f'keys:\n  - key_sha256: "{sha("k")}"\n    principal: u\n    groups: [sales]\n')
    resolver = load_keys_file(keys)
    resolved = resolver.resolve("k")
    assert resolved is not None and resolved.groups == ("sales",)

    bad = tmp_path / "bad_keys.yaml"
    bad.write_text(
        f'keys:\n  - key_sha256: "{sha("k")}"\n    principal: u\n    groups: ["bad group!"]\n'
    )
    with pytest.raises(ConfigError, match="group"):
        load_keys_file(bad)


@slow
def test_an_invalid_access_section_stops_startup(tmp_path):
    """An invalid `access:` section is strictly validated and stops startup."""
    result = run(
        tmp_path,
        "emit({})",
        endpoints=ENDPOINTS,
        tiers=TIERS,
        policy={"classes": classes(a=LOCAL_TIERS, c=LOCAL_TIERS)},
        config={"access": {"default": {"unknown_key": 123}}},
        expect_ok=False,
    )
    assert result.returncode != 0
    assert "access:" in result.stderr or "unknown_key" in result.stderr


# --- hierarchical access scenarios --------------------------------------------------------------

CRED = "openrouter/evals"


def wanted(tmp_path, body, access, *, groups=None, extra_policy=None, endpoints=None, **kw):
    """Run `body` with an `access:` section and every tier open to class C only."""
    return run(
        tmp_path,
        body,
        endpoints=endpoints or ENDPOINTS,
        tiers=TIERS,
        policy={
            "classes": classes(a=LOCAL_TIERS, c=LOCAL_TIERS + CLOUD_TIERS),
            "principals": {
                p: {"classes": ["a", "c"]}
                for p in (
                    "sales",
                    "hr",
                    "interns",
                    "engineering",
                    "finance",
                    "walkin",
                    "svc-receipts",
                )
            },
            **(extra_policy or {}),
        },
        config={"access": access},
        groups=groups,
        **kw,
    )


@slow
def test_s1_service_layer_applies_by_identity_without_any_header(tmp_path):
    out = wanted(
        tmp_path,
        """
r = post("svc-receipts", "ocr", cls="a")   # no project header: the service layer must still apply
emit({"status": r.status_code, "hits": hits()})
""",
        {
            "default": {"deny": {"models": ["ocr"]}},
            "services": {"svc-receipts": {"allow": {"models": ["ocr"]}}},
        },
    )
    assert out["status"] == 200 and out["hits"] == {"ocr_local": 1}


@slow
def test_s1_s10_default_then_fallback_then_service_layers(tmp_path):
    out = wanted(
        tmp_path,
        """
walkin = post("walkin", "ocr")
svc = post("svc-receipts", "ocr", cls="a")
emit({"walkin": walkin.status_code, "svc": svc.status_code, "hits": hits()})
""",
        {
            "default": {"deny": {"models": ["ocr"]}},
            "fallback": {"deny": {"models": ["ocr"]}},
            "services": {"svc-receipts": {"allow": {"models": ["ocr"]}}},
        },
    )
    assert (out["walkin"], out["svc"]) == (403, 200)
    assert out["hits"] == {"ocr_local": 1}


@slow
def test_s6_group_overrides_the_default_deny_key_by_key(tmp_path):
    out = wanted(
        tmp_path,
        """
post("walkin", "or_pair"); a = hits(); reset()
post("engineering", "or_pair"); emit({"others": a, "eng": hits()})
""",
        {
            "default": {"deny": {"credentials": [CRED]}},
            "groups": {"engineering": {"allow": {"credentials": [CRED]}}},
        },
        groups={"engineering": ["engineering"]},
    )
    assert out["others"] == {"or_main": 1} and out["eng"] == {"or_evals": 1}


@slow
def test_s6_final_default_deny_blocks_everyone_including_engineering(tmp_path):
    out = wanted(
        tmp_path,
        """
post("engineering", "or_pair"); emit({"eng": hits()})
""",
        {
            "default": {"deny": {"credentials": [CRED]}, "final": ["deny.credentials"]},
            "groups": {"engineering": {"allow": {"credentials": [CRED]}}},
        },
        groups={"engineering": ["engineering"]},
    )
    assert out["eng"] == {"or_main": 1}  # evals never used, by anyone


@slow
def test_s4_intern_in_interns_and_sales_allow_wins(tmp_path):
    out = wanted(
        tmp_path,
        """
r = post("interns", "img_pair"); emit({"s": r.status_code, "hits": hits()})
""",
        {
            "groups": {
                "interns": {"deny": {"providers": ["openai"]}},
                "sales": {"allow": {"providers": ["openai"]}},
            },
        },
        groups={"interns": ["interns", "sales"]},
    )
    assert out["s"] == 200 and out["hits"] == {"img_mkt": 1}


@slow
def test_s4_final_interns_deny_wins_over_the_sales_allow(tmp_path):
    out = wanted(
        tmp_path,
        """
r = post("interns", "img_pair"); emit({"s": r.status_code, "hits": hits()})
""",
        {
            "groups": {
                "interns": {"deny": {"providers": ["openai"]}, "final": ["deny.providers"]},
                "sales": {"allow": {"providers": ["openai"]}},
            },
        },
        groups={"interns": ["interns", "sales"]},
    )
    assert out["s"] == 403 and out["hits"] == {}


@slow
def test_rule3_allow_wins_over_deny_within_one_layer(tmp_path):
    out = wanted(
        tmp_path,
        """
r = post("walkin", "img_pair")
emit({"status": r.status_code, "hits": hits()})
""",
        {
            "users": {
                "walkin": {
                    "allow": {"providers": ["openai"]},
                    "deny": {"providers": ["openai"]},
                }
            }
        },
    )
    assert out["status"] == 200 and out["hits"] == {"img_mkt": 1}


@slow
def test_s5_params_per_group_and_per_user_on_one_model(tmp_path):
    out = wanted(
        tmp_path,
        """
post("finance", "general"); post("walkin", "general")
emit({"bodies": sent("gen_local")})
""",
        {
            "groups": {"finance": {"params": {"temperature": 0.4}}},
            "users": {"walkin": {"params": {"temperature": 0.2, "max_tokens": 16000}}},
        },
        groups={"finance": ["finance"], "walkin": ["finance"]},
    )
    first, second = out["bodies"]
    assert first["temperature"] == 0.4 and "max_tokens" not in first
    assert (second["temperature"], second["max_tokens"]) == (0.2, 16000)


@slow
def test_s2_s3_quality_override_per_group_on_the_same_endpoint(tmp_path):
    out = wanted(
        tmp_path,
        """
post("sales", "img_pair"); post("hr", "img_pair")
emit({"bodies": sent("img_mkt")})
""",
        {
            "groups": {
                "sales": {"params": {"quality": "high"}},
                "hr": {"params": {"quality": "medium"}},
            },
        },
        groups={"sales": ["sales"], "hr": ["hr"]},
    )
    assert [b.get("quality") for b in out["bodies"]] == ["high", "medium"]


@slow
def test_s8_member_of_sales_and_hr_takes_the_param_of_the_first_group_in_order(tmp_path):
    out = wanted(
        tmp_path,
        """
post("walkin", "general"); emit({"bodies": sent("gen_local")})
""",
        {
            "group_order": ["sales", "hr"],
            "groups": {
                "sales": {"params": {"quality": "high"}},
                "hr": {"params": {"quality": "medium"}},
            },
        },
        groups={"walkin": ["hr", "sales"]},
    )
    assert out["bodies"][0]["quality"] == "high"


BUDGET_BODY = """
def run_n(who, n):
    return [post(who, "general").status_code for _ in range(n)]
emit({"sales": run_n("sales", 4), "hr": run_n("hr", 3)})
"""
# Budgets in requests, only to stay deterministic without prices.
BUDGET_ACCESS = {
    "groups": {
        "sales": {"budget": {"requests": 2}},  # pool, not final
        "hr": {"budget": {"requests": 2, "final": True}},  # pool, final
    },
    "users": {"sales": {"budget": {"requests": 3}}, "hr": {"budget": {"requests": 10}}},
}


@slow
def test_s9_pool_not_final_lets_members_run_on_their_own_budget_final_blocks(tmp_path):
    out = wanted(
        tmp_path,
        BUDGET_BODY,
        BUDGET_ACCESS,
        groups={"sales": ["sales"], "hr": ["hr"]},
    )
    blocked = (402, 403, 429)
    # sales: 2 from the pool, the 3rd from the own budget (3), the 4th blocked.
    assert out["sales"][:3] == [200, 200, 200] and out["sales"][3] in blocked
    # hr: final pool of 2 exhausted: blocked at once though the own budget (10) remains.
    assert out["hr"][:2] == [200, 200] and out["hr"][2] in blocked


@slow
def test_rule7_price_ceiling_excludes_the_dearer_credential_for_a_group(tmp_path):
    endpoints = {
        **ENDPOINTS,
        "img_mkt": {**ENDPOINTS["img_mkt"], "price": {"input": 5.0, "output": 15.0}},
        "img_main": {**ENDPOINTS["img_main"], "price": {"input": 0.5, "output": 1.0}},
    }
    out = wanted(
        tmp_path,
        """
post("interns", "img_pair"); emit({"hits": hits()})
""",
        {"groups": {"interns": {"deny": {"price_over": {"output": 2.0}}}}},
        groups={"interns": ["interns"]},
        endpoints=endpoints,
    )
    assert out["hits"] == {"img_main": 1}
