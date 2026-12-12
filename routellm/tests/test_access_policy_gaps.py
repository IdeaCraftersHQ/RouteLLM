"""Where `access:` on `next` differs from the wanted model, or lacks a piece.

Three kinds of test:

- schema boundaries: `policy_routing` and `policy.yaml` principals stay
  strict and refuse the hierarchy's keys; `access:` itself is strict;
- `differs`: `next` implements the rule differently. A strict xfail states
  the wanted behaviour (`reason="differs: ..."`), a separate test pins what
  `next` does today;
- `gap`: the wanted piece does not exist. A strict xfail states it
  (`reason="gap: ..."`), a separate test pins today's behaviour.

Wanted behaviour passing end to end lives in `test_access_policy_layers.py`.
"""

import json

import pytest

from routellm.access_config import AccessError, parse_access
from routellm.auth import load_keys_file
from routellm.config import ConfigError
from routellm.policy import PolicyError, parse_policy
from routellm.policy_routing import PolicyRoutingError, build_policy_routing
from routellm.tests.access_policy_world import (
    ENDPOINTS,
    LOCAL_TIERS,
    NEXT_ENDPOINTS,
    TIERS,
    access_run,
    classes,
    routing,
    run,
    sha,
)

slow = pytest.mark.slow
GROUPED = {n: [n] for n in ("sales", "hr", "interns", "engineering", "finance")}

# --- strict schema boundaries --------------------------------------------------------------------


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
    keys.write_text(
        f'keys:\n  - key_sha256: "{sha("k")}"\n    principal: u\n    kind: user\n    groups: [sales]\n'
    )
    resolved = load_keys_file(keys).resolve("k")
    assert resolved is not None and resolved.groups == ("sales",)

    bad = tmp_path / "bad_keys.yaml"
    bad.write_text(
        f'keys:\n  - key_sha256: "{sha("k")}"\n    principal: u\n    kind: user\n    groups: ["bad group!"]\n'
    )
    with pytest.raises(ConfigError, match="group"):
        load_keys_file(bad)


@pytest.mark.parametrize(
    "layer",
    [
        {"unknown_key": 1},
        {"final": ["deny.nothing"]},
        {"budget": {"period": "month"}},
        {"deny": {"price_over": {}}},
        {"rate_limit": {"final": True}},
    ],
)
def test_access_refuses_an_invalid_layer(layer):
    with pytest.raises(AccessError):
        parse_access({"default": layer})


def test_access_refuses_a_user_and_a_service_of_the_same_name_and_a_repeated_group_order():
    with pytest.raises(AccessError, match="share names"):
        parse_access({"users": {"x": {}}, "services": {"x": {}}})
    with pytest.raises(AccessError, match="duplicate"):
        parse_access({"group_order": ["a", "a"]})


@slow
def test_an_invalid_access_section_stops_startup(tmp_path):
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


# --- deny lists accumulate down the layers (decided: kept) ------------------------------------------------

DENY_LAYERS = {
    "default": {"deny": {"providers": ["openai"]}},
    "groups": {"sales": {"deny": {"providers": ["openrouter"]}}},
}
DENY_BODY = 'r = img("sales", "img_hi"); emit({"s": r.status_code, "hits": hits()})'


@slow
def test_a_lower_deny_list_adds_to_the_upper_one(tmp_path):
    out = access_run(tmp_path, DENY_BODY, DENY_LAYERS, groups=GROUPED)
    assert out["s"] == 403 and out["hits"] == {}


# --- unknown sections and group_order names stop startup; undefined member groups warn --------

TYPO = {"acces": {"default": {"deny": {"models": ["*"]}}}}


@slow
def test_an_unknown_top_level_section_stops_startup_and_suggests_the_nearest(tmp_path):
    result = access_run(tmp_path, "emit({})", {}, config=TYPO, expect_ok=False)
    assert result.returncode != 0
    assert "`acces:`" in result.stderr and "did you mean `access:`" in result.stderr


@slow
def test_a_router_name_is_a_valid_top_level_section(tmp_path):
    out = access_run(
        tmp_path,
        'r = post("walkin", "general"); emit({"s": r.status_code})',
        {},
        config={"mf": {"checkpoint_path": "routellm/mf_gpt4_augmented"}},
    )
    assert out["s"] == 200


@slow
def test_group_order_naming_an_unknown_group_stops_startup(tmp_path):
    result = access_run(
        tmp_path,
        "emit({})",
        {"group_order": ["sales-typo"], "groups": {"sales": {}}},
        expect_ok=False,
    )
    assert result.returncode != 0
    assert "sales-typo" in result.stderr and "group_order" in result.stderr


UNDEFINED_FALLBACK = {
    "fallback": {"deny": {"models": ["gen_local"]}},
    "groups": {"sales": {}},
}
GEN_BODY = 'r = post("walkin", "general"); emit({"s": r.status_code, "hits": hits()})'


@slow
def test_a_key_naming_an_undefined_group_starts_with_a_warning_and_takes_the_fallback(tmp_path):
    out = access_run(
        tmp_path,
        GEN_BODY,
        UNDEFINED_FALLBACK,
        groups={"walkin": ["sales-typo"]},
        keep_groups=True,
    )
    assert out["s"] == 403 and out["hits"] == {}  # fallback deny applied: no matched group


@slow
def test_the_startup_warning_names_the_undefined_group_and_where_it_is_used(tmp_path):
    result = access_run(
        tmp_path,
        "emit({})",
        UNDEFINED_FALLBACK,
        groups={"walkin": ["sales", "sales-typo"]},
        keep_groups=True,
        expect_ok=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "`sales-typo` (key principal `walkin`)" in result.stderr
    assert "`sales` (" not in result.stderr  # the defined group is not reported


@slow
def test_defined_and_undefined_groups_together_use_only_the_defined_ones(tmp_path):
    out = access_run(
        tmp_path,
        GEN_BODY,
        UNDEFINED_FALLBACK,
        groups={"walkin": ["sales-typo", "sales"]},
        keep_groups=True,
    )
    assert out["s"] == 200 and out["hits"] == {"gen_local": 1}  # sales matched: no fallback


@slow
def test_an_empty_layer_declares_a_group_that_only_carries_membership(tmp_path):
    out = access_run(
        tmp_path,
        'r = post("walkin", "general"); emit({"s": r.status_code})',
        {"groups": {"sales": {}}},
        groups={"walkin": ["sales"]},
    )
    assert out["s"] == 200


@slow
def test_an_oidc_mapping_to_an_undefined_group_starts_with_a_warning(tmp_path):
    from cryptography.hazmat.primitives.asymmetric import rsa
    from jwt.algorithms import RSAAlgorithm

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = {**json.loads(RSAAlgorithm.to_jwk(priv.public_key())), "kid": "k1", "use": "sig"}
    (tmp_path / "jwks.json").write_text(json.dumps({"keys": [jwk]}))
    result = access_run(
        tmp_path,
        "emit({})",
        UNDEFINED_FALLBACK,
        config={
            "auth": {
                "keys_file": str(tmp_path / "keys.yaml"),
                "oidc": {
                    "issuer": "https://idp.example.test",
                    "audience": "gw",
                    "jwks_file": str(tmp_path / "jwks.json"),
                    "group_ids": {"gid-1": "sales", "gid-2": "sales-typo"},
                    "user_groups": {"oid-1": ["interns-typo"]},
                },
            }
        },
        expect_ok=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "`sales-typo`" in result.stderr and "`interns-typo`" in result.stderr
    assert "`sales` (" not in result.stderr


# --- gap: layers cannot extend the catalogue ---------------------------------------------------------


def test_pin_a_layer_cannot_define_endpoints_or_tiers():
    for key in ("endpoints", "tiers", "models"):
        with pytest.raises(AccessError, match=key):
            parse_access({"groups": {"sales": {key: {}}}})


@slow
@pytest.mark.xfail(
    strict=True,
    reason="gap: a layer cannot add a model to the catalogue (rule 8 `extend`); "
    "layers only allow, deny and tune what the core config declares",
)
def test_wanted_a_group_layer_adds_a_model_only_it_can_reach(tmp_path):
    access = {"groups": {"sales": {"endpoints": {"img_sales_only": NEXT_ENDPOINTS["img_hi"]}}}}
    out = access_run(
        tmp_path,
        'r = img("sales", "img_sales_only"); w = img("hr", "img_sales_only")\n'
        'emit({"sales": r.status_code, "hr": w.status_code})',
        access,
        groups=GROUPED,
    )
    assert (out["sales"], out["hr"]) == (200, 403)


# --- gap: params are per layer, not per model ---------------------------------------------------------


@slow
def test_pin_a_layer_param_applies_to_every_model_the_group_reaches(tmp_path):
    out = access_run(
        tmp_path,
        'img("sales", "img_hi"); img("sales", "img_med")\n'
        'emit({"q": [sent("img_hi")[0]["quality"], sent("img_med")[0]["quality"]]})',
        {"groups": {"sales": {"params": {"quality": "high"}}}},
        groups=GROUPED,
    )
    assert out["q"] == ["high", "high"]


@slow
@pytest.mark.xfail(
    strict=True,
    reason="gap: no per-model param override inside a layer (rule 8 `override params of` "
    "one model); `params` is one flat set for every model",
)
def test_wanted_a_layer_tunes_a_param_for_one_model_only(tmp_path):
    out = access_run(
        tmp_path,
        'img("sales", "img_hi"); img("sales", "img_med")\n'
        'emit({"q": [sent("img_hi")[0].get("quality"), sent("img_med")[0].get("quality")]})',
        {"groups": {"sales": {"model_params": {"img_hi": {"quality": "high"}}}}},
        groups=GROUPED,
    )
    assert out["q"] == ["high", None]


# --- pins: behaviour that is neither the wanted model nor a clear defect ---------------------------------


@slow
def test_pin_a_price_ceiling_refuses_an_endpoint_that_states_no_price(tmp_path):
    out = access_run(
        tmp_path,
        """
local = post("walkin", "general")
cheap = post("walkin", "cheap_dear")
emit({"local": local.status_code, "cheap": cheap.status_code})
""",
        {"default": {"deny": {"price_over": {"output": 2.0}}}},
    )
    assert out == {"local": 403, "cheap": 200}  # the unpriced local model is refused


@slow
def test_pin_a_free_endpoint_passes_any_price_ceiling(tmp_path):
    endpoints = {**NEXT_ENDPOINTS, "gen_local": {**NEXT_ENDPOINTS["gen_local"], "free": True}}
    out = access_run(
        tmp_path,
        'r = post("walkin", "general"); emit({"s": r.status_code})',
        {"default": {"deny": {"price_over": {"output": 0.01}}}},
        endpoints=endpoints,
    )
    assert out["s"] == 200


@slow
def test_pin_with_no_own_budget_an_exhausted_non_final_pool_blocks_its_members(tmp_path):
    out = access_run(
        tmp_path,
        'emit({"c": [post("sales", "general").status_code for _ in range(3)]})',
        {"groups": {"sales": {"budget": {"requests": 2}}}},
        groups=GROUPED,
    )
    assert out["c"] == [200, 200, 429]
