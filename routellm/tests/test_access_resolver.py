"""Tests for the hierarchical access layer schema and resolver."""

import logging
from types import SimpleNamespace

import pytest

from routellm.access import (
    AccessResolver,
    ResolvedAccess,
    build_access,
    check_class_ceiling,
    current_access,
    warn_undefined_groups,
)
from routellm.access_config import (
    AccessConfig,
    AccessError,
    BudgetSpec,
    PriceCeiling,
    RateLimitSpec,
    parse_access,
)
from routellm.config import ConfigError
from routellm.cost import Rates
from routellm.policy import ClassPolicy


def _p(name: str | None = "u", *, kind: str | None = "user", groups: tuple[str, ...] = ()):
    return SimpleNamespace(principal=name, kind=kind, groups=groups)


def _res(cfg: dict) -> AccessResolver:
    return AccessResolver(parse_access(cfg))


# --- Schema & validation ------------------------------------------------------------------------


def test_access_error_and_build_access():
    assert issubclass(AccessError, ConfigError)
    assert build_access(None) is None and build_access({}) is None
    assert build_access({"access": None}) is None
    built = build_access({"access": {"default": {"deny": {"providers": ["openai"]}}}})
    assert isinstance(built, AccessResolver)


@pytest.mark.parametrize("raw", ["bad", [1, 2], 42, True])
def test_parse_access_refuses_non_mapping(raw):
    with pytest.raises(AccessError):
        parse_access(raw)


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown_top": {}},
        {"default": {"unknown_layer": {}}},
        {"default": {"allow": {"unknown_dim": ["x"]}}},
        {"default": {"deny": {"unknown_dim": ["x"]}}},
        {"default": {"deny": {"price_over": {"bogus": 1.0}}}},
        {"default": {"budget": {"unknown_b": 1}}},
        {"default": {"rate_limit": {"unknown_r": 1}}},
    ],
)
def test_parse_access_refuses_unknown_keys(raw):
    with pytest.raises(AccessError):
        parse_access(raw)


@pytest.mark.parametrize(
    "bad_final",
    ["deny.providers", 1, ["deny.unknown"], ["allow.price_over"], ["params."], ["params. "], [""]],
)
def test_parse_access_refuses_invalid_final(bad_final):
    with pytest.raises(AccessError):
        parse_access({"default": {"final": bad_final}})


def test_parse_access_accepts_every_valid_final_path():
    paths = [
        *(f"allow.{d}" for d in ("providers", "credentials", "models", "classes")),
        *(f"deny.{d}" for d in ("providers", "credentials", "models", "classes")),
        "deny.price_over",
        "params",
        "params.temperature",
        "budget",
        "rate_limit",
    ]
    cfg = parse_access({"default": {"final": paths}})
    assert isinstance(cfg, AccessConfig)
    assert cfg.default is not None and set(paths) <= cfg.default.final_paths


@pytest.mark.parametrize(
    "bad_price",
    [{}, {"input": -0.1}, {"output": float("nan")}, {"total": float("inf")}, {"input": True}],
)
def test_price_ceiling_validation(bad_price):
    with pytest.raises(AccessError):
        parse_access({"default": {"deny": {"price_over": bad_price}}})


def test_price_ceiling_accepts_zero_and_all_units():
    spec = {
        "input": 0,
        "output": 2.5,
        "total": 3.0,
        "per_image": 0.04,
        "per_second": 0.01,
        "per_1m_chars": 15.0,
        "per_page": 0.02,
    }
    cfg = parse_access({"default": {"deny": {"price_over": spec}}})
    assert cfg.default is not None and cfg.default.deny.price_over == PriceCeiling(**spec)


@pytest.mark.parametrize(
    "bad_budget",
    [
        {},
        {"period": "day"},
        {"usd": -1.0},
        {"usd": True},
        {"requests": 0},
        {"requests": True},
        {"requests": 1.5},
        {"tokens": 0},
        {"usd": 10.0, "period": "week"},
    ],
)
def test_budget_validation(bad_budget):
    with pytest.raises(AccessError):
        parse_access({"default": {"budget": bad_budget}})


@pytest.mark.parametrize(
    "bad_rl", [{}, {"final": True}, {"rpm": 0}, {"rpm": True}, {"tpm": -5}, {"tpm": 1.2}]
)
def test_rate_limit_validation(bad_rl):
    with pytest.raises(AccessError):
        parse_access({"default": {"rate_limit": bad_rl}})


def test_parse_access_refuses_duplicate_group_order_and_user_service_overlap():
    with pytest.raises(AccessError):
        parse_access({"group_order": ["sales", "hr", "sales"]})
    with pytest.raises(AccessError):
        parse_access({"users": {"shared": {}}, "services": {"shared": {}}})


# --- 3-tier chain & identity lookup -------------------------------------------------------------


def test_default_fallback_service_chain():
    resolver = _res(
        {
            "default": {"deny": {"models": ["ocr"]}},
            "fallback": {"deny": {"models": ["ocr", "img"]}},
            "services": {"svc-receipts": {"allow": {"models": ["ocr"]}}},
        }
    )
    walkin = resolver.resolve(_p("walkin"))
    assert not walkin.admits_model("ocr") and not walkin.admits_model("img")
    assert walkin.admits_model("general") and walkin.used_fallback

    svc = resolver.resolve(_p("svc-receipts", kind="service"))
    assert svc.admits_model("ocr") and not svc.admits_model("img")


def test_fallback_skipped_when_caller_has_configured_group():
    resolver = _res({"fallback": {"deny": {"providers": ["openai"]}}, "groups": {"sales": {}}})
    assert resolver.resolve(None).admits_endpoint("e", provider="openai") == "access:provider"
    unknown = resolver.resolve(_p("u", groups=("unknown",)))
    assert unknown.admits_endpoint("e", provider="openai") == "access:provider"
    sales = resolver.resolve(_p("u", groups=("sales",)))
    assert sales.admits_endpoint("e", provider="openai") is None


def test_kind_dispatches_to_services_or_users():
    resolver = _res(
        {
            "users": {"alice": {"params": {"role": "user"}}},
            "services": {"bot": {"params": {"role": "service"}}},
        }
    )
    assert resolver.resolve(_p("alice", kind="user")).params == {"role": "user"}
    assert resolver.resolve(_p("alice", kind="service")).params == {}
    assert resolver.resolve(_p("bot", kind="service")).params == {"role": "service"}
    assert resolver.resolve(_p("bot", kind="user")).params == {}


def test_a_caller_of_unknown_kind_takes_neither_the_service_nor_the_user_layer():
    resolver = _res(
        {
            "users": {"alice": {"params": {"role": "user"}}},
            "services": {"bot": {"params": {"role": "service"}}},
        }
    )
    assert resolver.resolve(_p("bot", kind=None)).params == {}
    assert resolver.resolve(_p("alice", kind=None)).params == {}
    assert resolver.resolve(_p("bot", kind="service")).params == {"role": "service"}


def test_group_order_naming_a_group_that_is_not_defined_is_refused():
    with pytest.raises(AccessError, match=r"group_order: 'hr', 'ops' not defined.*defined: sales"):
        parse_access({"group_order": ["sales", "hr", "ops"], "groups": {"sales": {}}})
    with pytest.raises(AccessError, match="group_order"):
        parse_access({"group_order": ["sales"]})
    assert parse_access({"group_order": ["sales"], "groups": {"sales": {}}}).group_order == [
        "sales"
    ]


class _Auth:
    def __init__(self, *refs):
        self._refs = list(refs)

    def group_references(self):
        return self._refs


def test_warn_undefined_groups_logs_one_warning_per_name_and_does_not_raise(caplog):
    resolver = _res({"groups": {"sales": {}, "hr": {}}})
    with caplog.at_level(logging.WARNING, logger="routellm.access"):
        warn_undefined_groups(resolver, _Auth(("key principal `a`", "sales"), ("oidc", "hr")))
    assert caplog.records == []
    with caplog.at_level(logging.WARNING, logger="routellm.access"):
        warn_undefined_groups(
            resolver, _Auth(("key principal `a`", "salez"), ("oidc", "hr"), ("oidc", "ops"))
        )
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 2 and all(r.levelno == logging.WARNING for r in caplog.records)
    assert "`salez`" in msgs[0] and "key principal `a`" in msgs[0]
    assert "`ops`" in msgs[1] and "oidc" in msgs[1]
    assert "defined: hr, sales" in msgs[0] and "ignored" in msgs[0]


def test_warn_undefined_groups_skips_when_access_or_auth_is_off(caplog):
    refs = _Auth(("key principal `a`", "nowhere"))
    with caplog.at_level(logging.WARNING, logger="routellm.access"):
        warn_undefined_groups(None, refs)
        warn_undefined_groups(_res({}), None)
        warn_undefined_groups(_res({}), object())  # an auth with no group references
    assert caplog.records == []
    with caplog.at_level(logging.WARNING, logger="routellm.access"):
        warn_undefined_groups(_res({}), refs)  # access on, no group defined at all
    assert len(caplog.records) == 1


def test_an_undefined_group_is_ignored_so_the_caller_resolves_as_ungrouped():
    resolver = _res(
        {
            "fallback": {"deny": {"models": ["gen"]}},
            "groups": {"sales": {"allow": {"models": ["gen"]}}},
        }
    )
    ungrouped = resolver.resolve(_p("a"))
    ghost = resolver.resolve(_p("a", groups=("ghost",)))
    assert ghost.matched_groups == () == ungrouped.matched_groups
    assert ghost.used_fallback and ungrouped.used_fallback
    assert ghost.models == ungrouped.models
    assert not ghost.admits_model("gen")


def test_a_mix_of_defined_and_undefined_groups_uses_only_the_defined_ones():
    resolver = _res(
        {
            "fallback": {"deny": {"models": ["gen"]}},
            "groups": {"sales": {}},
        }
    )
    mixed = resolver.resolve(_p("a", groups=("ghost", "sales")))
    assert mixed.matched_groups == ("sales",)
    assert not mixed.used_fallback and mixed.admits_model("gen")
    assert not resolver.resolve(_p("a", groups=("ghost",))).admits_model("gen")


def test_static_keys_and_oidc_report_the_groups_they_name(tmp_path):
    import hashlib

    from routellm.auth import CompositeResolver, load_keys_file
    from routellm.auth_oidc import OIDCConfig, OIDCResolver

    digest = hashlib.sha256(b"k").hexdigest()
    keys = tmp_path / "keys.yaml"
    keys.write_text(
        f'keys:\n  - key_sha256: "{digest}"\n    principal: proxy\n    kind: user\n'
        "    groups: [sales]\n    client_header: X-C\n"
        "    clients:\n      web:\n        groups: [hr]\n      plain: {}\n"
    )
    static = load_keys_file(keys)
    assert sorted(static.group_references()) == [
        ("key principal `proxy/plain`", "sales"),
        ("key principal `proxy/web`", "hr"),
        ("key principal `proxy`", "sales"),
    ]
    oidc = OIDCResolver.__new__(OIDCResolver)
    oidc.config = OIDCConfig(
        issuer="https://i",
        audience="a",
        jwks_url="https://i/jwks",
        group_ids={"gid": "eng"},
        user_groups={"oid-1": ["vip", "eng"]},
    )
    assert sorted(oidc.group_references()) == [
        ("auth.oidc.group_ids['gid']", "eng"),
        ("auth.oidc.user_groups['oid-1']", "eng"),
        ("auth.oidc.user_groups['oid-1']", "vip"),
    ]
    both = CompositeResolver(static=static, oidc=oidc)
    assert len(both.group_references()) == 3 + 3
    assert CompositeResolver(service_keys=object()).group_references() == []


# --- Allow/deny algebra, final & wildcards ------------------------------------------------------


def test_group_overrides_default_deny_unless_final():
    cred = "openrouter/evals"
    kw = {"credential": "CRED_EVALS", "credential_aliases": (cred,)}
    open_res = _res(
        {
            "default": {"deny": {"credentials": [cred]}},
            "groups": {"engineering": {"allow": {"credentials": [cred]}}},
        }
    )
    assert open_res.resolve(_p("w")).admits_endpoint("or_evals", **kw) == "access:credential"
    eng = open_res.resolve(_p("e", groups=("engineering",)))
    assert eng.admits_endpoint("or_evals", **kw) is None

    locked_res = _res(
        {
            "default": {"deny": {"credentials": [cred]}, "final": ["deny.credentials"]},
            "groups": {"engineering": {"allow": {"credentials": [cred]}}},
        }
    )
    eng_locked = locked_res.resolve(_p("e", groups=("engineering",)))
    assert eng_locked.admits_endpoint("or_evals", **kw) == "access:credential"


def test_a_list_entry_locks_itself_with_final_and_leaves_its_siblings_overridable():
    evals, other = "openrouter/evals", "openrouter/other"
    res = _res(
        {
            "default": {"deny": {"credentials": [{"id": evals, "final": True}, other]}},
            "groups": {"engineering": {"allow": {"credentials": [evals, other]}}},
        }
    )
    assert res.config.default is not None
    assert res.config.default.deny.names("credentials") == [evals, other]
    assert res.config.default.deny.final_names("credentials") == {evals}
    eng = res.resolve(_p("e", groups=("engineering",)))
    assert eng.admits_endpoint("a", credential=evals) == "access:credential"
    assert eng.admits_endpoint("b", credential=other) is None
    assert res.resolve(_p("w")).admits_endpoint("b", credential=other) == "access:credential"


def test_a_final_entry_beats_the_allow_of_a_peer_group_and_a_user_layer():
    res = _res(
        {
            "groups": {
                "security": {"deny": {"providers": [{"id": "xai", "final": True}, "groq"]}},
                "eng": {"allow": {"providers": ["xai", "groq"]}},
            },
            "users": {"u": {"allow": {"providers": ["xai", "groq"]}}},
        }
    )
    both = res.resolve(_p("w", groups=("security", "eng")))
    assert both.admits_endpoint("e", provider="xai") == "access:provider"
    assert both.admits_endpoint("e", provider="groq") is None
    user = res.resolve(_p("u", groups=("security",)))
    assert user.admits_endpoint("e", provider="xai") == "access:provider"
    assert user.admits_endpoint("e", provider="groq") is None


def test_a_final_allow_entry_survives_a_lower_deny_and_a_plain_entry_does_not():
    res = _res(
        {
            "default": {"allow": {"models": [{"id": "general", "final": True}, "ocr"]}},
            "groups": {"g": {"deny": {"models": ["general", "ocr"]}}},
        }
    )
    acc = res.resolve(_p("w", groups=("g",)))
    assert acc.admits_model("general") and not acc.admits_model("ocr")


def test_a_list_entry_with_final_false_is_a_plain_entry():
    res = _res(
        {
            "default": {"deny": {"providers": [{"id": "xai", "final": False}]}},
            "groups": {"g": {"allow": {"providers": ["xai"]}}},
        }
    )
    assert res.resolve(_p("w", groups=("g",))).admits_endpoint("e", provider="xai") is None


def test_path_final_and_entry_final_work_side_by_side():
    res = _res(
        {
            "default": {
                "deny": {
                    "providers": ["openai"],
                    "credentials": [{"id": "c1", "final": True}, "c2"],
                },
                "final": ["deny.providers"],
            },
            "groups": {"g": {"allow": {"providers": ["openai"], "credentials": ["c1", "c2"]}}},
        }
    )
    acc = res.resolve(_p("w", groups=("g",)))
    assert acc.admits_endpoint("e", provider="openai") == "access:provider"
    assert acc.admits_endpoint("e", credential="c1") == "access:credential"
    assert acc.admits_endpoint("e", credential="c2") is None


@pytest.mark.parametrize(
    "entry",
    [
        {"final": True},
        {"id": "x", "final": "yes"},
        {"id": "x", "frozen": True},
        {"id": " ", "final": True},
        {"id": 3},
        ["x"],
        3,
    ],
)
def test_a_malformed_list_entry_is_refused(entry):
    with pytest.raises(AccessError):
        parse_access({"default": {"deny": {"credentials": [entry]}}})


def test_single_layer_allow_beats_nonfinal_deny_and_final_deny_beats_allow():
    r1 = _res({"default": {"allow": {"providers": ["openai"]}, "deny": {"providers": ["openai"]}}})
    assert r1.resolve(_p()).admits_endpoint("e", provider="openai") is None

    r2 = _res(
        {
            "default": {
                "allow": {"providers": ["openai"]},
                "deny": {"providers": ["openai"]},
                "final": ["deny.providers"],
            }
        }
    )
    assert r2.resolve(_p()).admits_endpoint("e", provider="openai") == "access:provider"


def test_peer_groups_allow_wins_unless_final_deny():
    r_open = _res(
        {
            "groups": {
                "interns": {"deny": {"providers": ["openai"]}},
                "sales": {"allow": {"providers": ["openai"]}},
            }
        }
    )
    intern_sales = _p("i", groups=("interns", "sales"))
    assert r_open.resolve(intern_sales).admits_endpoint("img_mkt", provider="openai") is None

    r_final = _res(
        {
            "groups": {
                "interns": {"deny": {"providers": ["openai"]}, "final": ["deny.providers"]},
                "sales": {"allow": {"providers": ["openai"]}},
            }
        }
    )
    assert (
        r_final.resolve(intern_sales).admits_endpoint("img_mkt", provider="openai")
        == "access:provider"
    )


def test_wildcard_deny_models_and_final_interactions():
    resolver = _res(
        {
            "default": {"deny": {"models": ["*"]}},
            "services": {"svc-receipts": {"allow": {"models": ["ocr"]}}},
        }
    )
    svc = resolver.resolve(_p("svc-receipts", kind="service"))
    assert svc.admits_model("ocr", endpoint_name="ocr_local", model_id="ollama/ocr")
    assert not svc.admits_model("general", endpoint_name="gen_local", model_id="ollama/gen")
    assert svc.admits_endpoint("gen_local", model_id="ollama/gen") == "access:model"

    locked = _res(
        {
            "default": {"deny": {"models": ["*"]}, "final": True},
            "services": {"svc-receipts": {"allow": {"models": ["ocr"]}}},
        }
    )
    svc_locked = locked.resolve(_p("svc-receipts", kind="service"))
    assert not svc_locked.admits_model("ocr", endpoint_name="ocr_local", model_id="ollama/ocr")


def test_upper_final_allow_survives_lower_deny_and_wildcard():
    resolver = _res(
        {
            "default": {"allow": {"models": ["general"]}, "final": ["allow.models"]},
            "users": {"alice": {"deny": {"models": ["*"]}}},
        }
    )
    alice = resolver.resolve(_p("alice", kind="user"))
    assert alice.admits_model("general") and not alice.admits_model("ocr")


def test_classes_dimension_resolution():
    resolver = _res(
        {"default": {"deny": {"classes": ["a"]}}, "groups": {"sec": {"allow": {"classes": ["a"]}}}}
    )
    assert not resolver.resolve(_p("u")).admits_class("a")
    assert resolver.resolve(_p("u")).admits_class("c")
    assert resolver.resolve(_p("u", groups=("sec",))).admits_class("a")


# --- Price ceilings -----------------------------------------------------------------------------


def test_price_ceiling_admits_cheaper_and_fails_closed_when_unpriced():
    acc = _res({"groups": {"interns": {"deny": {"price_over": {"output": 2.0}}}}}).resolve(
        _p("i", groups=("interns",))
    )
    assert acc.admits_endpoint("img_mkt", rates=Rates(5.0, 15.0)) == "access:price"
    assert acc.admits_endpoint("img_main", rates=Rates(0.5, 1.0)) is None
    assert acc.admits_endpoint("at_limit", rates=Rates(0.5, 2.0)) is None
    assert acc.admits_endpoint("unpriced", rates=None, is_free=False) == "access:price"
    assert acc.admits_endpoint("free_ep", rates=None, is_free=True) is None


def test_price_ceiling_total_and_non_token_units():
    acc = _res({"default": {"deny": {"price_over": {"total": 5.0, "per_image": 0.05}}}}).resolve(
        _p()
    )
    assert acc.admits_endpoint("e", rates={"input": 1.0, "output": 3.0, "per_image": 0.04}) is None
    over_tot = {"input": 2.0, "output": 4.0, "per_image": 0.04}
    over_img = {"input": 1.0, "output": 1.0, "per_image": 0.06}
    assert acc.admits_endpoint("e", rates=over_tot) == "access:price"
    assert acc.admits_endpoint("e", rates=over_img) == "access:price"
    assert acc.admits_endpoint("e", rates={"input": 1.0, "output": 1.0}) == "access:price"


def test_price_ceiling_peer_and_vertical_final_merge():
    resolver = _res(
        {
            "default": {"deny": {"price_over": {"input": 4.0}}, "final": ["deny.price_over"]},
            "groups": {
                "g1": {"deny": {"price_over": {"output": 2.0}}},
                "g2": {"deny": {"price_over": {"output": 8.0}}},
                "g3": {"deny": {"price_over": {"output": 1.0}}, "final": ["deny.price_over"]},
                "g4": {},
            },
            "users": {"u1": {"deny": {"price_over": {"input": 10.0, "output": 12.0}}}},
        }
    )
    assert resolver.resolve(_p("u1", groups=("g1", "g2"))).price_over == PriceCeiling(
        input=4.0, output=12.0
    )
    assert resolver.resolve(_p("other", groups=("g1", "g4"))).price_over == PriceCeiling(input=4.0)
    assert resolver.resolve(_p("u1", groups=("g2", "g3"))).price_over == PriceCeiling(
        input=4.0, output=1.0
    )

    tighter = _res(
        {
            "default": {"deny": {"price_over": {"input": 4.0}}, "final": ["deny.price_over"]},
            "users": {"u": {"deny": {"price_over": {"input": 1.5}}}},
        }
    )
    assert tighter.resolve(_p("u")).price_over == PriceCeiling(input=1.5)


# --- Params, group_order & apply_params ---------------------------------------------------------


def test_params_per_group_user_and_group_order():
    resolver = _res(
        {
            "group_order": ["sales", "hr"],
            "groups": {
                "sales": {"params": {"quality": "high", "temperature": 0.4}},
                "hr": {"params": {"quality": "medium"}},
            },
            "users": {"walkin": {"params": {"temperature": 0.2, "max_tokens": 16000}}},
        }
    )
    assert resolver.resolve(_p("other", groups=("hr", "sales"))).params == {
        "quality": "high",
        "temperature": 0.4,
    }
    assert resolver.resolve(_p("walkin", groups=("hr", "sales"))).params == {
        "quality": "high",
        "temperature": 0.2,
        "max_tokens": 16000,
    }

    decl_res = _res({"groups": {"first": {"params": {"q": "a"}}, "second": {"params": {"q": "b"}}}})
    assert decl_res.resolve(_p("u", groups=("second", "first"))).params == {"q": "a"}


def test_params_final_and_apply_params():
    resolver = _res(
        {
            "default": {"params": {"seed": 7}, "final": ["params"]},
            "group_order": ["sales", "hr"],
            "groups": {
                "sales": {"params": {"quality": "high", "temperature": 0.7}},
                "hr": {
                    "params": {"quality": "medium", "temperature": 0.3},
                    "final": ["params.quality"],
                },
            },
            "users": {"u": {"params": {"seed": 99, "quality": "ultra", "temperature": 0.1}}},
        }
    )
    acc = resolver.resolve(_p("u", groups=("sales", "hr")))
    assert acc.params == {"seed": 7, "quality": "medium", "temperature": 0.1}
    assert acc.final_params == frozenset({"seed", "quality"})

    std_keys = {"seed", "temperature", "max_tokens"}
    body = {"seed": 1, "temperature": 0.9, "extra_body": {"quality": "low"}}
    assert acc.apply_params(body, std_keys) == ({"seed": 7}, {"quality": "medium"})
    assert acc.apply_params({"model": "general"}, std_keys) == (
        {"seed": 7, "temperature": 0.1},
        {"quality": "medium"},
    )


# --- Budgets & rate limits ----------------------------------------------------------------------


def test_group_budgets_and_own_budget_with_final():
    resolver = _res(
        {
            "group_order": ["sales", "hr"],
            "groups": {
                "sales": {"budget": {"requests": 2}},
                "hr": {"budget": {"requests": 2}, "final": ["budget"]},
            },
            "users": {"sales": {"budget": {"requests": 3}}, "hr": {"budget": {"requests": 10}}},
        }
    )
    sales_acc = resolver.resolve(_p("sales", groups=("sales",)))
    assert sales_acc.group_budgets == (("sales", BudgetSpec(requests=2, final=False)),)
    assert sales_acc.own_budget == BudgetSpec(requests=3, final=False)

    hr_acc = resolver.resolve(_p("hr", groups=("hr",)))
    assert hr_acc.group_budgets == (("hr", BudgetSpec(requests=2, final=True)),)
    assert hr_acc.own_budget == BudgetSpec(requests=10, final=False)

    clamped = _res(
        {
            "default": {"budget": {"usd": 50.0, "requests": 100, "final": True}},
            "users": {"u": {"budget": {"usd": 200.0, "requests": 20, "tokens": 5000}}},
        }
    )
    assert clamped.resolve(_p("u")).own_budget == BudgetSpec(
        usd=50.0, requests=20, tokens=5000, final=True
    )


def test_rate_limit_peer_and_vertical_resolution():
    resolver = _res(
        {
            "default": {"rate_limit": {"rpm": 60, "tpm": 100000}},
            "groups": {
                "g1": {"rate_limit": {"rpm": 30}},
                "g2": {"rate_limit": {"rpm": 120}},
                "g3": {"rate_limit": {"rpm": 20, "final": True}},
            },
            "users": {"u": {"rate_limit": {"rpm": 500}}},
        }
    )
    assert resolver.resolve(_p("u", groups=("g1", "g2"))).rate_limit == RateLimitSpec(
        rpm=500, tpm=100000, final=False
    )
    assert resolver.resolve(_p("u", groups=("g2", "g3"))).rate_limit == RateLimitSpec(
        rpm=20, tpm=100000, final=True
    )


# --- Class ceiling & ContextVar -----------------------------------------------------------------


def test_check_class_ceiling_dominates_resolved_access():
    class_a = ClassPolicy(treatment="block", reach=["local"], jur=["ca"], tiers=["ocr"])
    class_v = ClassPolicy(treatment="vault")
    cloud_ep = SimpleNamespace(reach=frozenset({"cloud"}), jur="us")
    local_us = SimpleNamespace(reach=frozenset({"local"}), jur="us")
    local_ca = SimpleNamespace(reach=frozenset({"local"}), jur="ca")

    acc = _res({"default": {"allow": {"providers": ["openai"], "models": ["*"]}}}).resolve(_p())
    assert acc.admits_endpoint("cloud_ep", provider="openai") is None
    assert check_class_ceiling(class_a, cloud_ep) == "policy:reach"
    assert check_class_ceiling(class_a, local_us) == "policy:jur"
    assert check_class_ceiling(class_a, local_ca) is None
    assert check_class_ceiling(class_v, local_ca) == "policy:vault"
    assert check_class_ceiling(None, cloud_ep) is None


def test_current_access_contextvar_roundtrip():
    assert current_access.get() is None
    resolved = _res({}).resolve(None)
    assert isinstance(resolved, ResolvedAccess)
    token = current_access.set(resolved)
    try:
        assert current_access.get() is resolved
    finally:
        current_access.reset(token)
    assert current_access.get() is None


# --- usd budgets and unpriceable traffic --------------------------------------------------------


@pytest.mark.parametrize(
    "layer, groups",
    [
        ({"users": {"u": {"budget": {"usd": 5.0}}}}, ()),
        ({"default": {"budget": {"usd": 5.0, "tokens": 100}}}, ()),
        ({"groups": {"g": {"budget": {"usd": 5.0, "final": True}}}}, ("g",)),
        ({"fallback": {"budget": {"usd": 5.0}}}, ()),
    ],
)
def test_a_usd_only_budget_refuses_an_endpoint_that_cannot_be_priced(layer, groups):
    acc = _res(layer).resolve(_p(kind="user", groups=groups))
    assert acc.requires_priced_endpoints
    assert acc.admits_endpoint("e", rates=None) == "access:budget_unpriced"
    assert acc.admits_endpoint("e", rates=Rates(1.0, 2.0)) is None
    assert acc.admits_endpoint("e", rates=None, is_free=True) is None


@pytest.mark.parametrize(
    "layer",
    [
        {"users": {"u": {"budget": {"usd": 5.0, "requests": 100}}}},
        {"users": {"u": {"budget": {"requests": 100}}}},
        {"users": {"u": {"budget": {"tokens": 100}}}},
        {"users": {"u": {"rate_limit": {"rpm": 5}}}},
        {},
    ],
)
def test_a_requests_limit_or_no_usd_budget_lets_an_unpriced_endpoint_through(layer):
    acc = _res(layer).resolve(_p(kind="user"))
    assert not acc.requires_priced_endpoints
    assert acc.admits_endpoint("e", rates=None) is None


def test_a_group_pool_in_usd_binds_even_when_the_caller_has_a_requests_budget():
    acc = _res(
        {
            "groups": {"g": {"budget": {"usd": 5.0}}},
            "users": {"u": {"budget": {"requests": 10}}},
        }
    ).resolve(_p(kind="user", groups=("g",)))
    assert acc.admits_endpoint("e", rates=None) == "access:budget_unpriced"


def test_the_price_ceiling_still_reports_first_for_an_unpriced_endpoint():
    acc = _res(
        {"default": {"budget": {"usd": 5.0}, "deny": {"price_over": {"output": 2.0}}}}
    ).resolve(_p())
    assert acc.admits_endpoint("e", rates=None) == "access:price"
