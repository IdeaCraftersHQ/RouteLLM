"""Weighted groups of sibling endpoints as tier sides.

Request cases run the controller in process against counting fakes on
127.0.0.1, with the weighted draw fixed by an injected number. Startup
cases check that every walk over a tier's reachable endpoints sees a
group as its members.
"""

import asyncio
import dataclasses

import pytest
from pydantic import ValidationError

from routellm.caching import CacheConfig
from routellm.capabilities import side_capabilities
from routellm.comparison_config import tier_is_local_only
from routellm.controller import Controller
from routellm.egress_gate import build_egress_gates
from routellm.endpoints import EndpointRegistry
from routellm.pairing import CATALOG_CACHE_ENV, _capability_matrix, write_snapshot
from routellm.policy import PolicyError, parse_policy
from routellm.requirements import derive
from routellm.resilience import EndpointsCooling, ResilienceConfig
from routellm.routers.routers import ROUTER_CLS
from routellm.session_affinity import SessionAffinity, SessionAffinityConfig
from routellm.tests.fake_upstream import FakeUpstream

NOW = 1_800_000_000.0
MESSAGES = [{"role": "user", "content": "hi"}]
LOCAL = "http://127.0.0.1:1/v1"
IMAGE = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "what"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }
]


class _PinStrong:
    def route(self, prompt, threshold, pair):
        return pair.strong


ROUTER_CLS["pin_strong"] = lambda **_: _PinStrong()


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_KEY", "-".join(["val", "fake", "0"]))
    monkeypatch.setenv("KEY_A", "-".join(["val", "alpha", "1"]))
    monkeypatch.setenv("KEY_B", "-".join(["val", "bravo", "2"]))
    catalog = tmp_path / "models_dev.json"
    write_snapshot(catalog, [])
    monkeypatch.setenv(CATALOG_CACHE_ENV, str(catalog))


def ep(base=LOCAL, tags=(), **extra):
    return {
        "model": "openai/m",
        "api_base": base,
        "api_key_env": "FAKE_KEY",
        "tags": list(tags),
        **extra,
    }


def _world(
    modes=("ok", "ok", "ok"), weights=(1, 1, 1), spare_mode="ok", strong="spare", weak="pool"
):
    fakes = {f"g{i}": FakeUpstream(f"G{i}", mode) for i, mode in enumerate(modes, 1)}
    fakes["spare"] = FakeUpstream("S", spare_mode)
    config = {
        "endpoints": {name: ep(fake.base) for name, fake in fakes.items()},
        "groups": {"pool": {"members": dict(zip(["g1", "g2", "g3"], weights, strict=True))}},
        # The suite's random router takes the weak side.
        "tiers": {
            "default": {"router": "random", "threshold": 0.0, "strong": strong, "weak": weak}
        },
    }
    return fakes, config


def _controller(config, draws=(0.0,), **kwargs):
    kwargs.setdefault("cache_config", CacheConfig(enabled=False))
    controller = Controller(
        routers=["random"],
        endpoints=EndpointRegistry.from_config(config),
        default_router="random",
        default_threshold=0.0,
        resilience_config=ResilienceConfig(rate_limit_cooldown=True, max_retries=0),
        progress_bar=False,
        **kwargs,
    )
    controller.resilience.clock = lambda: NOW
    seq = list(draws)
    controller.pick_random = lambda: seq.pop(0) if len(seq) > 1 else seq[0]
    return controller


def _ask(controller, messages=MESSAGES, model="default", **kwargs):
    return asyncio.run(controller.acompletion(model=model, messages=messages, **kwargs))


def _path(res):
    return res._hidden_params["routellm_path"]


def _steps(res):
    return [(w["endpoint"], w.get("group"), w["outcome"]) for w in _path(res)[-1].get("walk", [])]


def _hits(fakes):
    return {name: len(fake.hits) for name, fake in fakes.items() if fake.hits}


# --- config --------------------------------------------------------------------------------


def _registry(groups, tiers=None, **endpoints):
    eps = {"a": ep(), "b": ep(), **endpoints}
    return EndpointRegistry.from_config({"endpoints": eps, "groups": groups, "tiers": tiers or {}})


def test_a_group_may_be_a_tier_side():
    registry = _registry(
        {"pool": {"members": {"a": 3, "b": 1}}},
        {"t": {"strong": "pool", "weak": "a"}},
    )
    assert registry.group_members("pool") == ["a", "b"]
    assert registry.expand("pool") == ["a", "b"] and registry.expand("a") == ["a"]


@pytest.mark.parametrize(
    ("groups", "tiers", "match"),
    [
        ({"a": {"members": {"b": 1}}}, None, "both a group and an endpoint: a"),
        (
            {"t": {"members": {"a": 1}}},
            {"t": {"strong": "a", "weak": "b"}},
            "both a group and a tier: t",
        ),
        ({"g": {"members": {"t": 1}}}, {"t": {"strong": "a", "weak": "b"}}, "member 't' is a tier"),
        ({"g": {"members": {"h": 1}}, "h": {"members": {"a": 1}}}, None, "member 'h' is a group"),
        ({"g": {"members": {"nope": 1}}}, None, "member 'nope' is not configured"),
    ],
)
def test_group_names_and_members_are_held_to_the_namespace(groups, tiers, match):
    with pytest.raises(ValueError, match=match):
        _registry(groups, tiers)


@pytest.mark.parametrize(
    "spec",
    [
        {"members": {}},
        {"members": {"a": 0}},
        {"members": {"a": -2}},
        {"members": {"a": True}},
        {"members": {"a": 1}, "weights": {"a": 1}},
        {"member": {"a": 1}},
        None,
    ],
)
def test_a_malformed_group_is_refused(spec):
    with pytest.raises((ValidationError, ValueError, TypeError)):
        _registry({"g": spec})


def test_an_unknown_tier_side_still_fails_and_lists_groups():
    with pytest.raises(ValueError, match="names unknown weak 'poool'") as exc:
        _registry({"pool": {"members": {"a": 1}}}, {"t": {"strong": "a", "weak": "poool"}})
    assert "pool" in str(exc.value)


# --- the pick and the in-side fallback -------------------------------------------------------


def test_the_pick_is_drawn_by_weight_then_the_rest_follow_in_declared_order():
    fakes, config = _world(modes=("500", "500", "ok"), weights=(1, 2, 1))
    res = _ask(_controller(config, draws=(0.5,)))  # 0.5 * 4 = 2 lands on g2
    assert res.choices[0].message.content == "hello from G3"
    assert _steps(res) == [
        ("g2", "pool", "failed"),
        ("g1", "pool", "failed"),
        ("g3", "pool", "served"),
    ]
    assert "spare" not in _hits(fakes)
    assert _path(res)[-1]["group"] == "pool" and _path(res)[-1]["picked"] == "pool"
    assert res._hidden_params["routellm_endpoint"] == "g3"


def test_the_whole_group_fails_before_the_other_side_is_tried():
    _fakes, config = _world(modes=("500", "500", "500"))
    res = _ask(_controller(config))
    assert res.choices[0].message.content == "hello from S"
    assert [s[0] for s in _steps(res)] == ["g1", "g2", "g3", "spare"]
    assert _path(res)[-1]["fallback_from"] == "spare"


def test_a_cooling_member_is_not_drawn_and_is_listed_last():
    fakes, config = _world(modes=("ok", "500", "ok"))
    controller = _controller(config, draws=(0.0,))
    controller.resilience.cooldowns["g1"] = NOW + 60
    res = _ask(controller)
    assert res.choices[0].message.content == "hello from G3"
    assert _steps(res) == [
        ("g2", "pool", "failed"),
        ("g3", "pool", "served"),
    ]
    assert "g1" not in _hits(fakes)


def test_every_member_cooling_and_the_other_side_too_is_endpoints_cooling():
    fakes, config = _world()
    controller = _controller(config)
    for name, until in (("g1", 30), ("g2", 20), ("g3", 50), ("spare", 40)):
        controller.resilience.cooldowns[name] = NOW + until
    with pytest.raises(EndpointsCooling) as exc:
        _ask(controller)
    assert set(exc.value.endpoints) == {"g1", "g2", "g3", "spare"}
    assert exc.value.retry_after == 20
    assert _hits(fakes) == {}


def test_a_member_that_cannot_serve_the_request_is_never_tried():
    fakes, config = _world()
    config["endpoints"]["g1"]["capabilities"] = {"vision": False}
    for name in ("g2", "g3", "spare"):
        config["endpoints"][name]["capabilities"] = {"vision": True}
    res = _ask(_controller(config, draws=(0.0,)), messages=IMAGE)
    assert res.choices[0].message.content == "hello from G2"
    assert "g1" not in _hits(fakes)


def test_a_group_on_the_sibling_side_is_walked_the_same_way():
    _fakes, config = _world(modes=("ok", "ok", "ok"), spare_mode="500", strong="pool", weak="spare")
    res = _ask(_controller(config, draws=(0.9,)))
    assert res.choices[0].message.content == "hello from G3"
    assert _path(res)[-1]["fallback_group"] == "pool"
    assert _path(res)[-1]["fallback_from"] == "pool"
    assert _steps(res) == [("spare", None, "failed"), ("g3", "pool", "served")]


def test_a_member_may_use_keys():
    _fakes, config = _world()
    ka, kb = FakeUpstream("KA", "429"), FakeUpstream("KB")
    config["endpoints"]["g1"] = {
        "model": "openai/m",
        "keys": [
            {"name": "ka", "api_key_env": "KEY_A", "api_base": ka.base},
            {"name": "kb", "api_key_env": "KEY_B", "api_base": kb.base},
        ],
    }
    res = _ask(_controller(config, draws=(0.0,)))
    assert res.choices[0].message.content == "hello from KB"
    assert [(w["endpoint"], w.get("key"), w.get("group")) for w in _path(res)[-1]["walk"]] == [
        ("g1", "ka", "pool"),
        ("g1", "kb", "pool"),
    ]
    assert _path(res)[-1]["key"] == "kb"


# --- class: a member the request's class may not use --------------------------------------------


POLICY = parse_policy(
    {
        "classes": {
            c: {"treatment": "raw", "reach": ["local", "cloud"], "tiers": ["default"]}
            for c in ("general", "internal")
        }
    },
    "p.yaml",
)
GATE = {"name": "gated", "select": "tag:gated", "deny_classes": ["internal"]}


def _gated():
    fakes = {n: FakeUpstream(n) for n in ("gat", "loc", "loc2")}
    tags = {
        "gat": ["cloud", "gated", "jur:us"],
        "loc": ["local", "jur:ca"],
        "loc2": ["local", "jur:ca"],
    }
    registry = EndpointRegistry.from_config(
        {
            "endpoints": {n: ep(f.base, tags[n]) for n, f in fakes.items()},
            "groups": {"mix": {"members": {"gat": 100, "loc": 1}}},
            "tiers": {
                "default": {
                    "router": "pin_strong",
                    "threshold": 0.0,
                    "strong": "mix",
                    "weak": "loc2",
                }
            },
            "strict_registry": True,
        }
    )
    controller = Controller(
        routers=["random"],
        endpoints=registry,
        policy=POLICY,
        strict_registry=True,
        egress_gates=build_egress_gates({"egress_gates": [GATE]}, registry),
        cache_config=CacheConfig(enabled=False),
    )
    controller.resilience.config.max_retries = 0
    controller.pick_random = lambda: 0.0
    return fakes, controller


def test_a_member_the_class_may_not_use_is_never_tried():
    fakes, controller = _gated()
    res = _ask(controller, declared_class="internal")
    assert _hits(fakes) == {"loc": 1}
    assert _path(res)[-1]["group"] == "mix"


def test_the_same_group_draws_the_gated_member_for_a_class_it_admits():
    fakes, controller = _gated()
    _ask(controller, declared_class="general")
    assert _hits(fakes) == {"gat": 1}


def test_an_egress_gate_judges_a_tier_by_its_group_members():
    _fakes, controller = _gated()
    gates = controller.egress_gates
    assert gates.denial(controller.endpoints, "default", "internal") == "gate:gated:class:internal"
    assert gates.denial(controller.endpoints, "mix", "internal") == "gate:gated:class:internal"
    assert controller._can_serve("mix", _reqs("internal")) is None


def _reqs(data_class):
    return dataclasses.replace(derive(MESSAGES, {}, "default"), data_class=data_class)


# --- startup checks see a group as its members -------------------------------------------------


def test_class_to_tier_reachability_walks_group_members():
    eps = {
        "loc": ep(tags=["local", "jur:ca"]),
        "loc2": ep(tags=["local", "jur:ca"]),
        "cld": ep(base="https://cloud.example.com/v1", tags=["cloud", "jur:us"]),
    }
    registry = EndpointRegistry.from_config(
        {
            "endpoints": eps,
            "groups": {"grp": {"members": {"loc2": 1, "cld": 1}}},
            "tiers": {
                "private": {"router": "random", "strong": "loc", "weak": "grp"},
                "default": {"router": "random", "strong": "private", "weak": "loc"},
            },
        }
    )
    policy = parse_policy(
        {"classes": {"secret": {"treatment": "block", "reach": ["local"], "tiers": ["private"]}}},
        "p.yaml",
    )
    with pytest.raises(PolicyError) as exc:
        Controller(routers=["random"], endpoints=registry, policy=policy)
    assert "leaf 'cld'" in str(exc.value) and "group 'grp'" in str(exc.value)


def test_strict_registry_accepts_a_group_side_and_routes_it():
    _fakes, config = _world()
    config["strict_registry"] = True
    res = _ask(_controller(config, strict_registry=True))
    assert res._hidden_params["routellm_endpoint"] == "g1"


def test_tier_capabilities_and_models_listing_union_the_members():
    _fakes, config = _world()
    config["endpoints"]["g2"]["capabilities"] = {"vision": True}
    config["endpoints"]["spare"]["capabilities"] = {"vision": False}
    controller = _controller(config)
    assert controller._tier_caps["default"].vision is True  # what GET /v1/models lists
    caps = side_capabilities("pool", controller.endpoints, controller._tier_caps)
    assert caps.vision is True
    matrix = _capability_matrix(controller.endpoints)
    assert "vision=g2" in next(line for line in matrix.splitlines() if "(tier)" in line)


def test_a_tier_of_local_groups_is_local_only_for_transcription_and_comparison():
    config = {
        "endpoints": {"a": ep(tags=["local"]), "b": ep(tags=["local"])},
        "groups": {"pool": {"members": {"a": 1, "b": 1}}},
        "tiers": {"private": {"strong": "pool", "weak": "a"}},
    }
    assert tier_is_local_only(EndpointRegistry.from_config(config), "private")
    with pytest.raises(ValueError, match="local-only"):
        EndpointRegistry.from_config(
            {**config, "transcriber": {"api_base": "http://stt.example.com/v1"}}
        )


def test_session_affinity_reaches_a_group_through_its_members():
    registry = _registry(
        {"pool": {"members": {"a": 1, "b": 1}}}, {"t": {"strong": "pool", "weak": "a"}}
    )
    affinity = SessionAffinity(SessionAffinityConfig(enabled=True), registry)
    assert affinity.reach("pool") == {"a", "b"}
    assert affinity.reach("t") == {"a", "b"}


def test_a_session_bound_to_a_member_is_steered_back_to_it():
    _fakes, config = _world()
    controller = _controller(
        config, draws=(0.9, 0.0), session_affinity=SessionAffinityConfig(enabled=True)
    )
    first = _ask(controller, session="s1")
    second = _ask(controller, session="s1")
    assert first._hidden_params["routellm_endpoint"] == "g3"
    assert second._hidden_params["routellm_endpoint"] == "g3"
    assert _path(second)[0]["sticky"] == "hit"
