"""Session-sticky routing: a conversation keeps its endpoint or tier side.

Request cases run the controller in process against fake upstreams on
127.0.0.1, with a stub router whose score each test sets per turn, so
"the router alone would have picked the other side" is a plain number.
Store cases drive the binding store directly with a fake clock.
"""

import asyncio
from types import SimpleNamespace
from typing import ClassVar

import pytest

import routellm.controller
from routellm.audit import Auditor, AuditRecord
from routellm.auth import Principal
from routellm.caching import CacheConfig
from routellm.config import ConfigError
from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.policy import PolicyDenied, parse_policy
from routellm.resilience import CircuitState, ResilienceConfig
from routellm.routers.base import Router
from routellm.server_config import build_session_affinity_config
from routellm.session_affinity import (
    AFFINITY_HEADER,
    BindingStore,
    SessionAffinityConfig,
    binding_key,
    opted_out,
)
from routellm.tests.fake_upstream import FakeUpstream

TEXT = [{"role": "user", "content": "explain recursion"}]
VISION = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "what is in this picture"},
            {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
        ],
    }
]


class Score(Router):
    """Stub router: the win rate is whatever the test last set."""

    value = 0.5
    calls: ClassVar[list[str]] = []

    def calculate_strong_win_rate(self, prompt):
        Score.calls.append(prompt)
        return Score.value


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    from routellm import pairing

    monkeypatch.setenv("FAKE_KEY", "sk-fake")
    monkeypatch.setenv(pairing.CATALOG_CACHE_ENV, str(tmp_path / "catalog.json"))
    monkeypatch.setattr(pairing, "_fetch_catalog", lambda: [])
    monkeypatch.setitem(routellm.controller.ROUTER_CLS, "score", lambda **kw: Score())
    Score.value = 0.5
    Score.calls = []


@pytest.fixture(scope="module")
def _upstreams():
    started = {name: FakeUpstream(name.upper()) for name in ("s", "m", "w", "x", "y", "p1", "p2")}
    yield started
    for fake in started.values():
        fake.server.shutdown()
        fake.server.server_close()


@pytest.fixture
def fakes(_upstreams):
    for fake in _upstreams.values():
        fake.mode = "ok"
        fake.hits.clear()
    return _upstreams


def _ep(fake, **extra):
    return {"model": "openai/m", "api_base": fake.base, "api_key_env": "FAKE_KEY", **extra}


def _flat(fakes, s_caps=None, w_caps=None):
    """One tier, `default`: strong `s`, weak `w`; plus `other`: `x` / `y`."""
    return {
        "endpoints": {
            "s": _ep(fakes["s"], capabilities=s_caps or {"vision": False}),
            "w": _ep(fakes["w"], capabilities=w_caps or {"vision": True}),
            "x": _ep(fakes["x"]),
            "y": _ep(fakes["y"]),
        },
        "tiers": {
            "default": {"threshold": 0.5, "strong": "s", "weak": "w"},
            "other": {"threshold": 0.5, "strong": "x", "weak": "y"},
        },
    }


def _nested(fakes):
    """`default`: strong is tier `mid` (s / m), weak is `w`. 0.5 lands on m."""
    return {
        "endpoints": {n: _ep(fakes[n]) for n in ("s", "m", "w")},
        "tiers": {
            "mid": {"threshold": 0.7, "strong": "s", "weak": "m"},
            "default": {"threshold": 0.3, "strong": "mid", "weak": "w"},
        },
    }


def _controller(config, mode="endpoint", enabled=True, **kwargs):
    kwargs.setdefault("cache_config", CacheConfig(enabled=False))
    affinity = (
        SessionAffinityConfig(enabled=True, mode=mode, ttl_s=60, max_sessions=100)
        if enabled
        else None
    )
    return Controller(
        routers=["score"],
        endpoints=EndpointRegistry.from_config(config),
        default_router="score",
        session_affinity=affinity,
        **kwargs,
    )


def _ask(controller, score, model="default", messages=TEXT, session="conv-1", **kwargs):
    Score.value = score
    return asyncio.run(
        controller.acompletion(model=model, messages=messages, session=session, **kwargs)
    )


def _served(res):
    return res._hidden_params["routellm_endpoint"]


def _first(res):
    return res._hidden_params["routellm_path"][0]


# --- the core promise ---------------------------------------------------------


def test_turn_two_reuses_turn_ones_endpoint_against_the_router(fakes):
    controller = _controller(_flat(fakes))
    assert _served(_ask(controller, 0.9)) == "s"

    res = _ask(controller, 0.1)  # alone, the router takes `w`
    assert _served(res) == "s"
    assert _first(res)["sticky"] == "hit"
    assert _first(res)["sticky_side"] == "strong"
    assert len(Score.calls) == 1  # the bound turn paid for no router call


def test_first_turn_is_a_miss_and_binds(fakes):
    controller = _controller(_flat(fakes))
    res = _ask(controller, 0.1)
    assert _served(res) == "w"
    assert _first(res)["sticky"] == "miss"
    assert _served(_ask(controller, 0.9)) == "w"


def test_nested_tiers_reuse_the_leaf_one_level_down(fakes):
    controller = _controller(_nested(fakes))
    assert _served(_ask(controller, 0.5)) == "m"
    assert _served(_ask(controller, 0.95)) == "m"
    assert _served(_ask(controller, 0.05)) == "m"


def test_a_pool_member_that_served_is_tried_first_on_its_side(fakes):
    p1, p2 = fakes["p1"], fakes["p2"]
    p1.mode = "500"
    config = {
        "endpoints": {
            "p1": _ep(p1, tags=["pool"], quality=90),
            "p2": _ep(p2, tags=["pool"], quality=80),
            "s": _ep(fakes["s"]),
        },
        "tiers": {
            "default": {
                "threshold": 0.5,
                "strong": "s",
                "weak": {"select": "tag:pool", "order": "quality_desc", "pool": 2},
            }
        },
    }
    controller = _controller(config, resilience_config=ResilienceConfig(max_retries=0))
    assert _served(_ask(controller, 0.1)) == "p2"  # p1 failed, its pool mate served
    p1.mode, tried = "ok", len(p1.hits)
    res = _ask(controller, 0.1)
    assert _served(res) == "p2"
    assert _first(res)["sticky"] == "hit"
    assert len(p1.hits) == tried
    assert _served(_ask(controller, 0.9)) == "p2"


def test_disabled_by_default_changes_nothing(fakes):
    controller = _controller(_flat(fakes), enabled=False)
    assert controller.session_affinity is None
    assert _served(_ask(controller, 0.9)) == "s"
    res = _ask(controller, 0.1)
    assert _served(res) == "w"
    assert "sticky" not in _first(res)


def test_a_disabled_section_builds_nothing(fakes):
    config = SessionAffinityConfig()
    assert config.enabled is False
    controller = Controller(
        routers=["score"],
        endpoints=EndpointRegistry.from_config(_flat(fakes)),
        cache_config=CacheConfig(enabled=False),
        session_affinity=config,
    )
    assert controller.session_affinity is None


def test_no_session_id_is_routed_as_always(fakes):
    controller = _controller(_flat(fakes))
    _ask(controller, 0.9, session=None)
    res = _ask(controller, 0.1, session=None)
    assert _served(res) == "w"
    assert "sticky" not in _first(res)


# --- floor mode ---------------------------------------------------------------


def test_floor_never_drops_below_the_strongest_side_seen(fakes):
    controller = _controller(_nested(fakes), mode="floor")
    assert _served(_ask(controller, 0.5)) == "m"  # root: strong, mid: weak
    res = _ask(controller, 0.05)  # alone: `w`
    assert _served(res) == "m"  # held at the root's strong side, mid routed normally
    assert _first(res)["sticky"] == "hit"
    assert _served(_ask(controller, 0.95)) == "s"  # free to go up
    assert _served(_ask(controller, 0.05)) == "s"  # and stays there


def test_floor_starting_weak_moves_up_freely(fakes):
    controller = _controller(_flat(fakes), mode="floor")
    assert _served(_ask(controller, 0.1)) == "w"
    assert _served(_ask(controller, 0.9)) == "s"
    assert _served(_ask(controller, 0.1)) == "s"


# --- every check the normal path applies still applies ------------------------


def test_a_new_capability_requirement_breaks_and_rebinds(fakes):
    controller = _controller(_flat(fakes))
    assert _served(_ask(controller, 0.9)) == "s"  # `s` is blind

    res = _ask(controller, 0.9, messages=VISION)
    assert _served(res) == "w"
    assert _first(res)["sticky"] == "rebound"
    assert _first(res)["sticky_reason"] == "capability:vision"

    assert _served(_ask(controller, 0.9)) == "w"  # rebound to what served


def test_floor_gives_way_to_a_capability_requirement(fakes):
    controller = _controller(_flat(fakes), mode="floor")
    _ask(controller, 0.9)
    res = _ask(controller, 0.9, messages=VISION)
    assert _served(res) == "w"
    assert _first(res)["sticky"] == "rebound"
    assert _first(res)["sticky_reason"] == "capability:vision"


def test_a_cooling_bound_endpoint_is_skipped_and_the_session_rebinds(fakes):
    clock = Clock(1_800_000_000.0)
    controller = _controller(_flat(fakes), resilience_config=ResilienceConfig(max_retries=0))
    controller.resilience.clock = clock
    assert _served(_ask(controller, 0.9)) == "s"

    controller.resilience.cooldowns["s"] = clock.now + 100
    res = _ask(controller, 0.1)
    assert _served(res) == "w"
    assert _first(res)["sticky"] == "rebound"
    assert _first(res)["sticky_reason"] == "cooling"
    assert len(fakes["s"].hits) == 1

    clock.now += 200  # `s` is back, but the session now lives on `w`
    assert _served(_ask(controller, 0.9)) == "w"


def test_an_open_breaker_is_not_reused(fakes):
    controller = _controller(_flat(fakes), resilience_config=ResilienceConfig(max_retries=0))
    _ask(controller, 0.9)
    cb = controller.resilience.get_cb("s")
    cb.state = CircuitState.OPEN
    cb.last_failure_time = 10**15  # far in the future: stays open
    res = _ask(controller, 0.1)
    assert _served(res) == "w"
    assert _first(res)["sticky_reason"] == "breaker"
    assert cb.state is CircuitState.OPEN  # the check moved no breaker


def test_a_bound_endpoint_failing_upstream_falls_back_and_rebinds(fakes):
    controller = _controller(_flat(fakes), resilience_config=ResilienceConfig(max_retries=0))
    assert _served(_ask(controller, 0.9)) == "s"
    fakes["s"].mode = "500"
    res = _ask(controller, 0.1)
    assert _served(res) == "w"
    assert _first(res)["sticky"] == "rebound"
    assert _first(res)["sticky_reason"] == "fallback"
    fakes["s"].mode = "ok"
    assert _served(_ask(controller, 0.9)) == "w"


def test_another_tier_is_routed_on_its_own(fakes):
    controller = _controller(_flat(fakes))
    _ask(controller, 0.9)
    res = _ask(controller, 0.1, model="other")
    assert _served(res) == "y"
    assert _first(res)["sticky"] == "rebound"
    assert _first(res)["sticky_reason"] == "route"


def test_a_request_level_router_still_sticks_inside_its_tier(fakes):
    controller = _controller(_flat(fakes))
    _ask(controller, 0.9)
    res = _ask(controller, 0.1, model="default:router-score-0.5")
    assert _served(res) == "s"
    assert _first(res)["sticky"] == "hit"


def test_an_unknown_request_router_is_refused_even_when_bound(fakes):
    controller = _controller(_flat(fakes))
    _ask(controller, 0.9)
    with pytest.raises(routellm.controller.RoutingError):
        _ask(controller, 0.1, model="default:router-nosuch-0.5")


# --- isolation ----------------------------------------------------------------


def test_two_principals_with_one_session_id_do_not_share_a_binding(fakes):
    controller = _controller(_flat(fakes))
    _ask(controller, 0.9, principal=Principal("alice"))
    res = _ask(controller, 0.1, principal=Principal("bob"))
    assert _served(res) == "w"
    assert _first(res)["sticky"] == "miss"
    assert _served(_ask(controller, 0.1, principal=Principal("alice"))) == "s"


def test_the_key_separates_principal_class_and_session():
    keys = {
        binding_key(None, None, "a"),
        binding_key("alice", None, "a"),
        binding_key("bob", None, "a"),
        binding_key("alice", "secret", "a"),
        binding_key("alice", None, "b"),
    }
    assert len(keys) == 5
    assert "conv-secret" not in binding_key(None, None, "conv-secret")


def _policy_config(fakes):
    tags = {"s": ["cloud", "jur:us"], "w": ["local", "jur:ca"], "m": ["local", "jur:ca"]}
    return {
        "endpoints": {n: _ep(fakes[n], tags=t) for n, t in tags.items()},
        "tiers": {
            "default": {"threshold": 0.5, "strong": "s", "weak": "w"},
            "private": {"router": "score", "threshold": 0.5, "strong": "w", "weak": "m"},
        },
        "strict_registry": True,
    }


def _policy():
    return parse_policy(
        {
            "classes": {
                "secret": {
                    "treatment": "block",
                    "reach": ["local"],
                    "jur": ["ca"],
                    "tiers": ["private"],
                },
                "open": {"treatment": "raw", "reach": ["local", "cloud"], "tiers": ["default"]},
            }
        },
        "p.yaml",
    )


def test_a_class_the_bound_endpoint_may_not_serve_is_handled_as_without_stickiness(fakes):
    controller = _controller(_policy_config(fakes), policy=_policy(), strict_registry=True)
    who = Principal("alice", allowed_classes=("open", "secret"))
    res = _ask(controller, 0.9, model="default", declared_class="open", principal=who)
    assert _served(res) == "s"

    with pytest.raises(PolicyDenied):
        _ask(controller, 0.9, model="default", declared_class="secret", principal=who)

    res = _ask(controller, 0.1, model="private", declared_class="secret", principal=who)
    assert _served(res) == "m"  # what the router picks, never the bound cloud leaf
    assert _first(res)["sticky"] == "miss"
    assert len(fakes["s"].hits) == 1


def test_a_policy_denial_on_the_bound_endpoint_routes_normally(fakes):
    controller = _controller(_flat(fakes))
    _ask(controller, 0.9)
    real = controller._can_serve
    controller._can_serve = lambda n, r: "policy:open:reach" if n == "s" else real(n, r)
    res = _ask(controller, 0.1)
    assert _served(res) == "w"
    assert _first(res)["sticky_reason"] == "policy:open:reach"


def test_a_bound_leaf_that_fails_its_check_steers_no_level_above_it(fakes):
    # `mid` still passes as a tier, so only checking the leaf itself
    # keeps the root level with its router rather than held on `mid`.
    controller = _controller(_nested(fakes))
    assert _served(_ask(controller, 0.5)) == "m"
    real = controller._can_serve
    controller._can_serve = lambda n, r: "policy:open:reach" if n == "m" else real(n, r)
    res = _ask(controller, 0.05)
    assert _served(res) == "w"
    assert _first(res)["sticky"] == "rebound"
    assert "sticky_side" not in _first(res)


# --- opt-out ------------------------------------------------------------------


def test_opt_out_skips_read_and_write(fakes):
    controller = _controller(_flat(fakes))
    res = _ask(controller, 0.9, sticky=False)
    assert _first(res)["sticky"] == "off"
    res = _ask(controller, 0.1)
    assert _served(res) == "w"  # turn one wrote nothing
    assert _first(res)["sticky"] == "miss"
    res = _ask(controller, 0.9, sticky=False)
    assert _served(res) == "s"  # and a bound session reads nothing
    assert _served(_ask(controller, 0.9)) == "w"  # nor was the binding moved


def test_opt_out_header():
    assert opted_out({AFFINITY_HEADER: "off"})
    assert opted_out({AFFINITY_HEADER: " OFF "})
    assert not opted_out({AFFINITY_HEADER: "on"})
    assert not opted_out({})


# --- streaming ----------------------------------------------------------------


def test_a_stream_binds_once_its_first_chunk_committed(fakes):
    controller = _controller(_flat(fakes))

    async def turn(score):
        Score.value = score
        stream = await controller.acompletion(
            model="default", messages=TEXT, session="conv-1", stream=True
        )
        bound = len(controller.session_affinity.store)
        async for _ in stream:
            pass
        return stream, bound

    stream, bound = asyncio.run(turn(0.9))
    assert bound == 1  # before the body was read
    stream, _ = asyncio.run(turn(0.1))
    assert stream._hidden_params["routellm_endpoint"] == "s"


def test_a_stream_that_never_started_binds_what_served_instead(fakes):
    controller = _controller(_flat(fakes), resilience_config=ResilienceConfig(max_retries=0))
    fakes["s"].mode = "die_first"

    async def turn(score):
        Score.value = score
        stream = await controller.acompletion(
            model="default", messages=TEXT, session="conv-1", stream=True
        )
        async for _ in stream:
            pass
        return stream

    assert asyncio.run(turn(0.9))._hidden_params["routellm_endpoint"] == "w"
    fakes["s"].mode = "ok"
    assert asyncio.run(turn(0.9))._hidden_params["routellm_endpoint"] == "w"


# --- the store ----------------------------------------------------------------


def test_bindings_expire_after_the_idle_ttl(fakes):
    controller = _controller(_flat(fakes))
    clock = Clock()
    controller.session_affinity.store.clock = clock
    _ask(controller, 0.9)
    clock.now += 59
    assert _served(_ask(controller, 0.1)) == "s"  # a read refreshes it
    clock.now += 61
    res = _ask(controller, 0.1)
    assert _served(res) == "w"
    assert _first(res)["sticky"] == "miss"


def test_store_ttl_and_lru():
    clock = Clock()
    store = BindingStore(ttl_s=10, max_sessions=2, clock=clock)
    store.update("a", lambda old: SimpleNamespace(endpoint="x"))
    store.update("b", lambda old: SimpleNamespace(endpoint="y"))
    assert store.get("a").endpoint == "x"  # `b` is now least recently used
    store.update("c", lambda old: SimpleNamespace(endpoint="z"))
    assert store.get("b") is None
    assert len(store) == 2
    clock.now += 11
    assert store.get("a") is None and store.get("c") is None
    assert len(store) == 0


# --- config and audit ---------------------------------------------------------


def test_config_section_defaults_and_strictness():
    config = build_session_affinity_config({})
    assert (config.enabled, config.mode) == (False, "endpoint")
    assert config.ttl_s > 0 and config.max_sessions > 0
    config = build_session_affinity_config({"session_affinity": {"enabled": True, "mode": "floor"}})
    assert config.enabled and config.mode == "floor"
    for bad in ({"ttl": 5}, {"mode": "tier"}, {"ttl_s": 0}, {"max_sessions": 0}):
        with pytest.raises(ConfigError):
            build_session_affinity_config({"session_affinity": bad})


def test_the_audit_event_carries_the_sticky_outcome():
    auditor = Auditor(SimpleNamespace(emit=lambda e: None, close=lambda: None), b"k", enforce=False)
    path = [{"tier": "default", "picked": "w", "sticky": "rebound", "sticky_reason": "cooling"}]
    res = SimpleNamespace(_hidden_params={"routellm_path": path, "routellm_endpoint": "w"})
    event = auditor.event(AuditRecord(request_id="r"), "ok", res=res)
    assert event["routing"]["sticky"] == "rebound"
    assert event["routing"]["sticky_reason"] == "cooling"
