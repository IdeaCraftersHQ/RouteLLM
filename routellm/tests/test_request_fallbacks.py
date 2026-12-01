"""Fallbacks a request names: order, checks, permission, recording.

The controller runs in process against counting fakes on 127.0.0.1.
Every router here takes the weak side and counts its calls, so the
routed pick of `default` is `a` (sibling `b`) and the walk of `backup`
lands on `d` (sibling `e`). Endpoint `x` is cloud-only, outside the
`internal` class. A refusal is checked against every fake: none may
have been called, the routed pick included.
"""

import asyncio

import pytest
from pydantic import ValidationError

from routellm.audit import Auditor, AuditRecord
from routellm.auth import Principal
from routellm.caching import CacheConfig
from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.policy import PolicyDenied, PolicyError, PrincipalPolicy, parse_policy
from routellm.request_fallbacks import (
    HEADER,
    FallbackDenied,
    FallbackInvalid,
    requested,
)
from routellm.resilience import ResilienceConfig
from routellm.routers.routers import ROUTER_CLS
from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.test_audit_server import KEY_A, KEY_B, _run
from routellm.tests.test_class_tiers import _env  # noqa: F401  (autouse env fixture)

MESSAGES = [{"role": "user", "content": "hello"}]
NAMES = ("a", "b", "c", "d", "e", "g1", "g2", "x")
CALLS: list[str] = []


class _PinWeak:
    """Always the weak side; notes the pair it was asked about."""

    def route(self, prompt, threshold, pair):
        CALLS.append(f"{pair.strong}/{pair.weak}")
        return pair.weak


ROUTER_CLS["rf_pin_weak"] = lambda **_: _PinWeak()
PIN = {"router": "rf_pin_weak", "threshold": 0.5}


def _policy(**principals):
    return parse_policy(
        {
            "classes": {
                "open": {
                    "treatment": "raw",
                    "reach": ["local", "cloud"],
                    "tiers": ["default", "backup"],
                },
                "internal": {"treatment": "raw", "reach": ["local"], "tiers": ["default"]},
            },
            "principals": principals
            or {
                "full": {"classes": ["open", "internal"], "fallbacks": True},
                "limited": {"classes": ["open"], "fallbacks": ["c"]},
                "plain": {"classes": ["open", "internal"]},
            },
        },
        "p.yaml",
    )


@pytest.fixture
def world():
    fakes = {name: FakeUpstream(name) for name in NAMES}
    CALLS.clear()

    def ep(name, **extra):
        tags = ["cloud", "jur:us"] if name == "x" else ["local", "jur:ca"]
        return {
            "model": "openai/m",
            "api_base": fakes[name].base,
            "api_key_env": "FAKE_KEY",
            "tags": tags,
            "extra": {"max_retries": 0},  # one upstream hit per attempt
            **extra,
        }

    def build(pol="default", **endpoint_extra):
        registry = EndpointRegistry.from_config(
            {
                "endpoints": {n: ep(n, **endpoint_extra.get(n, {})) for n in NAMES},
                "groups": {"pool": {"members": {"g1": 1, "g2": 1}}},
                "tiers": {
                    "default": {**PIN, "strong": "b", "weak": "a"},
                    "backup": {**PIN, "strong": "e", "weak": "d"},
                },
                "strict_registry": True,
            }
        )
        controller = Controller(
            routers=["rf_pin_weak"],
            endpoints=registry,
            default_router="rf_pin_weak",
            policy=_policy() if pol == "default" else pol,
            cache_config=CacheConfig(enabled=False),
            resilience_config=ResilienceConfig(max_retries=0, initial_backoff_ms=1),
        )
        controller.pick_random = lambda: 0.0
        return controller

    yield build, fakes
    for fake in fakes.values():
        fake.server.shutdown()


def _ask(controller, who="full", cls="open", **kwargs):
    principal = Principal(who) if who is not None else None
    return asyncio.run(
        controller.acompletion(
            model="default",
            messages=MESSAGES,
            declared_class=cls,
            principal=principal,
            **kwargs,
        )
    )


def _hits(fakes):
    return {name: len(f.hits) for name, f in fakes.items() if f.hits}


def _walk(res):
    walk = res._hidden_params["routellm_path"][-1].get("walk", [])
    return [(w["endpoint"], w["outcome"], w.get("request_fallback")) for w in walk]


# --- order ---------------------------------------------------------------------------


def test_the_routed_pick_and_its_sibling_fail_then_the_first_fallback_serves(world):
    build, fakes = world
    controller = build()
    fakes["a"].mode = fakes["b"].mode = "500"
    res = _ask(controller, fallbacks=["c", "backup"])
    assert res._hidden_params["routellm_endpoint"] == "c"
    assert _walk(res) == [
        ("a", "failed", None),
        ("b", "failed", None),
        ("c", "served", "c"),
    ]
    path = res._hidden_params["routellm_path"]
    assert path[0]["tier"] == "default" and "request_fallback" not in path[0]
    assert path[-1] == {**path[-1], "request_fallback": "c", "picked": "c"}
    assert _hits(fakes) == {"a": 1, "b": 1, "c": 1}
    # `backup` was never reached, so its router never ran.
    assert CALLS == ["b/a"]


def test_the_routed_pick_serving_leaves_every_fallback_untouched(world):
    build, fakes = world
    res = _ask(build(), fallbacks=["c", "backup"])
    assert res._hidden_params["routellm_endpoint"] == "a"
    assert _hits(fakes) == {"a": 1}
    assert all("request_fallback" not in e for e in res._hidden_params["routellm_path"])


def test_an_unavailable_fallback_is_skipped_and_the_next_one_serves(world):
    build, fakes = world
    controller = build(c={"max_concurrency": 1, "concurrency_wait_ms": 0})
    fakes["a"].mode = fakes["b"].mode = "500"

    async def run():
        held = await controller.concurrency.acquire("c", controller.endpoints.resolve("c"))
        try:
            return await controller.acompletion(
                model="default",
                messages=MESSAGES,
                declared_class="open",
                principal=Principal("full"),
                fallbacks=["c", "backup"],
            )
        finally:
            held.release()

    res = asyncio.run(run())
    assert res._hidden_params["routellm_endpoint"] == "d"
    assert _walk(res) == [
        ("a", "failed", None),
        ("b", "failed", None),
        ("c", "saturated", "c"),
        ("d", "served", "backup"),
    ]
    assert "c" not in _hits(fakes)


def test_a_fallback_tier_is_walked_with_its_router_and_brings_its_sibling(world):
    build, fakes = world
    controller = build()
    for name in ("a", "b", "d"):
        fakes[name].mode = "500"
    res = _ask(controller, fallbacks=["backup"])
    assert res._hidden_params["routellm_endpoint"] == "e"
    # The routed tier's router, then the fallback tier's, on the original prompt.
    assert CALLS == ["b/a", "e/d"]
    path = res._hidden_params["routellm_path"]
    assert [e.get("tier") for e in path] == ["default", "backup"]
    assert path[1]["request_fallback"] == "backup" and path[1]["picked"] == "d"
    assert path[-1]["fallback_from"] == "e"
    assert _walk(res)[-2:] == [("d", "failed", "backup"), ("e", "served", "backup")]
    assert fakes["d"].hits[0][2]["messages"][-1]["content"] == "hello"


def test_a_candidate_already_tried_is_not_called_again(world):
    build, fakes = world
    controller = build()
    fakes["a"].mode = fakes["b"].mode = "500"
    with pytest.raises(Exception):  # noqa: B017  (the last upstream error)
        _ask(controller, fallbacks=["b", "default"])
    assert _hits(fakes) == {"a": 1, "b": 1}


def test_a_group_fallback_walks_its_members(world):
    build, fakes = world
    controller = build()
    fakes["a"].mode = fakes["b"].mode = fakes["g1"].mode = "500"
    res = _ask(controller, fallbacks=["pool"])
    assert res._hidden_params["routellm_endpoint"] == "g2"
    assert _walk(res)[-2:] == [("g1", "failed", "pool"), ("g2", "served", "pool")]


# --- streaming -------------------------------------------------------------------------


def _stream(controller, **kwargs):
    async def run():
        stream = await controller.acompletion(
            model="default",
            messages=MESSAGES,
            declared_class="open",
            principal=Principal("full"),
            stream=True,
            **kwargs,
        )
        chunks, error = [], None
        try:
            async for chunk in stream:
                chunks.append(chunk)
        except Exception as e:
            error = e
        return stream, chunks, error

    return asyncio.run(run())


def test_a_stream_falls_over_to_a_fallback_before_its_first_chunk(world):
    build, fakes = world
    controller = build()
    fakes["a"].mode = fakes["b"].mode = "die_first"
    stream, chunks, error = _stream(controller, fallbacks=["c"])
    assert error is None and chunks
    assert stream._hidden_params["routellm_endpoint"] == "c"
    assert _hits(fakes) == {"a": 1, "b": 1, "c": 1}


def test_a_stream_never_falls_over_after_its_first_chunk(world):
    build, fakes = world
    controller = build()
    fakes["a"].mode = "die_after"
    _, chunks, error = _stream(controller, fallbacks=["c"])
    assert error is not None and chunks
    assert "c" not in _hits(fakes)


# --- refusals: nothing is called --------------------------------------------------------


@pytest.mark.parametrize(
    "who,cls,names",
    [
        ("full", "internal", ["x"]),  # the class may not reach the endpoint
        ("full", "internal", ["backup"]),  # the class may not enter the tier
        ("full", "internal", ["c", "x"]),  # the second is refused: the first never runs
        ("plain", "open", ["c"]),  # the principal may not name fallbacks
        (None, "open", ["c"]),  # no principal: auth off
        ("limited", "open", ["backup"]),  # not on the principal's list
        ("stranger", "open", ["c"]),  # a principal the policy does not list
    ],
)
def test_a_denied_fallback_is_a_403_and_no_upstream_is_called(world, who, cls, names):
    build, fakes = world
    controller = build()
    with pytest.raises(FallbackDenied) as info:
        _ask(controller, who=who, cls=cls, fallbacks=names)
    assert isinstance(info.value, PolicyDenied) and info.value.status == 403
    assert _hits(fakes) == {}
    assert CALLS == []


def test_without_a_policy_no_caller_may_name_fallbacks(world):
    build, fakes = world
    controller = build(pol=None)
    with pytest.raises(FallbackDenied):
        _ask(controller, cls=None, fallbacks=["c"])
    assert _hits(fakes) == {}


def test_a_principal_limited_to_a_list_may_use_what_it_lists(world):
    build, fakes = world
    controller = build()
    fakes["a"].mode = fakes["b"].mode = "500"
    res = _ask(controller, who="limited", fallbacks=["c"])
    assert res._hidden_params["routellm_endpoint"] == "c"


@pytest.mark.parametrize(
    "names,needle",
    [
        (["nope"], "'nope' is not a configured tier or endpoint"),
        (["openai/gpt-4o"], "provider model name is not accepted"),
        (["c", "c"], "'c' is named twice"),
        (["c", "d", "e", "g1", "g2"], "at most 4"),
        (["c", ""], "fallback 2 is empty"),
        (["z" * 200], "fallback 1 is longer than"),
    ],
)
def test_a_malformed_list_is_a_400_naming_the_entry(world, names, needle):
    build, fakes = world
    with pytest.raises(FallbackInvalid, match=needle) as info:
        _ask(build(), fallbacks=names)
    assert info.value.status == 400
    assert _hits(fakes) == {}


# --- recording ---------------------------------------------------------------------------


class _Sink:
    def __init__(self):
        self.events = []

    def write(self, event):
        self.events.append(event)


def test_the_audit_event_names_the_fallback_and_marks_its_walk_entries(world):
    build, fakes = world
    controller = build()
    fakes["a"].mode = fakes["b"].mode = "500"
    res = _ask(controller, fallbacks=["c"])
    auditor = Auditor(_Sink(), b"k" * 32, enforce=False)
    event = auditor.event(AuditRecord(request_id="r1"), "served", res=res)
    routing = event["routing"]
    assert routing["request_fallback"] == "c"
    assert [(w["endpoint"], w["outcome"], w.get("request_fallback")) for w in routing["walk"]] == [
        ("a", "failed", None),
        ("b", "failed", None),
        ("c", "served", "c"),
    ]


def test_an_unfit_fallback_is_recorded_on_the_walk(world):
    build, fakes = world
    controller = build(c={"capabilities": {"vision": False}, "strict": True})
    fakes["a"].mode = fakes["b"].mode = "500"
    image = [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]

    async def run():
        return await controller.acompletion(
            model="default",
            messages=[{"role": "user", "content": image}],
            declared_class="open",
            principal=Principal("full"),
            fallbacks=["c", "backup"],
        )

    res = asyncio.run(run())
    walk = res._hidden_params["routellm_path"][-1]["walk"]
    unfit = [w for w in walk if w["outcome"] == "unfit"]
    assert [(w["endpoint"], w["request_fallback"]) for w in unfit] == [("c", "c")]
    assert res._hidden_params["routellm_endpoint"] == "d"
    assert "c" not in _hits(fakes)


def test_metrics_count_a_served_request_fallback(world):
    pytest.importorskip("prometheus_client")
    from prometheus_client import generate_latest

    from routellm.cost import Ledger
    from routellm.metrics import Metrics, MetricsConfig, Observation

    build, _ = world
    metrics = Metrics(MetricsConfig(enabled=True), build(), ledger=Ledger())
    metrics.record(Observation(settled=True, request_fallback="served"), 0.1)
    metrics.record(Observation(settled=True, request_fallback="tried"), 0.1)
    metrics.record(Observation(settled=True), 0.1)
    text = generate_latest(metrics.registry).decode()
    assert 'routellm_request_fallbacks_total{outcome="served"} 1.0' in text
    assert 'routellm_request_fallbacks_total{outcome="tried"} 1.0' in text


# --- carriage and config -------------------------------------------------------------------


def test_the_header_and_metadata_carry_the_same_list():
    assert requested({HEADER: "c, backup"}, None) == ["c", "backup"]
    assert requested({}, {"fallbacks": ["c", "backup"]}) == ["c", "backup"]
    assert requested({}, {"fallbacks": "c,backup"}) == ["c", "backup"]
    assert requested({HEADER: "c"}, {"fallbacks": ["c"]}) == ["c"]
    assert requested({}, None) is None and requested({HEADER: ""}, None) is None
    with pytest.raises(FallbackInvalid, match="differ"):
        requested({HEADER: "c"}, {"fallbacks": ["d"]})
    with pytest.raises(FallbackInvalid, match="list of names"):
        requested({}, {"fallbacks": [1, 2]})


@pytest.mark.parametrize("bad", ["yes", [], ["c", "c"], [""]])
def test_a_principal_fallbacks_setting_is_validated(bad):
    with pytest.raises(PolicyError):
        _policy(p={"classes": ["open"], "fallbacks": bad})
    with pytest.raises(ValidationError):
        PrincipalPolicy(fallbacks=bad)


def test_a_principal_listing_an_unknown_name_stops_startup(world):
    build, _ = world
    with pytest.raises(PolicyError, match=r"principals\.p\.fallbacks: 'ghost'"):
        build(pol=_policy(p={"classes": ["open"], "fallbacks": ["ghost"]}))


# --- through the server --------------------------------------------------------------------

_SERVER = f"""
def chat(key, headers=None, body=None):
    h = H(key, **{{"X-Data-Class": "open", **(headers or {{}})}})
    r = client.post("/v1/chat/completions", json=body or BODY, headers=h)
    return [r.status_code, r.json()]
meta = {{**BODY, "metadata": {{"fallbacks": ["b"]}}}}
out = {{
    "denied": chat("{KEY_B}", {{"{HEADER}": "b"}}),
    "unknown": chat("{KEY_A}", {{"{HEADER}": "nope"}}),
    "unlisted": chat("{KEY_A}", {{"{HEADER}": "a"}}),
    "conflict": chat("{KEY_A}", {{"{HEADER}": "extra"}}, meta),
    "hits_before": len(A.hits) + len(B.hits),
    "ok": chat("{KEY_A}", body=meta),
}}
out["events"] = events()
emit(out)
"""


@pytest.mark.slow
def test_through_the_server_refusals_are_403_and_400_and_an_allowed_list_serves(tmp_path):
    out = _run(
        tmp_path,
        _SERVER,
        policy_extra={
            "principals": {
                "team-a": {"classes": ["open", "internal"], "fallbacks": ["b", "extra"]},
                "team-b": {"classes": ["open"]},
            }
        },
        config_extra={"cache": {"enabled": False}},
    )
    assert out["denied"][0] == 403 and "not allowed for this caller" in out["denied"][1]["message"]
    assert out["unknown"][0] == 400 and "'nope'" in out["unknown"][1]["message"]
    assert out["unlisted"][0] == 403 and "'a'" in out["unlisted"][1]["message"]
    assert out["conflict"][0] == 400 and "differ" in out["conflict"][1]["message"]
    assert out["hits_before"] == 0
    assert out["ok"][0] == 200
    reasons = [(e["status"], e["reason"]) for e in out["events"]]
    assert reasons[:4] == [
        (403, "fallback_denied"),
        (400, "fallback_invalid"),
        (403, "fallback_denied"),
        (400, "fallback_invalid"),
    ]
