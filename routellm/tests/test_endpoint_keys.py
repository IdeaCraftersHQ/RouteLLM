"""Several keys behind one endpoint: config, selection, cooling, fallback.

Every upstream is a counting fake on 127.0.0.1; a key either points at
its own fake (`api_base` per key) or shares the endpoint's, in which
case the `Authorization` header says which key was used. Time is a fake
clock and the weighted draw an injected number, so nothing is
statistical. Key values are built from parts and never match a real
provider's format.
"""

import asyncio

import pytest
from pydantic import ValidationError

from routellm.controller import Controller
from routellm.endpoints import Endpoint, EndpointRegistry
from routellm.resilience import EndpointsCooling, ResilienceConfig
from routellm.session_affinity import SessionAffinityConfig
from routellm.targets import weighted_order
from routellm.tests.fake_upstream import FakeUpstream

NOW = 1_800_000_000.0
MESSAGES = [{"role": "user", "content": "hi"}]
SECRET_A = "-".join(["val", "alpha", "93c1e7"])
SECRET_B = "-".join(["val", "bravo", "52d0a4"])
SECRET_C = "-".join(["val", "charlie", "07be19"])


class Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("KEY_A", SECRET_A)
    monkeypatch.setenv("KEY_B", SECRET_B)
    monkeypatch.setenv("KEY_C", SECRET_C)
    monkeypatch.setenv("SPARE_KEY", "-".join(["val", "spare", "11"]))


def _config(keys, spare_mode="ok", **cloud):
    spare = FakeUpstream("S", spare_mode)
    config = {
        "endpoints": {
            "cloud": {"model": "openai/m", "keys": keys, **cloud},
            "spare": {"model": "openai/m", "api_base": spare.base, "api_key_env": "SPARE_KEY"},
        },
        # The suite's random router takes the weak side.
        "tiers": {
            "default": {"router": "random", "threshold": 0.0, "strong": "spare", "weak": "cloud"}
        },
    }
    return config, spare


def _controller(config, clock=None, draws=(0.0,), **resilience):
    resilience.setdefault("rate_limit_cooldown", True)
    resilience.setdefault("max_retries", 2)
    resilience.setdefault("initial_backoff_ms", 1)
    controller = Controller(
        routers=["random"],
        endpoints=EndpointRegistry.from_config(config),
        default_router="random",
        default_threshold=0.0,
        resilience_config=ResilienceConfig(**resilience),
        progress_bar=False,
        session_affinity=config.pop("_affinity", None),
    )
    controller.cache.config.enabled = False
    controller.resilience.clock = clock or Clock()
    seq = list(draws)
    controller.pick_random = lambda: seq.pop(0) if len(seq) > 1 else seq[0]
    return controller


def _ask(controller, **kwargs):
    return asyncio.run(controller.acompletion(model="default", messages=MESSAGES, **kwargs))


def _path(res):
    return res._hidden_params["routellm_path"]


def _steps(res):
    return [
        (w["endpoint"], w.get("key"), w["outcome"], w.get("failure_class"))
        for w in _path(res)[-1].get("walk", [])
    ]


def _auth(fake):
    out = []
    for _p, headers, _body in fake.hits:
        value = {k.lower(): v for k, v in headers.items()}.get("authorization", "")
        out.append(value.removeprefix("Bearer "))
    return out


def _two(a_mode="429", b_mode="ok", **a_attrs):
    a, b = FakeUpstream("A", a_mode), FakeUpstream("B", b_mode)
    for name, value in a_attrs.items():
        setattr(a, name, value)
    keys = [
        {"name": "ka", "api_key_env": "KEY_A", "api_base": a.base},
        {"name": "kb", "api_key_env": "KEY_B", "api_base": b.base},
    ]
    config, spare = _config(keys)
    return a, b, spare, config


# --- config ----------------------------------------------------------------------------


def _endpoint(**spec):
    return Endpoint(name="cloud", model="openai/m", **spec)


def test_key_name_defaults_to_its_variable_and_weight_to_one():
    ep = _endpoint(keys=[{"api_key_env": "KEY_A", "weight": 3}, {"api_key_env": "KEY_B"}])
    assert [(k.name, k.weight) for k in ep.keys] == [("KEY_A", 3), ("KEY_B", 1)]


def test_keys_beside_api_key_env_is_refused_naming_both():
    with pytest.raises(ValidationError) as exc:
        _endpoint(api_key_env="KEY_A", keys=[{"api_key_env": "KEY_B"}])
    assert "`keys`" in str(exc.value) and "`api_key_env`" in str(exc.value)
    assert "'cloud'" in str(exc.value)


@pytest.mark.parametrize(
    "entry",
    [
        {"api_key_env": "KEY_A", "wieght": 2},
        {"api_key_env": "KEY_A", "api_key": SECRET_A},
        {"api_key_env": "KEY_A", "weight": 0},
        {"api_key_env": "KEY_A", "weight": -1},
        {"api_key_env": "KEY_A", "weight": True},
        {"api_key_env": "KEY_A", "weight": float("inf")},
        {"api_key_env": "KEY_A", "name": "has-hyphen"},
        {"api_key_env": " "},
        {"name": "only_a_name"},
    ],
)
def test_a_malformed_key_entry_is_refused(entry):
    with pytest.raises(ValidationError):
        _endpoint(keys=[entry])


def test_unknown_key_field_names_it_with_a_suggestion():
    with pytest.raises(ValidationError, match=r"unknown key 'wieght' \(did you mean 'weight'\?\)"):
        _endpoint(keys=[{"api_key_env": "KEY_A", "wieght": 2}])


def test_repeated_key_names_are_refused():
    with pytest.raises(ValidationError, match="lists key 'KEY_A' twice"):
        _endpoint(keys=[{"api_key_env": "KEY_A"}, {"api_key_env": "KEY_A", "api_base": "http://x"}])
    _endpoint(keys=[{"api_key_env": "KEY_A"}, {"name": "second", "api_key_env": "KEY_A"}])


def test_an_empty_key_list_is_refused():
    with pytest.raises(ValidationError):
        _endpoint(keys=[])


def test_the_endpoint_unknown_key_check_lists_keys():
    with pytest.raises(ValidationError, match="did you mean 'keys'"):
        _endpoint(kees=[{"api_key_env": "KEY_A"}])


# --- per-key api_base ----------------------------------------------------------------------


def test_a_local_endpoint_holds_every_key_base_to_the_local_rule():
    local = {"tags": ["local"], "api_base": "http://127.0.0.1:9/v1"}
    _endpoint(**local, keys=[{"api_key_env": "KEY_A"}, {"name": "b", "api_key_env": "KEY_B"}])
    _endpoint(**local, keys=[{"api_key_env": "KEY_A", "api_base": "http://10.0.0.2/v1"}])
    with pytest.raises(ValidationError, match="key 'KEY_A' of endpoint 'cloud' is tagged `local`"):
        _endpoint(**local, keys=[{"api_key_env": "KEY_A", "api_base": "https://example.com/v1"}])


def test_a_local_endpoint_without_a_base_needs_one_on_every_key():
    keys = [
        {"api_key_env": "KEY_A", "api_base": "http://127.0.0.1:9/v1"},
        {"api_key_env": "KEY_B"},
    ]
    with pytest.raises(ValidationError, match=r"key 'KEY_B' .* sets no `api_base`"):
        _endpoint(tags=["local"], keys=keys)


def test_allow_public_base_covers_the_keys_too():
    keys = [{"api_key_env": "KEY_A", "api_base": "https://example.com/v1"}]
    _endpoint(tags=["local"], api_base="http://127.0.0.1:9", allow_public_base=True, keys=keys)


def test_a_payable_endpoint_may_not_give_a_key_its_own_base():
    keys = [{"api_key_env": "KEY_A", "api_base": "https://other.example.com/v1"}]
    with pytest.raises(ValidationError, match="`pay: true` and a key with its own `api_base`"):
        _endpoint(pay=True, api_base="https://metered.example.com/v1", keys=keys)
    ep = _endpoint(
        pay=True, api_base="https://metered.example.com/v1", keys=[keys[0] | {"api_base": None}]
    )
    registry = EndpointRegistry({"cloud": ep})
    assert registry.payable_bases() == ["https://metered.example.com/v1"]


def test_credentials_use_the_named_key_and_its_base():
    ep = _endpoint(
        api_base="http://127.0.0.1:1/v1",
        keys=[
            {"name": "a", "api_key_env": "KEY_A"},
            {"name": "b", "api_key_env": "KEY_B", "api_base": "http://127.0.0.1:2/v1"},
        ],
    )
    assert ep.credentials(None, None, "a") == ("http://127.0.0.1:1/v1", SECRET_A)
    assert ep.credentials(None, None, "b") == ("http://127.0.0.1:2/v1", SECRET_B)


def test_credentials_without_keys_are_unchanged():
    ep = _endpoint(api_key_env="KEY_A")
    assert ep.credentials("http://d", "dk") == ("http://d", SECRET_A)
    assert ep.credentials("http://d", "dk", "ignored") == ("http://d", SECRET_A)


# --- weighted draw ----------------------------------------------------------------------------


@pytest.mark.parametrize(("point", "head"), [(0.0, "a"), (0.74, "a"), (0.75, "b"), (0.99, "b")])
def test_weighted_order_draws_by_weight_then_keeps_declared_order(point, head):
    order = weighted_order([("a", 3), ("b", 1)], lambda: point)
    assert order[0] == head and sorted(order) == ["a", "b"]
    assert weighted_order([("a", 1), ("b", 1), ("c", 2)], lambda: 0.3) == ["b", "a", "c"]


def test_the_draw_picks_the_key_by_weight_on_a_shared_base():
    shared = FakeUpstream("X")
    keys = [{"api_key_env": "KEY_A", "weight": 3}, {"api_key_env": "KEY_B", "weight": 1}]
    config, _ = _config(keys, api_base=shared.base)
    controller = _controller(config, draws=(0.5, 0.8))
    _ask(controller)
    _ask(controller)
    assert _auth(shared) == [SECRET_A, SECRET_B]


# --- rotation inside the endpoint --------------------------------------------------------------


def test_429_on_key_a_is_served_by_key_b_without_leaving_the_endpoint():
    a, b, spare, config = _two(retry_after="30")
    controller = _controller(config)

    res = _ask(controller)
    assert res.choices[0].message.content == "hello from B"
    assert (len(a.hits), len(b.hits), len(spare.hits)) == (1, 1, 0)
    assert _steps(res) == [
        ("cloud", "ka", "failed", "rate_limit"),
        ("cloud", "kb", "served", None),
    ]
    assert _path(res)[-1]["key"] == "kb"
    assert res._hidden_params["routellm_endpoint"] == "cloud"

    # The draw would name ka again, but only usable keys are drawn from.
    res = _ask(controller)
    assert len(a.hits) == 1 and len(b.hits) == 2
    assert _steps(res) == [] and _path(res)[-1]["key"] == "kb"
    assert controller.resilience.cooling("cloud#ka") == NOW + 30


def test_every_key_cooling_is_503_material_with_the_soonest_key():
    a, b, spare, config = _two(retry_after="30", b_mode="429")
    b.retry_after = "90"
    spare.mode, spare.retry_after = "429", "60"
    controller = _controller(config)

    with pytest.raises(EndpointsCooling) as first:
        _ask(controller)
    assert first.value.endpoints == {"cloud": NOW + 30, "spare": NOW + 60}
    assert first.value.retry_after == 30
    hits = (len(a.hits), len(b.hits), len(spare.hits))
    assert hits == (1, 1, 1)

    with pytest.raises(EndpointsCooling) as second:
        _ask(controller)
    assert second.value.endpoints == {"cloud": NOW + 30, "spare": NOW + 60}
    assert (len(a.hits), len(b.hits), len(spare.hits)) == hits


def test_one_key_cooling_does_not_make_the_endpoint_cooling():
    _a, _b, spare, config = _two(retry_after="30", b_mode="500")
    spare.mode = "500"
    controller = _controller(config, max_retries=0)
    with pytest.raises(Exception) as exc:
        _ask(controller)
    assert not isinstance(exc.value, EndpointsCooling)


@pytest.mark.parametrize("status", ["401", "403", "404"])
def test_a_refused_key_is_skipped_and_the_next_key_tried(status):
    a, _b, _spare, config = _two(a_mode=f"http_{status}")
    controller = _controller(config)
    res = _ask(controller)
    assert res.choices[0].message.content == "hello from B"
    assert len(a.hits) == 1  # never retried in place
    assert _steps(res)[0][:3] == ("cloud", "ka", "failed")
    assert controller.resilience.cooling("cloud#ka") is None
    _ask(controller)  # only for that request: the next one tries ka again
    assert len(a.hits) == 2


def test_an_exhausted_quota_key_is_skipped():
    a, _b, _spare, config = _two(a_mode="http_429")
    a.error_body = {"error": {"code": "insufficient_quota", "message": "quota"}}
    res = _ask(_controller(config))
    assert _steps(res)[0] == ("cloud", "ka", "failed", "quota")
    assert res.choices[0].message.content == "hello from B"


def test_a_transient_failure_retries_the_same_key_then_leaves_the_endpoint():
    a, b, _spare, config = _two(a_mode="500")
    res = _ask(_controller(config, max_retries=2))
    assert len(a.hits) == 3 and len(b.hits) == 0
    assert res.choices[0].message.content == "hello from S"
    assert _steps(res)[0] == ("cloud", "ka", "failed", "transient")


def test_breaker_and_cooldown_are_per_key():
    _a, _b, _spare, config = _two(retry_after="30")
    controller = _controller(config)
    _ask(controller)
    assert controller.resilience.cooling("cloud#ka") == NOW + 30
    assert controller.resilience.cooling("cloud#kb") is None
    assert controller.resilience.cooling("cloud") is None
    assert controller.resilience.get_cb("cloud#kb").state.value == "closed"


def test_a_single_key_behaves_like_api_key_env():
    one = FakeUpstream("O", "429")
    one.retry_after = "30"
    config, _spare = _config([{"api_key_env": "KEY_A", "api_base": one.base}])
    controller = _controller(config)
    res = _ask(controller)
    assert res.choices[0].message.content == "hello from S"
    assert _steps(res) == [
        ("cloud", "KEY_A", "failed", "rate_limit"),
        ("spare", None, "served", None),
    ]
    assert _path(res)[-1]["fallback_from"] == "spare"
    res = _ask(controller)
    assert len(one.hits) == 1
    assert _steps(res)[0] == ("cloud", "KEY_A", "cooling", None)


def test_an_endpoint_without_keys_records_no_key():
    plain = FakeUpstream("P", "429")
    plain.retry_after = "30"
    config, _spare = _config([{"api_key_env": "KEY_A"}])
    config["endpoints"]["cloud"] = {
        "model": "openai/m",
        "api_base": plain.base,
        "api_key_env": "KEY_A",
    }
    controller = _controller(config)
    res = _ask(controller)
    assert _steps(res) == [("cloud", None, "failed", "rate_limit"), ("spare", None, "served", None)]
    assert "key" not in _path(res)[-1]
    assert controller.resilience.cooling("cloud") == NOW + 30


def test_sync_completion_rotates_keys_too():
    _a, _b, _spare, config = _two(retry_after="30")
    controller = _controller(config)
    res = controller.completion(model="default", messages=MESSAGES)
    assert res.choices[0].message.content == "hello from B"
    assert _steps(res)[0][:2] == ("cloud", "ka")


# --- streams -------------------------------------------------------------------------------------


def _stream(controller):
    async def go():
        stream = await controller.acompletion(model="default", messages=MESSAGES, stream=True)
        chunks = [c async for c in stream]
        return stream, chunks

    return asyncio.run(go())


def test_a_stream_opening_on_a_rate_limited_key_is_served_by_the_next_key():
    a, b, spare, config = _two(retry_after="30")
    controller = _controller(config)
    stream, chunks = _stream(controller)
    assert chunks
    assert len(a.hits) == 1 and len(b.hits) == 1 and len(spare.hits) == 0
    assert stream._hidden_params["routellm_path"][-1]["key"] == "kb"


def test_a_rate_limit_inside_a_stream_cools_that_key_only():
    a, b, _spare, config = _two(a_mode="stream_error_after")
    controller = _controller(config)
    asyncio.run(_drain(controller))
    assert controller.resilience.cooling("cloud#ka") is not None
    assert controller.resilience.cooling("cloud#kb") is None
    _stream(controller)
    assert len(a.hits) == 1 and len(b.hits) == 1


async def _drain(controller):
    stream = await controller.acompletion(model="default", messages=MESSAGES, stream=True)
    try:
        async for _ in stream:
            pass
    except Exception:
        pass


# --- session affinity ---------------------------------------------------------------------------------


def test_a_bound_session_prefers_the_key_that_served_it():
    shared = FakeUpstream("X")
    keys = [{"api_key_env": "KEY_A"}, {"api_key_env": "KEY_B"}, {"api_key_env": "KEY_C"}]
    config, _ = _config(keys, api_base=shared.base)
    config["_affinity"] = SessionAffinityConfig(enabled=True)
    # First draw lands on KEY_B; every later draw would land on KEY_A.
    controller = _controller(config, draws=(0.5, 0.0))
    _ask(controller, session="s1")
    _ask(controller, session="s1")
    _ask(controller, session="s2")
    assert _auth(shared) == [SECRET_B, SECRET_B, SECRET_A]


def test_a_bound_key_that_is_cooling_falls_back_to_the_draw():
    shared = FakeUpstream("X")
    keys = [{"api_key_env": "KEY_A"}, {"api_key_env": "KEY_B"}]
    config, _ = _config(keys, api_base=shared.base)
    config["_affinity"] = SessionAffinityConfig(enabled=True)
    controller = _controller(config, draws=(0.9, 0.0))
    _ask(controller, session="s1")
    controller.resilience.cooldowns["cloud#KEY_B"] = NOW + 60
    _ask(controller, session="s1")
    assert _auth(shared) == [SECRET_B, SECRET_A]
