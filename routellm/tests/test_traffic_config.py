"""The `traffic:` and `canary:` sections: validation, and the checks a rule's
pair and the canary are held to once built.

Validation cases call the builders in `routellm.traffic_config` with a
registry. Policy and capability cases build the controller from those
sections and run requests against counting fake upstreams: a rule or a
canary never reaches an endpoint the request's class forbids or that
cannot serve it.
"""

import asyncio

import pytest

from routellm.caching import CacheConfig
from routellm.config import ConfigError
from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry
from routellm.policy import PolicyDenied
from routellm.quality import CanaryConfig, QualityManager
from routellm.server_config import SERVER_SECTIONS, build_quality_manager
from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.test_class_can_serve import (
    MESSAGES,
    NAMES,
    TAGS,
    ask,
    hits,
    make,
    tier_cfg,
)
from routellm.tests.test_class_tiers import (  # noqa: F401  (autouse env fixture)
    _env,
    endpoint,
)
from routellm.traffic_config import build_canary_config, build_traffic_manager

REGISTRY = EndpointRegistry.from_config(
    {
        "endpoints": {n: endpoint(TAGS[n]) for n in NAMES},
        "tiers": {"private": {"router": "random", "strong": "loc", "weak": "loc2"}},
        "groups": {"pool": {"members": {"loc": 1, "loc2": 1}}},
    }
)


def traffic(*rules, **section):
    return build_traffic_manager({"traffic": {"rules": list(rules), **section}}, REGISTRY)


def canary(**section):
    return build_canary_config({"canary": section}, REGISTRY)


@pytest.fixture
def fakes():
    made = {name: FakeUpstream(name) for name in NAMES}
    yield made
    for fake in made.values():
        fake.server.shutdown()
        fake.server.server_close()


def refused(build, *args, **kwargs) -> str:
    with pytest.raises(ConfigError) as exc:
        build(*args, **kwargs)
    return str(exc.value)


# --- building ---------------------------------------------------------------------


def test_absent_sections_build_nothing():
    assert build_traffic_manager({}, REGISTRY) is None
    assert build_canary_config({}, REGISTRY) is None
    assert {"traffic", "canary"} <= set(SERVER_SECTIONS)


def test_a_rule_carries_every_field_the_python_api_has():
    manager = traffic(
        {
            "name": "n",
            "pattern": "x+",
            "min_output_cap": 1,
            "max_output_cap": 9,
            "strong": "cld",
            "weak": "loc",
        }
    )
    (rule,) = manager.rules
    assert rule.model_dump() == {
        "name": "n",
        "pattern": "x+",
        "min_output_cap": 1,
        "max_output_cap": 9,
        "strong_model": "cld",
        "weak_model": "loc",
    }
    label, pair = manager.match("xx", {"max_tokens": 5})
    assert (label, pair.strong, pair.weak) == ("n", "cld", "loc")
    assert manager.match("xx", {"max_tokens": 10}) is None


@pytest.mark.parametrize(
    ("params", "matches"),
    [
        ({}, False),  # no cap: fails the lower bound
        ({"max_tokens": 5}, True),
        ({"max_completion_tokens": 5}, True),
        ({"max_completion_tokens": 50}, False),
        ({"max_completion_tokens": 0}, False),
        # The newer name wins when both are set, as upstreams read them.
        ({"max_completion_tokens": 5, "max_tokens": 50}, True),
        ({"max_completion_tokens": 50, "max_tokens": 5}, False),
    ],
)
def test_output_cap_bounds_read_max_completion_tokens_before_max_tokens(params, matches):
    manager = traffic({"min_output_cap": 1, "max_output_cap": 9, "strong": "cld", "weak": "loc"})
    assert (manager.match("any prompt", params) is not None) is matches


def test_output_cap_bounds_ignore_the_prompt_length():
    manager = traffic({"max_output_cap": 9, "strong": "cld", "weak": "loc"})
    assert manager.match("word " * 5000, {"max_tokens": 9}) is not None


@pytest.mark.parametrize(
    ("old", "new"), [("min_tokens", "min_output_cap"), ("max_tokens", "max_output_cap")]
)
def test_the_prompt_sounding_token_keys_are_refused_naming_the_output_cap_keys(old, new):
    msg = refused(traffic, {"name": "r", old: 5, "strong": "loc", "weak": "loc2"})
    assert msg.startswith(f"`traffic.rules[0]` ('r'): {old}: not a rule key; use {new}")
    assert "max_completion_tokens" in msg


def test_an_unnamed_rule_is_labelled_by_its_index():
    manager = traffic(
        {"pattern": "nope", "strong": "loc", "weak": "loc2"}, {"strong": "cld", "weak": "loc"}
    )
    assert manager.match("anything", {})[0] == 1


def test_an_enabled_canary_builds_the_python_config():
    built = canary(enabled=True, endpoint="loc2", weight=0.25)
    assert built == CanaryConfig(enabled=True, canary_model="loc2", weight=0.25)


def test_a_disabled_canary_is_still_checked_and_builds_nothing():
    assert canary(enabled=False, endpoint="loc2") is None
    assert canary(weight=0.5) is None
    assert "not a registry endpoint" in refused(canary, enabled=False, endpoint="nope")


def test_the_canary_is_kept_without_traces():
    built = canary(enabled=True, endpoint="loc2", weight=1.0)
    manager = build_quality_manager({}, None, canary_config=built)
    assert manager.canary_config is built
    assert manager.fine_tune_config.enabled is False
    assert build_quality_manager({}, None) is None


# --- validation errors ------------------------------------------------------------


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        ({"name": "r", "patern": "x", "strong": "loc", "weak": "loc2"}, "patern"),
        ({"name": "r", "weak": "loc2"}, "strong"),
        (
            {"name": "r", "strong": "nope", "weak": "loc2"},
            "strong: 'nope' is not a registry endpoint",
        ),
        ({"name": "r", "strong": "loc", "weak": "private"}, "weak: 'private' is a tier"),
        ({"name": "r", "strong": "pool", "weak": "loc2"}, "strong: 'pool' is a group"),
        ({"name": "r", "pattern": "(", "strong": "loc", "weak": "loc2"}, "pattern: invalid regex"),
        ({"name": "r", "min_output_cap": -1, "strong": "loc", "weak": "loc2"}, "min_output_cap"),
        ({"name": "r", "max_output_cap": -5, "strong": "loc", "weak": "loc2"}, "max_output_cap"),
        (
            {
                "name": "r",
                "min_output_cap": 9,
                "max_output_cap": 1,
                "strong": "loc",
                "weak": "loc2",
            },
            "min_output_cap: 9 exceeds max_output_cap 1",
        ),
    ],
)
def test_a_bad_rule_is_refused_naming_the_rule_and_the_key(rule, expected):
    msg = refused(traffic, {"strong": "loc", "weak": "loc2"}, rule)
    assert "`traffic.rules[1]` ('r')" in msg
    assert expected in msg


def test_an_unnamed_bad_rule_is_named_by_its_index():
    msg = refused(traffic, {"strong": "loc", "weak": "nope"})
    assert msg.startswith("`traffic.rules[0]`: weak: 'nope'")


def test_two_rules_with_one_name_are_refused():
    rule = {"name": "dup", "strong": "loc", "weak": "loc2"}
    assert "name: 'dup' is used by an earlier rule" in refused(traffic, rule, rule)


def test_a_rule_that_is_not_a_mapping_is_refused():
    assert "`traffic.rules[0]` must be a mapping" in refused(traffic, "loc")


def test_an_unknown_traffic_key_is_refused():
    assert "rule:" in refused(traffic, rule=[])
    assert "must be a mapping" in refused(build_traffic_manager, {"traffic": []}, REGISTRY)


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ({"enabled": True, "endpoint": "loc", "percentage": 5}, "percentage"),
        ({"enabled": True, "endpoint": "loc", "weight": 1.5}, "weight"),
        ({"enabled": True, "endpoint": "loc", "weight": -0.1}, "weight"),
        ({"enabled": True}, "`canary.endpoint`: required"),
        ({"enabled": True, "endpoint": "nope"}, "`canary.endpoint`: 'nope' is not a registry"),
        ({"enabled": True, "endpoint": "private"}, "'private' is a tier"),
        ({"enabled": True, "endpoint": "pool"}, "'pool' is a group"),
    ],
)
def test_a_bad_canary_is_refused_naming_the_key(section, expected):
    assert expected in refused(canary, **section)


def test_the_python_canary_config_refuses_unknown_fields_and_bad_weights():
    with pytest.raises(ValueError, match="contract_path"):
        CanaryConfig(canary_model="loc", contract_path="c.yaml")
    with pytest.raises(ValueError, match="weight"):
        CanaryConfig(canary_model="loc", weight=2)


# --- class policy at request time ---------------------------------------------------
#
# Startup refuses a rule or canary that a class could not reach (see the
# server tests); these cases start under the permissive policy and are
# then held to the strict one, the request-time check behind it.


def _rule_controller(fakes, strong, weak):
    manager = traffic({"name": "hello", "pattern": "hello", "strong": strong, "weak": weak})
    return make(fakes, tier_cfg("loc", "loc2"), traffic_manager=manager)


def test_a_config_rule_with_a_denied_side_is_forced_to_the_allowed_one(fakes):
    res = ask(_rule_controller(fakes, "cld", "loc"))
    assert hits(fakes) == {"loc": 1}
    entry = res._hidden_params["routellm_path"][0]
    assert entry["traffic_rule"] == "hello"
    assert entry["capability_requirement"].startswith("policy:secret")


def test_a_config_rule_whose_sides_are_both_denied_is_403_and_calls_nothing(fakes):
    with pytest.raises(PolicyDenied, match="policy:secret:reach"):
        ask(_rule_controller(fakes, "cld", "cld_ca"))
    assert hits(fakes) == {}


def test_a_config_canary_the_class_forbids_is_never_called(fakes):
    built = canary(enabled=True, endpoint="cld", weight=1.0)
    c = make(fakes, tier_cfg("loc", "loc2"), quality_manager=QualityManager(canary_config=built))
    res = ask(c)
    assert hits(fakes) == {"loc": 1}
    assert "canary" not in res._hidden_params["routellm_path"][-1]


def test_a_config_canary_the_class_allows_serves(fakes):
    built = canary(enabled=True, endpoint="loc2", weight=1.0)
    c = make(fakes, tier_cfg("loc", "loc2"), quality_manager=QualityManager(canary_config=built))
    res = ask(c)
    assert hits(fakes) == {"loc2": 1}
    assert res._hidden_params["routellm_path"][-1]["canary"] == "loc2"


# --- capabilities ---------------------------------------------------------------------

VISION = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "hello, what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }
]


@pytest.fixture
def seeing():
    made = {n: FakeUpstream(n) for n in ("seeing", "blind")}
    yield made
    for fake in made.values():
        fake.server.shutdown()
        fake.server.server_close()


def _caps_controller(seeing, file_config, quality_manager=None):
    eps = {
        n: {
            "model": "openai/m",
            "api_base": f.base,
            "api_key_env": "FAKE_KEY",
            "capabilities": {"vision": n == "seeing"},
        }
        for n, f in seeing.items()
    }
    registry = EndpointRegistry.from_config(
        {
            "endpoints": eps,
            "tiers": {"default": {"router": "pin_strong", "strong": "seeing", "weak": "blind"}},
        }
    )
    c = Controller(
        routers=["random"],
        endpoints=registry,
        cache_config=CacheConfig(enabled=False),
        traffic_manager=build_traffic_manager(file_config, registry),
        quality_manager=quality_manager
        or QualityManager(canary_config=build_canary_config(file_config, registry) or None),
    )
    c.resilience.config.max_retries = 0
    return c


def _ask(c, messages):
    return asyncio.run(c.acompletion(model="default", messages=messages))


def test_a_config_rule_side_that_cannot_see_is_skipped_for_an_image(seeing):
    rules = {"traffic": {"rules": [{"pattern": "hello", "strong": "blind", "weak": "seeing"}]}}
    c = _caps_controller(seeing, rules)
    res = _ask(c, VISION)
    entry = res._hidden_params["routellm_path"][0]
    assert entry["pair_from"] == "traffic_rule" and entry["traffic_rule"] == 0
    assert entry["capability_forced"] == "weak" and entry["capability_requirement"] == "vision"
    assert (len(seeing["seeing"].hits), len(seeing["blind"].hits)) == (1, 0)
    _ask(c, MESSAGES)  # no image: the router's pick, the rule's strong side
    assert len(seeing["blind"].hits) == 1


def test_a_config_canary_that_cannot_see_is_skipped_for_an_image(seeing):
    c = _caps_controller(seeing, {"canary": {"enabled": True, "endpoint": "blind", "weight": 1.0}})
    res = _ask(c, VISION)
    assert "canary" not in res._hidden_params["routellm_path"][-1]
    assert (len(seeing["seeing"].hits), len(seeing["blind"].hits)) == (1, 0)
    res = _ask(c, MESSAGES)
    assert res._hidden_params["routellm_path"][-1]["canary"] == "blind"
    assert len(seeing["blind"].hits) == 1


# --- canary answer check ----------------------------------------------------------


class _Rejecting(QualityManager):
    """Refuses every canary answer, noting the prompts it was shown."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.checked: list[str] = []

    async def validate_canary(self, response_text, prompt):
        self.checked.append(prompt)
        return False


@pytest.mark.parametrize("entry", ["completion", "acompletion"])
def test_a_rejected_canary_answer_falls_to_the_pick_on_both_entry_points(seeing, entry):
    built = build_canary_config(
        {"canary": {"enabled": True, "endpoint": "blind", "weight": 1.0}},
        EndpointRegistry.from_config(
            {"endpoints": {n: {"model": "openai/m"} for n in ("seeing", "blind")}}
        ),
    )
    manager = _Rejecting(canary_config=built)
    c = _caps_controller(seeing, {}, quality_manager=manager)
    if entry == "completion":
        res = c.completion(model="default", messages=MESSAGES)
    else:
        res = _ask(c, MESSAGES)

    assert len(manager.checked) == 1
    assert (len(seeing["blind"].hits), len(seeing["seeing"].hits)) == (1, 1)
    assert res._hidden_params["routellm_path"][-1]["canary"] == "blind"
