"""A config value of the wrong shape is a config error naming its key.

A list or a string where a mapping is expected (`tiers: {default:
[a]}`) used to surface as a raw `TypeError` or `AttributeError` from
the constructor it was splatted into. Each case here must instead raise
`ConfigError` (also a `ValueError`, which the registry documents) whose
message names the section and key and the shape expected.
"""

import pytest

from routellm.auth import build_auth
from routellm.config import ConfigError, ConfigShapeError
from routellm.endpoints import EndpointRegistry
from routellm.openai_server import build_intents
from routellm.server_config import build_quota_config, build_state_config
from routellm.traffic_config import build_canary_config, build_traffic_manager

EP = {"a": {"model": "openai/a"}, "b": {"model": "openai/b"}}
TIERS = {"default": {"router": "random", "strong": "a", "weak": "b"}}


def _registry(**over):
    return EndpointRegistry.from_config({"endpoints": EP, "tiers": TIERS, **over})


REGISTRY = _registry()

CASES = [
    # (id, call, key named, shape named)
    ("endpoints", lambda: _registry(endpoints=["a"]), "`endpoints:`", "mapping"),
    (
        "endpoints.a",
        lambda: _registry(endpoints={"a": ["openai/a"]}, tiers={}),
        "`endpoints.a`",
        "mapping",
    ),
    ("tiers", lambda: _registry(tiers=["default"]), "`tiers:`", "mapping"),
    ("tiers.default", lambda: _registry(tiers={"default": ["a"]}), "`tiers.default`", "mapping"),
    ("tiers.default str", lambda: _registry(tiers={"default": "a"}), "`tiers.default`", "mapping"),
    ("groups", lambda: _registry(groups=["g"]), "`groups:`", "mapping"),
    ("groups.g", lambda: _registry(groups={"g": ["a"]}), "`groups.g`", "mapping"),
    ("areas", lambda: _registry(areas=["coding"]), "`areas:`", "mapping"),
    ("areas.x", lambda: _registry(areas={"coding": "default"}), "`areas.coding`", "list"),
    ("transcriber", lambda: _registry(transcriber=["x"]), "`transcriber:`", "mapping"),
    ("video", lambda: _registry(video=["x"]), "`video:`", "mapping"),
    ("intents", lambda: build_intents({"intents": ["x"]}, REGISTRY), "`intents:`", "mapping"),
    (
        "intents.tiers",
        lambda: build_intents({"intents": {"tiers": ["default"]}}, REGISTRY),
        "`intents.tiers`",
        "mapping",
    ),
    (
        "traffic",
        lambda: build_traffic_manager({"traffic": ["x"]}, REGISTRY),
        "`traffic:`",
        "mapping",
    ),
    (
        "traffic.rules[0]",
        lambda: build_traffic_manager({"traffic": {"rules": [["x"]]}}, REGISTRY),
        "`traffic.rules[0]`",
        "mapping",
    ),
    ("canary", lambda: build_canary_config({"canary": ["x"]}, REGISTRY), "`canary:`", "mapping"),
    ("state", lambda: build_state_config({"state": ["memory"]}), "`state:`", "mapping"),
    ("quota", lambda: build_quota_config({"quota": ["x"]}), "`quota:`", "mapping"),
    ("auth", lambda: build_auth({"auth": ["x"]}, None), "`auth:`", "mapping"),
]


@pytest.mark.parametrize(
    ("call", "key", "shape"), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_wrong_shape_is_a_config_error_naming_the_key(call, key, shape):
    with pytest.raises(ConfigError) as info:
        call()

    message = str(info.value)
    assert key in message
    assert shape in message
    assert "got " in message


def test_the_shape_error_is_also_a_value_error():
    """The registry documents ValueError; callers catching it still do."""
    with pytest.raises(ValueError):
        _registry(tiers={"default": ["a"]})
    assert issubclass(ConfigShapeError, ConfigError)
    assert issubclass(ConfigShapeError, ValueError)


def test_a_null_entry_is_not_a_shape_error():
    """`endpoints: {a: }` (YAML null) is still read as an empty spec.

    An endpoint with no keys is invalid for its own reason (no model);
    the shape check must not be what rejects it.
    """
    with pytest.raises(ValueError) as info:
        EndpointRegistry.from_config({"endpoints": {"a": None}})
    assert not isinstance(info.value, ConfigShapeError)
    assert "model" in str(info.value)


# --- top-level sections that match nothing ---------------------------------


def test_unknown_top_level_sections_are_refused_naming_key_file_and_nearest():
    from pathlib import Path

    from routellm.server_config import check_top_level_sections

    cfg = {"endpoints": {}, "acces": {}, "qouta": {}, "wildcard_thing": {}}
    with pytest.raises(ConfigError) as exc:
        check_top_level_sections(cfg, {"acces": Path("/etc/r/a.yaml")})
    msg = str(exc.value)
    assert "`acces:` (in /etc/r/a.yaml), did you mean `access:`?" in msg
    assert "`qouta:`, did you mean `quota:`?" in msg and "`wildcard_thing:`" in msg
    assert "`endpoints:`" not in msg


def test_every_server_core_and_router_section_is_a_known_top_level_key():
    from routellm.controller import GPT_4_AUGMENTED_CONFIG
    from routellm.routers.routers import ROUTER_CLS
    from routellm.server_config import CORE_SECTIONS, SERVER_SECTIONS, check_top_level_sections

    check_top_level_sections(None)
    check_top_level_sections({})
    names = (*CORE_SECTIONS, *SERVER_SECTIONS, *ROUTER_CLS, *GPT_4_AUGMENTED_CONFIG)
    check_top_level_sections({k: {} for k in names})
