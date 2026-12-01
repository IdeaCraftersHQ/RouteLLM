"""Every key of the `cache:` section is validated strictly, and the error names the key.

A value of the wrong type is refused rather than coerced: `ttl_seconds:
"60"` or `enabled: 1` would otherwise start a cache that behaves other
than the operator wrote.
"""

import pytest
from pydantic import ValidationError

from routellm.caching import CacheConfig
from routellm.config import ConfigError
from routellm.server_config import build_cache_config

BAD = {
    "ttl_seconds": [0, -1, "60", True, False, 1.5, 60.0, "1h", None, float("nan")],
    "semantic_threshold": [-0.01, 1.01, 2, "0.9", True, False, None, float("nan"), float("inf")],
    "enabled": [1, 0, "yes", "true", None],
    "semantic_enabled": [1, 0, "yes", "true", None],
    "db_path": ["", 1, None, True],
}


@pytest.mark.parametrize(
    ("key", "bad"), [(key, bad) for key, values in BAD.items() for bad in values]
)
def test_a_bad_value_is_refused_naming_its_key(key, bad):
    with pytest.raises(ConfigError, match=key):
        build_cache_config({"cache": {"enabled": True, key: bad}}, None)


@pytest.mark.parametrize(
    ("key", "bad"), [(key, bad) for key, values in BAD.items() for bad in values]
)
def test_the_python_api_refuses_the_same_values(key, bad):
    with pytest.raises(ValidationError, match=key):
        CacheConfig(**{key: bad})


@pytest.mark.parametrize(
    ("key", "good", "stored"),
    [
        ("ttl_seconds", 1, 1),
        ("ttl_seconds", 86400, 86400),
        ("semantic_threshold", 0, 0.0),
        ("semantic_threshold", 1, 1.0),
        ("semantic_threshold", 0.8, 0.8),
        ("enabled", False, False),
        ("semantic_enabled", True, True),
        ("db_path", "c.db", None),
    ],
)
def test_good_values_are_accepted(key, good, stored, tmp_path):
    built = build_cache_config({"cache": {key: good}}, str(tmp_path / "routellm.yaml"))
    if stored is not None:
        assert getattr(built, key) == stored
        assert type(getattr(built, key)) is type(stored)


def test_defaults_are_valid():
    built = build_cache_config({"cache": {}}, None)
    assert (built.ttl_seconds, built.semantic_threshold) == (86400, 0.95)
