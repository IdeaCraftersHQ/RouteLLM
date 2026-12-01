"""The refusal for a `local` service's host says what the check accepts.

`is_non_public_base` refuses `.lan` and single-label names (a resolver
search domain can send them anywhere), so the message must not offer
them as acceptable. Every kind of host the message names is tried both
ways: one host of that kind accepted, one near miss refused.
"""

import pytest

from routellm.endpoints import EndpointRegistry, is_non_public_base

ACCEPTED_KINDS = (
    "loopback",
    "private",
    "link-local",
    "localhost",
    ".local",
    ".internal",
    ".localhost",
)

# kind -> (accepted, refused)
PAIRS = {
    "loopback": ("http://127.0.0.1:8000", "http://127.0.0.1.evil.com"),
    "private": ("http://192.168.1.20/v1", "http://172.32.0.1"),
    "link-local": ("http://169.254.10.10", "http://169.255.10.10"),
    "localhost": ("http://localhost:8000", "https://localhost.evil.com/v1"),
    ".local": ("http://box.local", "https://box.local.evil.com"),
    ".internal": ("http://gpu.internal/v1", "https://gpu.internal.example.com"),
    ".localhost": ("http://app.localhost:3000", "http://app.localhost.example.com"),
    # Refused kinds; the accepted host is the alias the docs recommend.
    "single-label": ("http://ollama.internal:11434", "http://ollama:11434"),
    ".lan": ("http://gpu.internal/v1", "http://gpu.lan/v1"),
}


def _endpoint(base):
    spec = {"model": "openai/m", "tags": ["local"], "api_base": base}
    return EndpointRegistry.from_config({"endpoints": {"leaf": spec}})


def _transcriber(base):
    return EndpointRegistry.from_config(
        {
            "endpoints": {"a": {"model": "openai/a", "api_base": "http://127.0.0.1:1/v1"}},
            "tiers": {
                "default": {"router": "random", "threshold": 0.5, "strong": "a", "weak": "a"}
            },
            "transcriber": {"mode": "transcribe", "api_base": base, "tags": ["local"]},
        }
    )


def _video(base):
    return EndpointRegistry.from_config({"video": {"api_base": base, "tags": ["local"]}})


SURFACES = {"endpoint": _endpoint, "transcriber": _transcriber, "video": _video}


@pytest.mark.parametrize("kind", PAIRS)
def test_each_kind_named_is_accepted_and_refused_as_the_message_says(kind):
    accepted, refused = PAIRS[kind]
    assert is_non_public_base(accepted)
    assert not is_non_public_base(refused)
    _endpoint(accepted)
    with pytest.raises(ValueError, match="allow_public_base"):
        _endpoint(refused)


@pytest.mark.parametrize("surface", SURFACES)
def test_message_offers_only_what_the_check_accepts(surface):
    with pytest.raises(ValueError) as err:
        SURFACES[surface]("http://ollama:11434")
    msg = str(err.value)
    offered = msg.split(" is not ", 1)[1].split(" (", 1)[0]
    for kind in ACCEPTED_KINDS:
        assert kind in offered, (kind, offered)
    assert ".lan" not in offered and "single-label" not in offered, offered
    assert "a .lan or single-label name is refused" in msg
