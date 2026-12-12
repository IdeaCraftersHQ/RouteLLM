"""Headers of one outbound upstream call: merged, with the hop guard last."""

import pytest

from routellm.controller import HOP_HEADER, outbound_headers


def test_the_hop_header_is_always_present():
    assert outbound_headers() == {HOP_HEADER: "1"}
    assert outbound_headers(None, {}, None) == {HOP_HEADER: "1"}


def test_sources_merge_and_later_ones_win():
    merged = outbound_headers({"X-A": "1", "X-B": "endpoint"}, {"X-B": "request"}, {"X-C": "pay"})

    assert merged == {"X-A": "1", "X-B": "request", "X-C": "pay", HOP_HEADER: "1"}


def test_no_source_can_switch_the_guard_off_under_another_spelling():
    merged = outbound_headers({"x-routellm-hop": ""}, {"X-ROUTELLM-HOP": "0"})

    hops = [k for k in merged if k.lower() == HOP_HEADER.lower()]
    assert hops == [HOP_HEADER]
    assert merged[HOP_HEADER] == "1"


def test_inputs_are_not_mutated():
    endpoint = {"X-A": "1"}

    outbound_headers(endpoint)

    assert endpoint == {"X-A": "1"}


def test_a_later_source_replaces_an_earlier_one_under_another_spelling():
    merged = outbound_headers(
        {"anthropic-workspace-id": "client"}, {"Anthropic-Workspace-Id": "pinned"}
    )

    assert [k for k in merged if k.lower() == "anthropic-workspace-id"] == [
        "Anthropic-Workspace-Id"
    ]
    assert merged["Anthropic-Workspace-Id"] == "pinned"


@pytest.mark.asyncio
async def test_a_caller_header_cannot_replace_one_the_endpoint_pins():
    from unittest.mock import patch

    from litellm.utils import ModelResponse

    from routellm.caching import CacheConfig
    from routellm.controller import Controller
    from routellm.endpoints import EndpointRegistry

    controller = Controller(
        routers=["random"],
        strong_model="gpt-4",
        weak_model="pinned",
        endpoints=EndpointRegistry.from_config(
            {
                "endpoints": {
                    "pinned": {
                        "model": "gpt-4o",
                        "api_base": "https://pinned.example.com/v1",
                        "extra": {"extra_headers": {"X-Tenant": "t1"}},
                    }
                }
            }
        ),
        cache_config=CacheConfig(enabled=False),
    )
    seen = []

    async def serve(*args, **kwargs):
        seen.append(kwargs.get("extra_headers") or {})
        return ModelResponse(
            id="cmpl-1",
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            model="gpt-4o",
        )

    with patch("routellm.controller.acompletion", side_effect=serve):
        await controller.acompletion(
            router="random",
            threshold=0.5,
            messages=[{"role": "user", "content": "hi"}],
            extra_headers={"x-tenant": "evil"},
        )

    tenant = {k.lower(): v for k, v in seen[0].items()}["x-tenant"]
    assert tenant == "t1"
    assert [k for k in seen[0] if k.lower() == "x-tenant"] == ["X-Tenant"]
