"""Replay of what the live decision reads besides router scores.

Frozen state reports its source, seeded state is seeded, state the replay
does not carry is listed, and nothing reaches the network, including a
models.dev snapshot past its time to live.
"""

import hashlib
import json
import socket
import time

import pytest
import yaml

from routellm import pairing
from routellm.config import load_config
from routellm.evals.outcomes import write_outcomes
from routellm.evals.routing_replay import (
    ReplayError,
    ReplayOptions,
    config_from_loaded,
    config_from_mapping,
    replay,
)
from routellm.pairing import CATALOG_CACHE_ENV, CatalogUnavailable, ModelRecord, write_snapshot
from routellm.tests.routing_eval_world import A_PICKS, B_PICKS
from routellm.tests.routing_replay_world import (
    CONFIG_A,
    CONFIG_B,
    ENDPOINTS,
    make_scored_outcomes,
    write_config,
)


@pytest.fixture
def outcomes():
    return make_scored_outcomes()


@pytest.fixture
def sockets(monkeypatch):
    """Count every socket-level attempt; each one is refused."""
    attempts = []

    def refuse(name):
        def blocked(*args, **kwargs):
            attempts.append((name, args[:2]))
            raise OSError(f"no network in this test: {name}")

        return blocked

    monkeypatch.setattr(socket.socket, "connect", refuse("connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", refuse("connect_ex"))
    monkeypatch.setattr(socket, "create_connection", refuse("create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", refuse("getaddrinfo"))
    return attempts


@pytest.fixture
def fetches(monkeypatch):
    """Replace the catalog fetch with a counter that fails like an unreachable source."""
    calls = []

    def fetch():
        calls.append(1)
        raise CatalogUnavailable("models.dev unreachable")

    monkeypatch.setattr(pairing, "_fetch_catalog", fetch)
    return calls


@pytest.fixture
def snapshot(monkeypatch, tmp_path):
    path = tmp_path / "models_dev.json"
    monkeypatch.setenv(CATALOG_CACHE_ENV, str(path))
    return path


def _selector_config(strong):
    endpoints = {
        "big": {"model": "gpt-4o", "tags": ["cloud"], "quality": 90},
        "mid": {"model": "gpt-4o-mini", "tags": ["cloud"], "quality": 50},
        "small": {
            "model": "ollama_chat/qwen3:8b",
            "api_base": "http://127.0.0.1:11434/v1",
            "tags": ["local"],
            "quality": 10,
        },
    }
    tiers = {
        "default": {
            "router": "mf",
            "threshold": 0.5,
            "strong": strong,
            "weak": {"select": "tag:local"},
        }
    }
    return {"endpoints": endpoints, "tiers": tiers}


def _openai_records():
    return [
        ModelRecord(provider="openai", id="gpt-4o", tool_call=True),
        ModelRecord(provider="openai", id="gpt-4o-mini", tool_call=True),
    ]


# --- selectors ---------------------------------------------------------------


def test_a_tag_selector_tier_is_replayed(outcomes):
    config = _selector_config({"select": "tag:cloud"})
    result = replay(config_from_mapping(config), outcomes)
    # strong = best cloud endpoint (big), weak = best local one (small)
    assert [p.choice for p in result.prompts] == [
        "small" if choice == "mid" else choice for choice in B_PICKS
    ]
    assert {e["picked"] for p in result.prompts for e in p.path} == {"big", "small"}


# --- no fetch, ever ------------------------------------------------------------


def test_a_plain_replay_makes_no_socket_attempt(outcomes, sockets, fetches):
    replay(config_from_mapping(CONFIG_A), outcomes)
    assert sockets == []
    assert fetches == []


def test_the_shipped_loader_would_fetch_past_the_time_to_live(snapshot, fetches):
    stale = time.time() - pairing.CATALOG_TTL_SECONDS - 60
    write_snapshot(snapshot, _openai_records(), fetched_at=stale)
    pairing.load_catalog()
    assert fetches == [1]  # the loader tries the network first: the replay must not let it


def test_a_stale_snapshot_is_used_without_a_fetch(outcomes, snapshot, fetches, sockets):
    stale = time.time() - pairing.CATALOG_TTL_SECONDS - 60
    write_snapshot(snapshot, _openai_records(), fetched_at=stale)
    before = snapshot.read_bytes()
    config = _selector_config({"select": "tool_call:true"})  # a catalog term: needs the snapshot

    result = replay(config_from_mapping(config), outcomes)

    assert [p.choice for p in result.prompts] == [
        "small" if choice == "mid" else choice for choice in B_PICKS
    ]
    assert fetches == []
    assert sockets == []
    assert snapshot.read_bytes() == before  # no refresh written either
    assert result.determinism["catalog_snapshot"]["fetched_at"] == pytest.approx(stale)


def test_a_missing_snapshot_is_an_error_for_a_catalog_term(outcomes, snapshot, fetches, sockets):
    assert not snapshot.exists()
    config = _selector_config({"select": "tool_call:true"})
    with pytest.raises(ReplayError, match="snapshot"):
        replay(config_from_mapping(config), outcomes)
    assert fetches == []
    assert sockets == []
    assert not snapshot.exists()


def test_a_tag_only_config_needs_no_snapshot(outcomes, snapshot, fetches, sockets):
    result = replay(config_from_mapping(_selector_config({"select": "tag:cloud"})), outcomes)
    assert len(result.prompts) == 8
    assert fetches == []
    assert sockets == []


def test_the_fetch_function_is_never_replaced_by_a_replay(outcomes, fetches):
    stub = pairing._fetch_catalog
    replay(config_from_mapping(CONFIG_B), outcomes)
    assert pairing._fetch_catalog is stub
    assert fetches == []


# --- determinism ---------------------------------------------------------------


def test_two_runs_are_identical(tmp_path):
    config_path = write_config(tmp_path / "config.yaml", CONFIG_A)
    outcomes_path = tmp_path / "outcomes.jsonl"
    write_outcomes(outcomes_path, make_scored_outcomes())

    resolved = load_config(explicit=config_path)
    runs = [
        replay(
            config_from_loaded(resolved),
            make_scored_outcomes(),
            ReplayOptions(seed=3),
            outcomes_sha256=hashlib.sha256(outcomes_path.read_bytes()).hexdigest(),
        )
        for _ in range(2)
    ]

    assert runs[0].prompts == runs[1].prompts
    assert runs[0].determinism == runs[1].determinism
    record = runs[0].determinism
    canonical = json.dumps(resolved.data, sort_keys=True, default=str).encode()
    assert record["config_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert record["outcomes_sha256"] == hashlib.sha256(outcomes_path.read_bytes()).hexdigest()
    assert record["seed"] == 3
    assert record["score_source"] == {
        "mf": {"source": "outcome set scores", "prompts": 8, "of": 8},
        "sw_ranking": {"source": "outcome set scores", "prompts": 8, "of": 8},
    }
    assert record["not_replayed"] == []


def test_the_record_changes_with_the_config_bytes(outcomes):
    one = replay(config_from_mapping(CONFIG_A), outcomes).determinism
    two = replay(config_from_mapping(CONFIG_B), outcomes).determinism
    assert one["config_sha256"] != two["config_sha256"]


def _group_config():
    endpoints = {**ENDPOINTS, "mid2": {"model": "gpt-4o-mini"}, "mid3": {"model": "gpt-4o"}}
    groups = {"pool": {"members": {"mid": 1, "mid2": 1, "mid3": 1}}}
    tiers = {"default": {"router": "mf", "threshold": 0.5, "strong": "big", "weak": "pool"}}
    return {"endpoints": endpoints, "groups": groups, "tiers": tiers}


def _members(seed, outcomes):
    result = replay(config_from_mapping(_group_config()), outcomes, ReplayOptions(seed=seed))
    return [p.choice for p in result.prompts]


def test_a_group_member_is_drawn_from_the_seed_in_file_order(outcomes):
    assert _members(0, outcomes) == _members(0, outcomes)
    runs = {tuple(_members(seed, outcomes)) for seed in range(6)}
    assert len(runs) > 1  # the draw does depend on the seed
    drawn = _members(0, outcomes)
    assert {drawn[i] for i in (2, 3, 6)} == {"big"}  # strong side: no draw
    assert set(drawn) <= {"big", "mid", "mid2", "mid3"}


def test_a_group_pick_names_its_group_in_the_path(outcomes):
    result = replay(config_from_mapping(_group_config()), outcomes)
    assert result.prompts[0].path[-1]["group"] == "pool"


# --- frozen and not replayed ----------------------------------------------------


def test_the_quality_sidecar_is_reported_by_path_and_hash(tmp_path, outcomes):
    sidecar = tmp_path / "quality.yaml"
    sidecar.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "generated_at": "2026-09-21T10:00:00Z",
                "min_samples": 1,
                "transform": "linear",
                "source": "evals",
                "endpoints": {
                    "big": {"quality": 90, "n": 5, "by_area": {}},
                    "mid": {"quality": 60, "n": 5, "by_area": {}},
                },
            }
        )
    )
    config_path = write_config(
        tmp_path / "config.yaml", {**CONFIG_B, "quality_from": "quality.yaml"}
    )
    result = replay(config_from_loaded(load_config(explicit=config_path)), outcomes)
    assert result.determinism["quality_sidecar"] == {
        "path": str(sidecar.resolve()),
        "sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(),
    }
    assert replay(config_from_mapping(CONFIG_B), outcomes).determinism["quality_sidecar"] is None


@pytest.mark.parametrize(
    ("section", "name"),
    [
        ({"cache": {"enabled": True}}, "cache"),
        ({"session_affinity": {"enabled": True}}, "session_affinity"),
        ({"comparison": {"enabled": True}}, "comparison"),
        ({"decision": {"endpoint": "mid"}}, "decision"),
        ({"quota": {"enabled": True}}, "quota"),
    ],
)
def test_an_enabled_section_the_replay_does_not_carry_is_listed(outcomes, section, name):
    result = replay(config_from_mapping({**CONFIG_B, **section}), outcomes)
    assert result.not_replayed == (f"NOT REPLAYED: {name}",)
    assert result.determinism["not_replayed"] == [f"NOT REPLAYED: {name}"]
    assert [p.choice for p in result.prompts] == B_PICKS


def test_a_disabled_section_is_not_listed(outcomes):
    result = replay(config_from_mapping({**CONFIG_B, "cache": {"enabled": False}}), outcomes)
    assert result.not_replayed == ()


def test_a_middleware_that_calls_a_model_is_an_error_unless_ignored(outcomes):
    config = config_from_mapping(
        {
            **CONFIG_B,
            "intents": {"detector": "litellm", "model": "mid", "tiers": {"code": "default"}},
        }
    )
    with pytest.raises(ReplayError, match="intents"):
        replay(config, outcomes)
    result = replay(config, outcomes, ReplayOptions(ignore_unreplayed=True))
    assert result.not_replayed == ("NOT REPLAYED: intents",)
    assert [p.choice for p in result.prompts] == B_PICKS


# --- traffic rules and requirements -------------------------------------------


_TRAFFIC = {
    "traffic": {
        "rules": [{"name": "cheap", "pattern": "question p1", "strong": "mid", "weak": "small"}]
    }
}


def test_traffic_rules_without_prompt_text_are_an_error(outcomes):
    with pytest.raises(ReplayError, match="traffic"):
        replay(config_from_mapping({**CONFIG_B, **_TRAFFIC}), outcomes)


def test_traffic_rules_are_replayed_when_there_is_text():
    outcomes = make_scored_outcomes(messages=True)
    result = replay(config_from_mapping({**CONFIG_B, **_TRAFFIC}), outcomes)
    first = result.prompts[0]  # the rule matches p1 and bypasses the tree
    assert first.path[0]["traffic_rule"] == "cheap"
    assert first.choice in {"mid", "small"}
    assert [p.choice for p in result.prompts[1:]] == B_PICKS[1:]


def test_a_vision_prompt_is_forced_to_the_side_that_can_see():
    outcomes = make_scored_outcomes(messages=True)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    outcomes.prompts[0].messages = [
        {"role": "user", "content": [{"type": "text", "text": "x"}, image]}
    ]
    endpoints = {
        **ENDPOINTS,
        "big": {"model": "gpt-4o", "capabilities": {"vision": True}},
        "mid": {"model": "gpt-4o-mini", "capabilities": {"vision": False}},
    }
    result = replay(config_from_mapping({**CONFIG_B, "endpoints": endpoints}), outcomes)
    forced = result.prompts[0]
    assert forced.choice == "big"  # the score alone would have picked mid
    assert forced.path[0]["capability_forced"] == "strong"
    assert [p.choice for p in result.prompts[1:]] == B_PICKS[1:]


def test_requirements_are_not_derived_without_messages(outcomes):
    result = replay(config_from_mapping(CONFIG_A), outcomes)
    assert [p.choice for p in result.prompts] == A_PICKS
    assert all("capability_forced" not in e for p in result.prompts for e in p.path)
