"""Per-tier figures and per-leaf pick counts of a replayed routing.

Expected values are worked out from the fixture table (`routing_eval_world`)
and its two configs (`routing_replay_world`), not read from the code under test.
"""

import json

import pytest

from routellm.evals.routing_replay import ReplayOptions, config_from_mapping, replay_inputs
from routellm.evals.routing_report import build_scored_set
from routellm.evals.routing_tiers import TierNode, leaf_picks, tier_stats
from routellm.tests.routing_eval_world import close
from routellm.tests.routing_replay_world import CONFIG_A, CONFIG_B, make_scored_outcomes


def _figures(config, options=ReplayOptions()):  # noqa: B008
    outcomes = make_scored_outcomes()
    got = replay_inputs(config_from_mapping(config), outcomes, options)
    s = build_scored_set(outcomes, got.decisions, got.pool, got.pre_excluded)
    paths = {p.prompt_id: p.path for p in got.replay.prompts if p.path}
    return s, paths, got.replay.tiers


def test_the_replay_reports_the_tree_it_walked():
    _, _, tiers = _figures(CONFIG_A)
    assert [(t.name, t.strong, set(t.leaves)) for t in tiers] == [
        ("default", "big", {"big", "mid", "small"}),
        ("lower", "mid", {"mid", "small"}),
    ]
    _, _, flat = _figures(CONFIG_B)
    assert [(t.name, t.strong, set(t.leaves)) for t in flat] == [("default", "big", {"big", "mid"})]


def test_tier_a_default_covers_every_scored_prompt():
    s, paths, tiers = _figures(CONFIG_A)
    top = tier_stats(s, paths, tiers)[0]
    assert (top.tier, top.n, top.leaves) == ("default", 7, ("big", "mid", "small"))
    close(top.strong_share, 3 / 7)  # p3, p4, p7
    close(top.routing_score, 5 / 7)
    close(top.routing_cost_per_req, 0.348 / 7)
    assert top.best_single == "big"
    close(top.best_single_score, 5 / 7)
    close(top.best_single_cost_per_req, 0.10)
    close(top.oracle_score, 6 / 7)
    close(top.oracle_cost_per_req, 0.02)
    close(top.overpay_rate, 2 / 7)


def test_tier_a_lower_covers_only_the_prompts_that_reached_it():
    s, paths, tiers = _figures(CONFIG_A)
    lower = tier_stats(s, paths, tiers)[1]
    assert (lower.tier, lower.n, lower.strong, lower.leaves) == (
        "lower",
        4,
        "mid",
        ("mid", "small"),
    )
    close(lower.strong_share, 2 / 4)  # p2 and p5 pick mid; p1 and p6 pick small
    close(lower.routing_score, 3 / 4)
    close(lower.routing_cost_per_req, 0.012)
    assert lower.best_single == "small"  # ties mid at 0.5, cheaper
    close(lower.best_single_score, 0.5)
    close(lower.best_single_cost_per_req, 0.004)
    close(lower.oracle_score, 0.75)
    close(lower.oracle_cost_per_req, 0.008)
    close(lower.overpay_rate, 1 / 4)  # p5: every leaf fails, mid chosen over small


def test_a_flat_pair_is_one_node():
    s, paths, tiers = _figures(CONFIG_B)
    (only,) = tier_stats(s, paths, tiers)
    assert (only.tier, only.n, only.leaves) == ("default", 7, ("big", "mid"))
    close(only.strong_share, 3 / 7)
    close(only.routing_score, 4 / 7)
    close(only.routing_cost_per_req, 0.38 / 7)
    assert only.best_single == "big"
    close(only.oracle_score, 6 / 7)
    close(only.oracle_cost_per_req, 0.3 / 7)
    close(only.overpay_rate, 1 / 7)


def test_a_tier_no_scored_prompt_reached_has_no_figures():
    s, paths, tiers = _figures(CONFIG_A, ReplayOptions(threshold=0.0))  # always strong
    assert [t.tier for t in tier_stats(s, paths, tiers)] == ["default"]
    (top,) = tier_stats(s, paths, tiers)
    close(top.strong_share, 1.0)


def test_a_path_through_a_tier_that_ends_outside_its_leaves_is_refused():
    s, paths, _ = _figures(CONFIG_A)
    narrow = [TierNode("lower", "mid", ("mid",))]  # p1 reaches `lower` and picks small
    with pytest.raises(ValueError, match="outside its leaves"):
        tier_stats(s, paths, narrow)


def test_tier_figures_serialise():
    s, paths, tiers = _figures(CONFIG_A)
    blob = json.loads(
        json.dumps([t.as_json() for t in tier_stats(s, paths, tiers)], allow_nan=False)
    )
    assert set(blob[1]) == {
        "tier",
        "n",
        "strong",
        "strong_share",
        "leaves",
        "routing",
        "best_single",
        "oracle",
        "overpay_rate",
    }
    assert blob[1]["leaves"] == ["mid", "small"]
    assert set(blob[1]["best_single"]) == {"id", "score", "cost_per_req"}


def test_leaf_picks_count_the_scored_prompts_per_endpoint():
    s, _, _ = _figures(CONFIG_A)
    assert [(p.id, p.picks) for p in leaf_picks(s)] == [("big", 3), ("mid", 2), ("small", 2)]
    close(leaf_picks(s)[0].share, 3 / 7)
    assert sum(p.share for p in leaf_picks(s)) == pytest.approx(1.0)
    s, _, _ = _figures(CONFIG_B)
    assert [(p.id, p.picks) for p in leaf_picks(s)] == [("big", 3), ("mid", 4)]
    assert leaf_picks(s)[0].as_json() == {"id": "big", "picks": 3, "share": 3 / 7}
