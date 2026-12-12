"""Decision replay: the shipped routing decision, run per prompt from recorded router scores.

Fixture configs A (two levels) and B (flat) from `routing_replay_world` are
replayed through the real `Controller`; the picks must be the hand-derived
ones in `routing_eval_world`, and the figures built on them the ones already
pinned in `test_routing_report`.

The routers module is stubbed for the whole suite, so `routellm.controller.ROUTER_CLS`
and the registry's own dict are different objects under pytest; the replay writes
neither, and hands its routers to the controller it builds.
"""

import pytest

import routellm.controller
from routellm import pairing
from routellm.evals.routing_replay import (
    ReplayError,
    ReplayOptions,
    UnscorableRouter,
    config_from_mapping,
    replay,
    replay_inputs,
)
from routellm.evals.routing_report import evaluate_routing
from routellm.tests.routing_eval_world import A_PICKS, B_PICKS, POOL_A, POOL_B, close, decisions
from routellm.tests.routing_replay_world import (
    CONFIG_A,
    CONFIG_B,
    make_scored_outcomes,
    with_lower_router,
)

IDS = [f"p{i}" for i in range(1, 9)]


@pytest.fixture
def outcomes():
    return make_scored_outcomes()


def _picks(result):
    return [p.choice for p in result.prompts]


# --- picks and paths --------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "picks"), [(CONFIG_A, A_PICKS), (CONFIG_B, B_PICKS)], ids=["A", "B"]
)
def test_replay_gives_the_picks_in_the_spec_table(outcomes, config, picks):
    result = replay(config_from_mapping(config), outcomes)
    assert [p.prompt_id for p in result.prompts] == IDS
    assert _picks(result) == picks
    assert all(p.exclusion is None for p in result.prompts)


def test_pools_are_the_reachable_endpoints_that_have_a_column(outcomes):
    assert replay(config_from_mapping(CONFIG_A), outcomes).pool == POOL_A
    assert replay(config_from_mapping(CONFIG_B), outcomes).pool == POOL_B


def test_a_path_has_one_entry_per_level_with_the_recorded_score(outcomes):
    result = replay(config_from_mapping(CONFIG_A), outcomes)
    by_id = {p.prompt_id: p.path for p in result.prompts}
    top_only = by_id["p3"]  # mf 0.8: strong at the first level, no second level
    assert [
        (e["tier"], e["router"], e["threshold"], e["win_rate"], e["picked"]) for e in top_only
    ] == [("default", "mf", 0.5, 0.8, "big")]
    both = by_id["p2"]  # mf 0.3 -> lower; sw_ranking 0.7 -> mid
    assert [(e["tier"], e["router"], e["win_rate"], e["picked"]) for e in both] == [
        ("default", "mf", 0.3, "lower"),
        ("lower", "sw_ranking", 0.7, "mid"),
    ]
    assert [e["picked"] for e in by_id["p1"]] == ["lower", "small"]


def test_the_threshold_comparison_is_the_shipped_greater_or_equal(outcomes):
    for prompt in outcomes.prompts:
        prompt.scores = {"mf": 0.5, "sw_ranking": 0.5}
    result = replay(config_from_mapping(CONFIG_A), outcomes)
    assert set(_picks(result)) == {"big"}


def test_a_flat_config_is_a_single_level(outcomes):
    result = replay(config_from_mapping(CONFIG_B), outcomes)
    assert all(len(p.path) == 1 for p in result.prompts)


def test_random_is_replaced_like_any_other_router(outcomes):
    for prompt in outcomes.prompts:
        prompt.scores = {"random": 0.9}
    config = {
        **CONFIG_B,
        "tiers": {"default": {**CONFIG_B["tiers"]["default"], "router": "random"}},
    }
    result = replay(config_from_mapping(config), outcomes)
    assert set(_picks(result)) == {"big"}
    assert {e["win_rate"] for p in result.prompts for e in p.path} == {0.9}


def test_a_router_of_an_unreached_tier_is_replaced_too(outcomes):
    config = {
        **CONFIG_B,
        "tiers": {
            **CONFIG_B["tiers"],
            "spare": {"router": "bert", "threshold": 0.5, "strong": "small", "weak": "alt"},
        },
    }
    assert _picks(replay(config_from_mapping(config), outcomes)) == B_PICKS


# --- the figures --------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "picks", "pool"),
    [(CONFIG_A, A_PICKS, POOL_A), (CONFIG_B, B_PICKS, POOL_B)],
    ids=["A", "B"],
)
def test_replayed_inputs_reproduce_the_hand_built_report(outcomes, config, picks, pool):
    got = replay_inputs(config_from_mapping(config), outcomes)
    report = evaluate_routing(outcomes, got.decisions, got.pool, pre_excluded=got.pre_excluded)
    want = evaluate_routing(outcomes, decisions(picks), pool, pre_excluded=())
    assert report.as_json() == want.as_json()


def test_the_replayed_figures_for_a(outcomes):
    got = replay_inputs(config_from_mapping(CONFIG_A), outcomes)
    report = evaluate_routing(outcomes, got.decisions, got.pool, pre_excluded=got.pre_excluded)
    close(report.routing.score, 5 / 7)
    close(report.routing.cost_per_req, 0.348 / 7)
    assert report.scored.coverage_json()["excluded"] == {
        "no_router_score": 0,
        "choice_not_in_outcomes": 0,
        "choice_no_cell": 1,
        "incomplete_pool": 0,
    }


# --- the uniform threshold override -----------------------------------------


def test_the_override_reaches_every_level(outcomes):
    result = replay(config_from_mapping(CONFIG_A), outcomes, ReplayOptions(threshold=1.0))
    assert set(_picks(result)) == {"small"}  # t=1: the deepest weak side, always
    assert {e["threshold"] for p in result.prompts for e in p.path} == {1.0}


def test_threshold_zero_is_always_the_top_strong_side(outcomes):
    result = replay(config_from_mapping(CONFIG_A), outcomes, ReplayOptions(threshold=0.0))
    assert set(_picks(result)) == {"big"}
    assert all(len(p.path) == 1 for p in result.prompts)


def test_the_sweep_row_of_the_spec(outcomes):
    options = ReplayOptions(sweep=(0.0, 0.5, 1.0))
    got = replay_inputs(config_from_mapping(CONFIG_A), outcomes, options)
    points = [(p.score, p.cost_per_req) for p in got.operating_points]
    for (score, cost), (want_score, want_cost) in zip(
        points, [(5 / 7, 0.10), (5 / 7, 0.348 / 7), (4 / 7, 0.004)], strict=True
    ):
        close(score, want_score)
        close(cost, want_cost)
    report = evaluate_routing(
        outcomes,
        got.decisions,
        got.pool,
        pre_excluded=got.pre_excluded,
        operating_points=got.operating_points,
    )
    close(report.cost_saved.saved_per_req, 0.10 - 0.348 / 7)
    assert report.cost_saved.point == "shipped"


def test_a_sweep_point_that_needs_a_missing_score_is_an_error(outcomes):
    for prompt in outcomes.prompts:  # recorded for the original walk only
        if prompt.scores["mf"] >= 0.5:
            prompt.scores.pop("sw_ranking")
    with pytest.raises(ValueError, match=r"threshold 1\.0"):
        replay_inputs(config_from_mapping(CONFIG_A), outcomes, ReplayOptions(sweep=(1.0,)))


# --- routers that cannot score ----------------------------------------------


def test_a_router_with_no_recorded_score_is_an_error_naming_it_and_its_levels(outcomes):
    config = with_lower_router(CONFIG_A, "random")  # no `random` column in the file
    with pytest.raises(UnscorableRouter) as caught:
        replay(config_from_mapping(config), outcomes)
    assert caught.value.routers == {"random": ("lower",)}
    assert "random" in str(caught.value)
    assert "lower" in str(caught.value)


def test_allow_partial_excludes_and_counts_the_prompts_that_reach_it(outcomes):
    config = with_lower_router(CONFIG_A, "random")
    got = replay_inputs(config_from_mapping(config), outcomes, ReplayOptions(allow_partial=True))
    # mf < 0.5 reaches `lower`: p1 p2 p5 p6 and p8
    assert got.pre_excluded == ("p1", "p2", "p5", "p6", "p8")
    assert got.decisions == {"p3": "big", "p4": "big", "p7": "big"}
    report = evaluate_routing(outcomes, got.decisions, got.pool, pre_excluded=got.pre_excluded)
    coverage = report.scored.coverage_json()
    assert coverage["n"] == 8
    assert coverage["scored"] == 3
    assert coverage["excluded"]["no_router_score"] == 5
    assert coverage["excluded"]["choice_no_cell"] == 0  # p8 is counted first as no score


def test_a_prompt_missing_one_score_is_excluded_and_counted(outcomes):
    outcomes.prompts[2].scores.pop("mf")  # p3
    got = replay_inputs(config_from_mapping(CONFIG_A), outcomes)
    assert got.pre_excluded == ("p3",)
    assert "p3" not in got.decisions
    assert [p.exclusion for p in got.replay.prompts].count("no_router_score") == 1
    report = evaluate_routing(outcomes, got.decisions, got.pool, pre_excluded=got.pre_excluded)
    assert report.scored.coverage_json()["excluded"]["no_router_score"] == 1


def test_a_missing_score_is_never_a_zero(outcomes):
    outcomes.prompts[2].scores.pop("mf")  # p3 would be `lower` at a score of 0
    result = replay(config_from_mapping(CONFIG_A), outcomes)
    p3 = result.prompts[2]
    assert p3.choice is None
    assert p3.path is None


# --- module state is never touched --------------------------------------------


class _Observing(dict):
    """A prompt's scores that report module state each time the scorer reads one."""

    def __init__(self, data, probe):
        super().__init__(data)
        self._probe = probe

    def __getitem__(self, key):
        self._probe()
        return super().__getitem__(key)


def _module_state():
    table = routellm.controller.ROUTER_CLS
    return table, dict(table), pairing._fetch_catalog


def test_module_state_is_never_touched_during_or_after_a_replay(outcomes):
    table, contents, fetch = _module_state()
    seen = []

    def probe():
        now_table, now_contents, now_fetch = _module_state()
        seen.append(now_table is table and now_contents == contents and now_fetch is fetch)

    for prompt in outcomes.prompts:
        prompt.scores = _Observing(prompt.scores, probe)
    replay(config_from_mapping(CONFIG_A), outcomes)

    assert seen
    assert all(seen)
    after_table, after_contents, after_fetch = _module_state()
    assert after_table is table
    assert after_contents == contents
    assert list(after_table) == list(contents)
    assert after_fetch is fetch


def test_module_state_is_untouched_after_a_failed_replay():
    outcomes = make_scored_outcomes(messages=True)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    outcomes.prompts[0].messages = [{"role": "user", "content": [image]}]
    blind = {"capabilities": {"vision": False}}
    endpoints = {
        **CONFIG_B["endpoints"],
        "big": {"model": "gpt-4o", **blind},
        "mid": {"model": "gpt-4o-mini", **blind},
    }
    table, contents, fetch = _module_state()
    with pytest.raises(ReplayError, match="p1"):  # no side can serve it: raised mid-replay
        replay(config_from_mapping({**CONFIG_B, "endpoints": endpoints}), outcomes)
    after_table, after_contents, after_fetch = _module_state()
    assert after_table is table
    assert after_contents == contents
    assert after_fetch is fetch
