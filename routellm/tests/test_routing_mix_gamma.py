"""Tests for the cost-matched mix and for gamma, on the shared fixture.

The mix: hull pair, weight, paired interval, forced pair, and every
`n/a` case. Gamma: the two figures of the fixture with their pair counts,
and the counting itself against a brute-force loop. Expected values come
from the fixture's table in `routing_eval_world`, not from the code under test.
"""

import math
from fractions import Fraction as F

import numpy as np
import pytest

from routellm.evals.outcomes import Cell, Meta, OutcomeSet, Prompt
from routellm.evals.routing_gamma import goodman_kruskal
from routellm.evals.routing_mix import Z, cost_matched_mix
from routellm.evals.routing_report import evaluate_routing
from routellm.tests.routing_eval_world import (
    A_PICKS,
    B_PICKS,
    POOL_A,
    POOL_B,
    close,
    decisions,
    make_outcomes,
)


@pytest.fixture(scope="module")
def outcomes():
    return make_outcomes()


@pytest.fixture(scope="module")
def report_a(outcomes):
    return evaluate_routing(outcomes, decisions(A_PICKS), POOL_A)


@pytest.fixture(scope="module")
def report_b(outcomes):
    return evaluate_routing(outcomes, decisions(B_PICKS), POOL_B)


# --- cost-matched mix -------------------------------------------------------


def test_mix_a_takes_the_hull_pair_big_small(report_a):
    mix = report_a.mix
    assert mix.pair == ("big", "small")
    assert mix.unmatched is None
    close(mix.w, F(10, 21))
    close(mix.score, F(94, 147))


def test_mix_a_delta_sd_and_interval(report_a):
    mix = report_a.mix
    d = [0, F(11, 21), F(11, 21), 0, 0, 0, -F(11, 21)]
    delta = sum(d) / 7
    sd = float(F(11, 21)) * math.sqrt(10 / 21)
    half = 1.959964 * sd / math.sqrt(7)
    close(mix.delta, delta)
    close(mix.sd, sd)
    close(mix.ci[0], float(delta) - half)
    close(mix.ci[1], float(delta) + half)
    # the figures as the design table rounds them
    assert mix.delta == pytest.approx(0.074830, abs=5e-7)
    assert mix.sd == pytest.approx(0.361463, abs=5e-6)
    assert mix.ci == pytest.approx((-0.192941, 0.342600), abs=5e-6)


def test_mix_a_saving_is_what_the_mix_would_pay_for_the_same_score(report_a):
    close(report_a.mix.mix_saving, 0.10 - 0.348 / 7)


def test_mix_b_is_big_mid_and_the_routing_is_worse(report_b):
    mix = report_b.mix
    assert mix.pair == ("big", "mid")
    close(mix.w, F(3, 7))
    close(mix.score, F(31, 49))
    d = [0, 0, F(4, 7), 0, 0, -F(3, 7), -F(4, 7)]
    delta = sum(d) / 7
    close(mix.delta, delta)
    assert mix.delta == pytest.approx(-0.061224, abs=5e-7)
    sd = math.sqrt(float(sum((x - delta) ** 2 for x in d) / 6))
    close(mix.sd, sd)
    assert mix.sd == pytest.approx(0.367536, abs=5e-7)
    close(mix.ci[0], float(delta) - Z * sd / math.sqrt(7))
    close(mix.ci[1], float(delta) + Z * sd / math.sqrt(7))
    assert mix.ci == pytest.approx((-0.333494, 0.211045), abs=5e-6)
    close(mix.mix_saving, 0.02 - 0.38 / 7)
    assert mix.mix_saving < 0 < mix.ci[1]


def _arrays(report):
    s = report.scored
    return s.pool, s.score, s.cost, s.routing_score, s.routing_cost


def test_a_forced_pair_replaces_the_search(report_a):
    pool, score, cost, p_score, p_cost = _arrays(report_a)
    mix = cost_matched_mix(pool, score, cost, p_score, p_cost, pair=("small", "big"))
    assert mix.pair == ("big", "small")
    forced = cost_matched_mix(pool, score, cost, p_score, p_cost, pair=("mid", "big"))
    assert forced.pair == ("big", "mid")
    close(forced.w, (0.348 / 7 - 0.02) / 0.08)
    with pytest.raises(ValueError, match="two distinct pool endpoints"):
        cost_matched_mix(pool, score, cost, p_score, p_cost, pair=("big", "alt"))


def test_a_forced_pair_that_does_not_bracket_the_routing_cost_is_unmatched(report_a):
    pool, score, cost, p_score, p_cost = _arrays(report_a)
    mix = cost_matched_mix(pool, score, cost, p_score, p_cost, pair=("mid", "small"))
    assert mix.unmatched == "routing cost outside the forced pair"
    assert mix.delta is None


def test_a_routing_cheaper_than_every_endpoint_has_no_mix(report_a):
    pool, score, cost, _, _ = _arrays(report_a)
    n = len(score)
    mix = cost_matched_mix(pool, score, cost, np.ones(n), np.full(n, 0.001))
    assert mix.unmatched == "routing cheaper than every endpoint"
    assert (mix.pair, mix.w, mix.score, mix.delta, mix.sd, mix.ci, mix.mix_saving) == (None,) * 7
    assert mix.as_json()["unmatched"] == "routing cheaper than every endpoint"
    assert mix.as_json()["ci"] is None


def test_a_routing_dearer_than_every_endpoint_has_no_mix(report_a):
    pool, score, cost, _, _ = _arrays(report_a)
    n = len(score)
    mix = cost_matched_mix(pool, score, cost, np.ones(n), np.full(n, 0.5))
    assert mix.unmatched == "routing dearer than every endpoint"


def test_one_endpoint_or_equal_costs_have_no_mix():
    score = np.array([[1.0], [0.0]])
    one = cost_matched_mix(
        ["x"], score, np.full((2, 1), 0.1), np.array([1.0, 0.0]), np.full(2, 0.1)
    )
    assert one.unmatched == "one endpoint"
    twin = np.full((2, 2), 0.1)
    two = cost_matched_mix(["x", "y"], np.ones((2, 2)), twin, np.ones(2), np.full(2, 0.1))
    assert two.unmatched == "equal costs"


def test_one_prompt_gives_a_delta_and_no_interval():
    pool = ["big", "small"]
    score = np.array([[1.0, 0.0]])
    cost = np.array([[0.1, 0.0]])
    mix = cost_matched_mix(pool, score, cost, np.array([1.0]), np.array([0.05]))
    close(mix.delta, 0.5)
    assert mix.sd is None
    assert mix.ci is None


def test_a_zero_spread_collapses_the_interval_to_delta():
    pool = ["big", "small"]
    score = np.array([[1.0, 1.0], [1.0, 1.0]])
    cost = np.array([[0.1, 0.0], [0.1, 0.0]])
    mix = cost_matched_mix(pool, score, cost, np.ones(2), np.full(2, 0.05))
    close(mix.sd, 0.0)
    assert mix.ci == (mix.delta, mix.delta)


def test_the_mix_saving_is_null_outside_the_pair_scores(report_a):
    pool, score, cost, _, p_cost = _arrays(report_a)
    mix = cost_matched_mix(pool, score, cost, np.ones(len(p_cost)), p_cost)
    assert mix.unmatched is None
    assert mix.mix_saving is None


# --- gamma ------------------------------------------------------------------


def test_difficulty_gamma_a(report_a):
    g = report_a.gamma_difficulty
    assert (g.concordant, g.discordant) == (4, 5)
    close(g.gamma, F(-1, 9))
    assert g.n == 7
    assert g.note == {"ability_source": "measured"}


def test_length_gamma_a(report_a):
    g = report_a.gamma_length
    assert (g.concordant, g.discordant) == (13, 3)
    close(g.gamma, 0.625)
    assert g.note == {"excluded": 0}


def test_gamma_b(report_b):
    close(report_b.gamma_difficulty.gamma, 0.0)
    close(report_b.gamma_length.gamma, 0.5)


def test_a_supplied_ability_replaces_the_measured_one(outcomes):
    flipped = {"big": 1.0, "mid": 2.0, "small": 3.0}
    got = evaluate_routing(outcomes, decisions(A_PICKS), POOL_A, ability=flipped)
    assert got.gamma_difficulty.note == {"ability_source": "supplied"}
    assert got.gamma_difficulty.gamma != pytest.approx(-1 / 9)
    with pytest.raises(ValueError, match="no value for chosen endpoint"):
        evaluate_routing(outcomes, decisions(A_PICKS), POOL_A, ability={"big": 1.0})


def test_the_pass_threshold_sets_what_counts_as_a_fail(outcomes):
    # scores are 0 or 1, so any threshold in (0, 1] gives the same difficulty
    a = evaluate_routing(outcomes, decisions(A_PICKS), POOL_A, pass_threshold=1.0)
    close(a.gamma_difficulty.gamma, F(-1, 9))


def test_a_prompt_without_every_length_leaves_the_length_figure(outcomes):
    bare = make_outcomes()
    bare.prompts[0].cells["mid"] = Cell(1.0, 0.02)  # no answer_len
    got = evaluate_routing(bare, decisions(A_PICKS), POOL_A)
    assert got.gamma_length.note == {"excluded": 1}
    assert got.gamma_length.n == 6


def test_no_lengths_at_all_makes_the_length_gamma_null():
    one = OutcomeSet(Meta(), [Prompt("z", cells={"a": Cell(1.0, 0.1), "b": Cell(0.0, 0.2)})])
    got = evaluate_routing(one, {"z": "a"}, ["a", "b"])
    assert got.gamma_length.gamma is None
    assert got.gamma_length.n == 0


@pytest.mark.parametrize("seed", range(5))
def test_goodman_kruskal_matches_a_pairwise_count(seed):
    rng = np.random.default_rng(seed)
    x, y = rng.integers(0, 5, 40), rng.integers(0, 4, 40)
    c = d = 0
    for i in range(40):
        for j in range(i + 1, 40):
            sign = (x[i] - x[j]) * (y[i] - y[j])
            c += sign > 0
            d += sign < 0
    g = goodman_kruskal(x, y)
    assert (g.concordant, g.discordant) == (c, d)
    assert g.ties == 40 * 39 // 2 - c - d


def test_a_variable_without_variation_has_no_gamma():
    assert goodman_kruskal(np.array([1, 1, 1]), np.array([1, 2, 3])).gamma is None
