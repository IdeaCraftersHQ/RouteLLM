"""Tests for the routing figures that need no pairwise machinery, on the shared fixture.

Coverage counts, per-endpoint and routing stats, best single, oracle,
cost saved, overpay and the JSON shape. The fixture is in `routing_eval_world`;
every expected value is worked out from its table, not read from the code
under test.
"""

import json
import math
from fractions import Fraction as F

import pytest

from routellm.evals.outcomes import Cell, OutcomeSet, Prompt, read_outcomes, write_outcomes
from routellm.evals.routing_report import (
    EndpointStat,
    OperatingPoint,
    best_single,
    build_scored_set,
    cost_saved,
    endpoint_stats,
    evaluate_routing,
    frontier_flags,
    oracle_choices,
    overpay,
)
from routellm.tests.routing_eval_world import (
    A_PICKS,
    B_PICKS,
    POOL_A,
    POOL_B,
    PRICE,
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


# --- coverage ---------------------------------------------------------------


@pytest.mark.parametrize("which", ["a", "b"])
def test_p8_has_no_mid_cell_so_one_prompt_leaves_the_scored_set(which, report_a, report_b):
    cov = (report_a if which == "a" else report_b).scored.coverage_json()
    assert cov["n"] == 8
    assert cov["scored"] == 7
    assert cov["excluded"] == {
        "choice_no_cell": 1,
        "incomplete_pool": 0,
        "choice_not_in_outcomes": 0,
    }


def test_the_alt_column_is_listed_as_ignored(report_a, report_b):
    assert report_a.scored.coverage_json()["ignored_endpoints"] == ["alt"]
    assert report_b.scored.coverage_json()["ignored_endpoints"] == ["alt", "small"]


def test_scored_set_is_p1_to_p7(report_a):
    assert report_a.scored.prompt_ids == tuple(f"p{i}" for i in range(1, 8))


def test_a_pool_without_the_missing_endpoint_keeps_p8(outcomes):
    vector = decisions(["small"] * 8)
    s = build_scored_set(outcomes, vector, ["big", "small"])
    assert s.n == 8
    assert sum(s.excluded.values()) == 0


def test_a_complete_choice_with_another_pool_cell_missing_is_incomplete_pool(outcomes):
    vector = decisions([*A_PICKS[:7], "big"])  # p8 picks big; its mid cell is missing
    s = build_scored_set(outcomes, vector, POOL_A)
    assert s.n == 7
    assert dict(s.excluded) == {
        "choice_no_cell": 0,
        "incomplete_pool": 1,
        "choice_not_in_outcomes": 0,
    }


def test_a_choice_absent_from_the_whole_file_is_counted_apart(outcomes):
    vector = decisions([*A_PICKS[:7], "ghost"])
    s = build_scored_set(outcomes, vector, POOL_A)
    assert s.n == 7
    assert s.excluded["choice_not_in_outcomes"] == 1
    assert s.excluded["choice_no_cell"] == 0


def test_a_choice_outside_the_pool_is_refused(outcomes):
    with pytest.raises(ValueError, match="outside the pool"):
        build_scored_set(outcomes, decisions(["alt"] * 8), POOL_A)


def test_decisions_must_match_the_prompts(outcomes):
    with pytest.raises(ValueError, match="do not match"):
        build_scored_set(outcomes, {"p1": "big"}, POOL_A)


# --- endpoints, routing, best single ----------------------------------------


def test_endpoint_scores_and_costs_on_s_for_config_a(report_a):
    got = {e.id: e for e in report_a.endpoints}
    for endpoint, score in {"big": F(5, 7), "mid": F(4, 7), "small": F(4, 7)}.items():
        close(got[endpoint].score, score)
        close(got[endpoint].cost_per_req, PRICE[endpoint])
        close(got[endpoint].cost_total, PRICE[endpoint] * 7)


def test_routing_a(report_a):
    close(report_a.routing.score, F(5, 7))
    close(report_a.routing.cost_per_req, 0.348 / 7)
    close(report_a.routing.cost_total, 0.348)


def test_routing_b(report_b):
    close(report_b.routing.score, F(4, 7))
    close(report_b.routing.cost_per_req, 0.38 / 7)


@pytest.mark.parametrize("which", ["a", "b"])
def test_best_single_is_big(which, report_a, report_b):
    best = (report_a if which == "a" else report_b).best_single
    assert best.id == "big"
    close(best.score, F(5, 7))
    close(best.cost_per_req, 0.10)


def test_best_single_breaks_a_score_tie_by_lower_cost_then_name():
    def stat(name, cost):
        return EndpointStat(0.5, cost, cost * 10, id=name)

    assert best_single([stat("a", 0.1), stat("b", 0.02), stat("c", 0.02)]).id == "b"
    assert best_single([stat("z", 0.02), stat("a", 0.1)]).id == "z"
    # the tie in the fixture: mid and small both score 4/7, small is cheaper
    stats = endpoint_stats(build_scored_set(make_outcomes(), decisions(A_PICKS), POOL_A))
    assert best_single([s for s in stats if s.id != "big"]).id == "small"


# --- oracle -----------------------------------------------------------------


def test_oracle_a_picks_and_gaps(report_a):
    s = report_a.scored
    assert oracle_choices(s) == ["small", "mid", "big", "small", "small", "small", "small"]
    o = report_a.oracle
    close(o.score, F(6, 7))
    close(o.cost_per_req, 0.02)
    close(o.acc_gap, F(1, 7))
    close(o.cost_gap, 0.348 / 7 - 0.02)
    close(o.rel_gap, F(1, 6))


def test_oracle_b(report_b):
    assert oracle_choices(report_b.scored) == ["mid", "mid", "big", "mid", "mid", "big", "mid"]
    close(report_b.oracle.score, F(6, 7))
    close(report_b.oracle.cost_per_req, 0.3 / 7)


def test_the_oracle_gap_is_null_when_the_oracle_scores_nothing(outcomes):
    zero = OutcomeSet(
        outcomes.meta, [Prompt("z", cells={"a": Cell(0.0, 0.1), "b": Cell(0.0, 0.2)})]
    )
    got = evaluate_routing(zero, {"z": "a"}, ["a", "b"])
    assert got.oracle.rel_gap is None


# --- cost saved -------------------------------------------------------------


def test_cost_saved_a_at_the_shipped_point_with_equality_counting(report_a):
    c = report_a.cost_saved
    assert c.point == "shipped"
    close(c.saved_per_req, 0.10 - 0.348 / 7)
    close(c.saved_total, (0.10 - 0.348 / 7) * 7)
    close(c.saved_frac, 1 - (0.348 / 7) / 0.10)
    assert c.saved_frac == pytest.approx(0.502857, abs=5e-7)


def test_cost_saved_b_is_not_reached(report_b):
    assert report_b.cost_saved.point is None
    assert report_b.cost_saved.as_json() == "not_reached"


def test_cost_saved_over_a_sweep_picks_the_cheapest_point_that_reaches_the_score():
    best = EndpointStat(5 / 7, 0.10, 0.7, id="big")
    sweep = [
        OperatingPoint("t=0", 5 / 7, 0.10),
        OperatingPoint("t=0.5", 5 / 7, 0.348 / 7),
        OperatingPoint("t=1", 4 / 7, 0.004),
    ]
    got = cost_saved(best, sweep, 7)
    assert got.point == "t=0.5"
    close(got.saved_per_req, 0.10 - 0.348 / 7)
    # a tolerance lets the cheaper, lower-scoring point in
    assert cost_saved(best, sweep, 7, tolerance=1 / 7 + 1e-9).point == "t=1"


def test_cost_saved_fraction_is_null_when_the_best_single_is_free():
    best = EndpointStat(1.0, 0.0, 0.0, id="local")
    got = cost_saved(best, [OperatingPoint("shipped", 1.0, 0.0)], 3)
    assert got.saved_frac is None
    assert got.saved_per_req == 0.0


# --- sweep frontier ---------------------------------------------------------


def test_a_dominated_sweep_point_is_off_the_frontier():
    # the spec's sweep: t=0 costs more than t=0.5 for the same score
    assert frontier_flags([(5 / 7, 0.10), (5 / 7, 0.348 / 7), (4 / 7, 0.004)]) == [
        False,
        True,
        True,
    ]


def test_a_strictly_better_cost_or_score_alone_dominates():
    assert frontier_flags([(0.5, 0.1), (0.5, 0.2)]) == [True, False]
    assert frontier_flags([(0.5, 0.1), (0.6, 0.1)]) == [False, True]


def test_identical_points_do_not_dominate_each_other():
    assert frontier_flags([(0.5, 0.1), (0.5, 0.1), (0.9, 0.5)]) == [True, True, True]


def test_the_report_lists_sweep_points_with_their_flags(outcomes):
    points = [
        OperatingPoint("threshold=0", 5 / 7, 0.10, 0.0),
        OperatingPoint("threshold=0.5", 5 / 7, 0.348 / 7, 0.5),
        OperatingPoint("threshold=1", 4 / 7, 0.004, 1.0),
    ]
    got = evaluate_routing(outcomes, decisions(A_PICKS), POOL_A, operating_points=points)
    assert [(p.t, p.frontier) for p in got.sweep] == [(0.0, False), (0.5, True), (1.0, True)]
    assert set(got.as_json()["sweep"][0]) == {"t", "score", "cost", "frontier"}
    # a point without a threshold (the shipped one) is not a sweep point
    assert evaluate_routing(outcomes, decisions(A_PICKS), POOL_A).sweep == ()


# --- overpay ----------------------------------------------------------------


def test_overpay_a(report_a):
    o = report_a.overpay
    close(o.opportunity_rate, F(6, 7))
    close(o.overpay_rate, F(2, 7))
    close(o.conditional, F(2, 6))
    close(o.overpaid_per_req, 0.016)
    close(o.quality_error_rate, F(1, 7))
    assert (o.n_opportunity, o.n_overpay, o.n_quality_errors) == (6, 2, 1)


def test_overpay_b(report_b):
    o = report_b.overpay
    close(o.opportunity_rate, F(4, 7))
    close(o.overpay_rate, F(1, 7))
    close(o.conditional, F(1, 4))
    close(o.quality_error_rate, F(2, 7))


def test_every_pool_endpoint_failing_is_counted_as_all_fail(report_a, report_b, outcomes):
    # p5 is the only scored prompt all of big, mid and small miss (0/0/0); in pool B too
    assert report_a.overpay.n_all_fail == 1
    assert report_b.overpay.n_all_fail == 1
    # a pass threshold above every score makes every scored prompt an all-fail one
    high = evaluate_routing(outcomes, decisions(A_PICKS), POOL_A, pass_threshold=1.5)
    assert high.overpay.n_all_fail == 7
    assert high.as_json()["overpay"]["n_all_fail"] == 7


def test_a_prompt_at_exactly_the_pass_threshold_is_not_all_fail(report_a):
    s = report_a.scored
    best = s.score.max(axis=1)
    threshold = float(best.max())
    at_threshold = int((best == threshold).sum())
    assert 0 < at_threshold < s.n
    # strictly below the threshold fails; a row whose best score equals it passes
    assert overpay(s, pass_threshold=threshold).n_all_fail == s.n - at_threshold


def test_a_tolerance_widens_the_acceptable_set(report_a):
    # with a tolerance of 1 every endpoint is acceptable everywhere
    o = overpay(report_a.scored, tolerance=1.0)
    assert o.n_quality_errors == 0
    assert o.n_opportunity == 7


def test_the_conditional_overpay_is_null_without_opportunity(outcomes):
    one = OutcomeSet(outcomes.meta, [Prompt("z", cells={"a": Cell(1.0, 0.1), "b": Cell(1.0, 0.1)})])
    got = evaluate_routing(one, {"z": "a"}, ["a", "b"])
    assert got.overpay.conditional is None


# --- the whole report -------------------------------------------------------


def test_the_report_serialises_with_the_documented_keys(report_a, report_b):
    for report in (report_a, report_b):
        blob = json.loads(json.dumps(report.as_json(), allow_nan=False))
        assert list(blob) == [
            "coverage",
            "endpoints",
            "routing",
            "best_single",
            "mix",
            "oracle",
            "cost_saved",
            "overpay",
            "gamma",
            "sweep",
        ]
        assert set(blob["coverage"]) == {"n", "scored", "excluded", "ignored_endpoints"}
        assert [e["id"] for e in blob["endpoints"]] == list(report.scored.pool)
        assert set(blob["routing"]) == {"score", "cost_per_req", "cost_total"}
        assert set(blob["best_single"]) == {"id", "score", "cost_per_req", "cost_total"}
        assert set(blob["mix"]) == {
            "pair",
            "w",
            "score",
            "delta",
            "sd",
            "ci",
            "mix_saving",
            "unmatched",
        }
        assert set(blob["gamma"]) == {"difficulty_ability", "length_cost"}
    assert json.loads(json.dumps(report_b.as_json()))["cost_saved"] == "not_reached"


def test_nothing_in_a_report_is_nan(report_a, report_b):
    def walk(value):
        if isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list | tuple):
            for v in value:
                walk(v)
        elif isinstance(value, float):
            assert math.isfinite(value)

    walk(report_a.as_json())
    walk(report_b.as_json())


def test_a_set_with_no_complete_row_is_refused(outcomes):
    with pytest.raises(ValueError, match="nothing to report"):
        evaluate_routing(outcomes, decisions(["ghost"] * 8), POOL_A)


def test_the_figures_survive_a_write_then_read(tmp_path, outcomes, report_a):
    path = tmp_path / "fixture.jsonl"
    write_outcomes(path, outcomes)
    again = evaluate_routing(read_outcomes(path), decisions(A_PICKS), POOL_A)
    assert again.as_json() == report_a.as_json()
