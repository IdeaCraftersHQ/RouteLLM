"""The group block of the routing report, on the shared fixture.

Groups g1 = {p1, p2, p3}, g2 = {p4..p7} on the scored set (p8 has no `mid` cell).
Every expected value is worked out by hand from the fixture table or by a plain
loop over it below, never read from the code under test. Folds are the index in
the scored set modulo 2: {p1, p3, p5, p7} and {p2, p4, p6}.
"""

import json
import math

import pytest

from routellm.evals.outcomes import Cell, OutcomeSet, Prompt, write_outcomes
from routellm.evals.routing import main
from routellm.evals.routing_groups import (
    GroupLine,
    decide,
    group_figures,
    group_labels,
    read_groups,
)
from routellm.evals.routing_mix import Mix, Z
from routellm.evals.routing_render import group_lines
from routellm.evals.routing_report import EndpointStat, evaluate_routing
from routellm.tests.routing_eval_world import (
    A_PICKS,
    B_PICKS,
    POOL_A,
    POOL_B,
    TABLE,
    close,
    decisions,
    make_outcomes,
)
from routellm.tests.routing_replay_world import CONFIG_A, make_scored_outcomes, write_config

PRICE = {"big": 0.10, "mid": 0.02, "small": 0.004}


def figures(outcomes, picks, pool, labels=None):
    s = evaluate_routing(outcomes, decisions(picks), pool).scored
    return group_figures(s, labels or group_labels(outcomes))


@pytest.fixture(scope="module")
def groups_a():
    return figures(make_outcomes(), A_PICKS, POOL_A)


# --- per group: n, routing, best single, oracle -------------------------------------


def test_g1_row(groups_a):
    row = groups_a.rows[0]
    assert (row.group, row.n) == ("g1", 3)
    # routing picks small, mid, big: scores 1, 1, 1
    close(row.routing.score, 1.0)
    close(row.routing.cost_per_req, (0.004 + 0.02 + 0.10) / 3)
    # big 1.0, mid 2/3, small 1/3
    assert row.best_single.id == "big"
    close(row.best_single.score, 1.0)
    close(row.best_single.cost_per_req, 0.10)
    # oracle: cheapest endpoint scoring 1 per prompt: small, mid, big
    close(row.oracle.score, 1.0)
    close(row.oracle.cost_per_req, (0.004 + 0.02 + 0.10) / 3)


def test_g2_row(groups_a):
    row = groups_a.rows[1]
    assert (row.group, row.n) == ("g2", 4)
    # routing picks big, mid, small, big on p4..p7: scores 1, 0, 1, 0
    close(row.routing.score, 0.5)
    close(row.routing.cost_per_req, (0.10 + 0.02 + 0.004 + 0.10) / 4)
    # big 2/4, mid 2/4, small 3/4
    assert row.best_single.id == "small"
    close(row.best_single.score, 0.75)
    close(row.best_single.cost_per_req, 0.004)
    # oracle: small on every prompt (p5 all zero, cheapest wins; p7 mid/small tie)
    close(row.oracle.score, 0.75)
    close(row.oracle.cost_per_req, 0.004)
    close(row.oracle.acc_gap, 0.25)


# --- group best single, in-sample and cross-fitted -----------------------------------


def test_in_sample_group_best_single(groups_a):
    got = groups_a.in_sample
    assert got.picks == {"g1": "big", "g2": "small"}
    close(got.score, 6 / 7)
    close(got.cost_per_req, 0.316 / 7)
    # against big (1,1,1,1,0,1,0): the group line scores 1,1,1,1,0,1,1; only p7 differs
    close(got.delta, 1 / 7)
    close(got.sd, math.sqrt((1 / 7) * (6 / 7)) * math.sqrt(7 / 6))
    half = Z * got.sd / math.sqrt(7)
    close(got.ci[0], 1 / 7 - half)
    close(got.ci[1], 1 / 7 + half)
    close(got.saved_per_req, 0.10 - 0.316 / 7)


def test_cross_fitted_group_best_single(groups_a):
    got = groups_a.cross_fitted
    close(got.score, 5 / 7)
    close(got.cost_per_req, 0.156 / 7)
    # d_p = 0, 0, -1, 0, 0, 0, 1 against big
    close(got.delta, 0.0)
    close(got.sd, math.sqrt(2 / 6))
    close(got.ci[0], -Z * math.sqrt(2 / 6) / math.sqrt(7))
    close(got.ci[1], Z * math.sqrt(2 / 6) / math.sqrt(7))
    close(got.saved_per_req, 0.10 - 0.156 / 7)
    assert got.picks is None  # picks differ by fold: see `fold_picks`


def test_cross_fit_picks_per_fold_are_the_hand_derived_ones(groups_a):
    # prompts of fold 0 {p1, p3, p5, p7} are scored with picks trained on {p2, p4, p6}: g1 mid
    # (big/mid tie, cheaper), g2 small (big/small tie); fold 1 with picks trained on fold 0:
    # g1 big, g2 small (mid/small tie, cheaper wins)
    assert groups_a.fold_picks == [{"g1": "mid", "g2": "small"}, {"g1": "big", "g2": "small"}]


def test_verdict_pays_by_tie_on_score_at_lower_dollars(groups_a):
    assert groups_a.verdict.pays
    assert groups_a.verdict.reason == "ties_at_lower_cost"


def brute_cross_fit(outcomes, pool, labels):
    """A plain-loop 2-fold cross-fit over S (p8 excluded), as the spec words it."""
    ids = [p for p in TABLE if TABLE[p][1] is not None]
    cell = {p: dict(zip(("big", "mid", "small"), TABLE[p][:3], strict=True)) for p in ids}
    got = {}
    for i, p in enumerate(ids):
        train = [q for j, q in enumerate(ids) if j % 2 != i % 2 and labels[q] == labels[p]]

        def key(e, train=train):
            return (-sum(cell[q][e] for q in train) / len(train), PRICE[e], e)

        got[p] = min(pool, key=key)
    score = sum(cell[p][got[p]] for p in ids) / len(ids)
    cost = sum(PRICE[got[p]] for p in ids) / len(ids)
    return score, cost


def test_pool_b_cross_fit_matches_a_plain_loop_and_does_not_pay():
    outcomes = make_outcomes()
    labels = group_labels(outcomes)
    got = figures(outcomes, B_PICKS, POOL_B).cross_fitted
    score, cost = brute_cross_fit(outcomes, POOL_B, labels)
    close(got.score, score)
    close(got.score, 3 / 7)  # p1, p2, p4 right; p3, p5, p6, p7 wrong
    close(got.cost_per_req, cost)
    close(got.delta, 3 / 7 - 5 / 7)
    verdict = figures(outcomes, B_PICKS, POOL_B).verdict
    assert not verdict.pays and verdict.reason == "no_gain"


def test_a_cross_fitted_gain_with_an_interval_above_zero_pays():
    # blocks of X, X, Y, Y so each fold holds 3 of each group. On X only `big` passes,
    # on Y only `small` does: the global best single (small, 6/12, cheaper on the tie)
    # is beaten on every X prompt by the cross-fitted line (big on X, small on Y).
    prompts = []
    for i in range(12):
        x = i % 4 < 2
        scores = {"big": 1.0, "mid": 0.0, "small": 0.0} if x else {"big": 0.0, "mid": 0.0}
        scores.setdefault("small", 1.0)
        prompts.append(Prompt(f"q{i}", group="X" if x else "Y", cells=_cells(**scores)))
    s = evaluate_routing(
        OutcomeSet(make_outcomes().meta, prompts),
        {p.prompt_id: "small" for p in prompts},
        POOL_A,
    ).scored
    got = group_figures(s, {p.prompt_id: p.group for p in prompts})
    close(got.cross_fitted.score, 1.0)
    close(got.cross_fitted.delta, 0.5)
    sd = math.sqrt(3 / 11)  # six differences of 1, six of 0
    close(got.cross_fitted.sd, sd)
    close(got.cross_fitted.ci[0], 0.5 - Z * sd / math.sqrt(12))
    assert got.cross_fitted.ci[0] > 0
    # cost-matched mix at the line's $0.052: big/small w=1/2 scores 0.5 on every prompt
    assert got.mix.pair == ("big", "small")
    close(got.mix.delta, 0.5)
    assert got.mix.ci[0] > 0
    assert got.verdict.pays and got.verdict.reason == "beats_best_single_and_mix"
    assert got.verdict.beats_mix is True


def _cells(**scores):
    return {e: Cell(float(s), PRICE[e], 10.0) for e, s in scores.items()}


def _line(delta, lo, cost=0.01):
    return GroupLine(0.8, cost, cost * 10, delta, 0.1, (lo, delta + 0.1), 0.1 - cost)


def _mix(lo):
    ci = None if lo is None else (lo, lo + 0.2)
    return Mix(("big", "small"), 0.5, 0.5, 0.1, 0.1, ci, None, None if ci else "equal costs")


BEST = EndpointStat(0.7, 0.1, 1.0, id="big")


def test_beating_best_single_without_beating_the_mix_does_not_pay():
    got = decide(_line(0.2, 0.05), BEST, _mix(-0.01))
    assert (got.pays, got.reason, got.beats_mix) == (False, "beats_best_single_not_mix", False)


def test_beating_best_single_with_no_mix_interval_does_not_pay():
    got = decide(_line(0.2, 0.05), BEST, _mix(None))
    assert (got.pays, got.reason, got.beats_mix) == (False, "beats_best_single_not_mix", None)


def test_the_tie_clause_needs_no_mix_test():
    got = decide(_line(0.0, -0.1), BEST, _mix(-0.5))
    assert (got.pays, got.reason) == (True, "ties_at_lower_cost")


# --- edges ---------------------------------------------------------------------------


def test_no_labels_means_no_group_block():
    outcomes = make_outcomes()
    for p in outcomes.prompts:
        p.group = None
    s = evaluate_routing(outcomes, decisions(A_PICKS), POOL_A).scored
    assert group_figures(s, group_labels(outcomes)) is None


def test_ungrouped_prompts_form_their_own_group():
    outcomes = make_outcomes()
    labels = group_labels(outcomes)
    labels["p1"] = None
    got = figures(outcomes, A_PICKS, POOL_A, labels)
    assert [r.group for r in got.rows] == ["(none)", "g1", "g2"]
    assert [r.n for r in got.rows] == [1, 2, 4]


def test_a_group_absent_from_the_training_fold_uses_the_best_single_of_that_fold():
    outcomes = make_outcomes()
    labels = group_labels(outcomes)
    labels["p3"] = "solo"  # solo is on fold 0 only; fold 1 has no data for it
    got = figures(outcomes, A_PICKS, POOL_A, labels)
    # scored on fold 0 (p1, p3, p5, p7) with picks trained on fold 1 = {p2, p4, p6}: p3's
    # group is unseen there, so it gets the best single of that training fold:
    # big 1,1,1 / mid 1,0,... p2 1/1/0, p4 1/1/1, p6 1/0/1 -> big 3/3
    assert got.fold_picks[0]["solo"] == "big"


def test_one_scored_prompt_has_no_interval_and_a_fallback_fold():
    outcomes = make_outcomes()
    only = OutcomeSet(outcomes.meta, [outcomes.prompts[0]])
    s = evaluate_routing(only, {"p1": "small"}, POOL_A).scored
    got = group_figures(s, {"p1": "g1"})
    assert got.cross_fitted.ci is None and got.cross_fitted.sd is None
    # nothing to train on: the fallback is the best single of S itself, `small` (all tie, cheapest)
    close(got.cross_fitted.score, 1.0)
    close(got.cross_fitted.cost_per_req, 0.004)
    assert not got.verdict.pays and got.verdict.reason == "no_gain"


def test_the_result_is_deterministic(groups_a):
    again = figures(make_outcomes(), A_PICKS, POOL_A)
    assert json.dumps(again.as_json()) == json.dumps(groups_a.as_json())


def test_json_shape(groups_a):
    blob = groups_a.as_json()
    assert sorted(blob) == [
        "best_single",
        "cross_fitted",
        "folds",
        "group_best_single",
        "rows",
        "verdict",
    ]
    assert blob["folds"] == 2 and blob["best_single"] == "big"
    assert [r["group"] for r in blob["rows"]] == ["g1", "g2"]
    assert sorted(blob["rows"][0]) == ["best_single", "group", "n", "oracle", "routing"]
    assert blob["group_best_single"]["picks"] == {"g1": "big", "g2": "small"}
    assert blob["cross_fitted"]["fold_picks"][0] == {"g1": "mid", "g2": "small"}
    assert blob["verdict"] == {
        "pays": True,
        "reason": "ties_at_lower_cost",
        "beats_mix": False,
    }
    # mix at $0.156/7 is big/small, w = 4/21; per-prompt d (in 21sts) = 0, 17, -4, 0, 0, 0, 4
    assert blob["cross_fitted"]["mix"]["pair"] == ["big", "small"]
    close(blob["cross_fitted"]["mix"]["w"], 4 / 21)
    close(blob["cross_fitted"]["mix"]["delta"], 17 / 147)
    assert blob["cross_fitted"]["mix"]["ci"][0] < 0
    json.dumps(blob, allow_nan=False)


# --- the label sources -----------------------------------------------------------------


def test_group_labels_follow_the_set_and_a_file_overrides_them(tmp_path):
    outcomes = make_outcomes()
    assert group_labels(outcomes)["p4"] == "g2"
    path = tmp_path / "g.tsv"
    path.write_text("p4\tg1\np5\tother\n", encoding="utf-8")
    labels = group_labels(outcomes, read_groups(path))
    assert (labels["p4"], labels["p5"], labels["p1"]) == ("g1", "other", "g1")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("p1\n", "line 1"),
        ("p1\tg1\np1\tg2\n", "duplicate"),
        ("p1\t\n", "line 1"),
        ("\tg1\n", "line 1"),
    ],
)
def test_a_bad_groups_file_is_refused(tmp_path, text, message):
    path = tmp_path / "g.tsv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_groups(path)


def test_a_group_for_an_unknown_prompt_is_refused():
    with pytest.raises(ValueError, match="nope"):
        group_labels(make_outcomes(), {"nope": "g1"})


# --- end to end ------------------------------------------------------------------------


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROUTELLM_NO_USER_CONFIG", "1")
    write_config(tmp_path / "a.yaml", CONFIG_A)
    write_outcomes(tmp_path / "o.jsonl", make_scored_outcomes())
    return tmp_path


def run(capsys, *argv):
    code = main(["report", "--config", "a.yaml", "--outcomes", "o.jsonl", *argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_json_carries_the_group_block(work, capsys):
    code, out, err = run(capsys, "--format", "json")
    assert (code, err) == (0, "")
    blob = json.loads(out)["groups"]
    assert [r["group"] for r in blob["rows"]] == ["g1", "g2"]
    close(blob["group_best_single"]["score"], 6 / 7)
    close(blob["cross_fitted"]["score"], 5 / 7)
    close(blob["cross_fitted"]["delta"], 0.0)
    close(blob["cross_fitted"]["ci"][1], Z * math.sqrt(2 / 6) / math.sqrt(7))
    assert blob["verdict"]["pays"] is True


def test_a_set_without_groups_prints_no_group_block(work, capsys):
    outcomes = make_scored_outcomes()
    for p in outcomes.prompts:
        p.group = None
    write_outcomes(work / "plain.jsonl", outcomes)
    code, out, _ = run(capsys, "--outcomes", "plain.jsonl", "--format", "json")
    assert code == 0 and "groups" not in json.loads(out)
    code, text, _ = run(capsys, "--outcomes", "plain.jsonl")
    assert code == 0 and "group" not in text.replace("group-", "")


def test_the_groups_flag_overrides_the_set(work, capsys):
    outcomes = make_scored_outcomes()
    for p in outcomes.prompts:
        p.group = None
    write_outcomes(work / "plain.jsonl", outcomes)
    (work / "g.tsv").write_text(
        "".join(f"{p}\t{'g1' if p in ('p1', 'p2', 'p3') else 'g2'}\n" for p in TABLE),
        encoding="utf-8",
    )
    code, out, _ = run(capsys, "--outcomes", "plain.jsonl", "--groups", "g.tsv", "--format", "json")
    assert code == 0
    close(json.loads(out)["groups"]["cross_fitted"]["score"], 5 / 7)


def test_a_bad_groups_file_is_exit_2_with_one_error_line(work, capsys):
    (work / "g.tsv").write_text("nope\tg1\n", encoding="utf-8")
    code, out, err = run(capsys, "--groups", "g.tsv")
    assert code == 2 and out == ""
    assert err.startswith("error: ") and err.count("\n") == 1


def test_the_text_block(groups_a):
    assert "\n".join(group_lines({"groups": groups_a.as_json()})) + "\n" == TEXT_BLOCK


TEXT_BLOCK = """\
group g1  n 3  routing 1.0000 @ $0.041333/req  best single big 1.0000 @ $0.100000/req  oracle 1.0000 @ $0.041333/req
group g2  n 4  routing 0.5000 @ $0.056000/req  best single small 0.7500 @ $0.004000/req  oracle 0.7500 @ $0.004000/req
group best single (in-sample):  0.8571 @ $0.045143/req  Delta +0.1429 [-0.1371, +0.4229] vs big  saves $0.054857/req
group best single (cross-fit):  0.7143 @ $0.022286/req  Delta +0.0000 [-0.4277, +0.4277] vs big  saves $0.077714/req
group cross-fit vs mix:  big/small w=0.1905  Delta +0.1156 [-0.1252, +0.3565]
verdict: per-group quality pays: the cross-fitted line ties best single on score at lower dollars
"""
