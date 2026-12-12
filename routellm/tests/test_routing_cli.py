"""`python -m routellm.evals.routing report`, end to end through `main(argv)`.

The fixture configs A (two levels) and B (flat) and the eight-prompt outcome
set are written to a temp dir. Expected values are literals worked out from the
fixture table (`routing_eval_world`, `routing_replay_world`), never taken from
the code under test. Config discovery is pinned to the temp dir, so no config of
the machine running the tests is merged in.
"""

import hashlib
import itertools
import json

import pytest
import yaml

from routellm.evals.outcomes import Cell, Meta, OutcomeSet, Prompt, write_outcomes
from routellm.evals.routing import main
from routellm.tests.routing_cli_expected import EXPECTED_A, EXPECTED_B, same
from routellm.tests.routing_replay_world import (
    CONFIG_A,
    CONFIG_B,
    ENDPOINTS,
    make_scored_outcomes,
    with_lower_router,
    write_config,
)


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROUTELLM_NO_USER_CONFIG", "1")
    write_config(tmp_path / "a.yaml", CONFIG_A)
    write_config(tmp_path / "b.yaml", CONFIG_B)
    write_outcomes(tmp_path / "o.jsonl", make_scored_outcomes())
    return tmp_path


@pytest.fixture
def run(capsys):
    def go(*argv):
        code = main(["report", *argv])
        out = capsys.readouterr()
        return code, out.out, out.err

    return go


def report(run, config="a.yaml", *flags):
    code, out, err = run("--config", config, "--outcomes", "o.jsonl", "--format", "json", *flags)
    assert (code, err) == (0, "")
    return json.loads(out)


def one_error(err):
    assert err.startswith("error: ") and err.count("\n") == 1 and err.count("error:") == 1, err


# --- the figures, hand-derived from the fixture table (routing_cli_expected) ---------


def test_json_for_config_a_is_the_hand_derived_table(work, run):
    blob = report(run)
    same(blob, EXPECTED_A)
    digest = hashlib.sha256((work / "o.jsonl").read_bytes()).hexdigest()
    assert blob["outcomes"] == {"path": "o.jsonl", "sha256": digest, "source": "fixture"}
    assert blob["config"]["path"] == "a.yaml"
    assert len(blob["config"]["sha256"]) == 64
    assert blob["config"]["sources"] == ["a.yaml"]  # the layer files, as the loader names them
    assert blob["determinism"]["config_sha256"] == blob["config"]["sha256"]
    assert blob["determinism"]["outcomes_sha256"] == digest
    assert blob["determinism"]["seed"] == 0
    assert set(blob["determinism"]["score_source"]) == {"mf", "sw_ranking"}


def test_json_for_config_b_is_the_hand_derived_table(work, run):
    same(report(run, "b.yaml"), EXPECTED_B)


def test_the_sweep_row_and_its_frontier_flags(work, run):
    blob = report(run, "a.yaml", "--sweep", "0,0.5,1")
    same(
        blob["sweep"],
        [
            {"t": 0.0, "score": 5 / 7, "cost": 0.10, "frontier": False},
            {"t": 0.5, "score": 5 / 7, "cost": 0.348 / 7, "frontier": True},
            {"t": 1.0, "score": 4 / 7, "cost": 0.004, "frontier": True},
        ],
    )
    same(blob["cost_saved"], EXPECTED_A["cost_saved"])


def test_the_top_level_keys(work, run):
    blob = report(run)
    assert sorted(blob) == sorted(
        [
            "schema",
            "config",
            "entry_tier",
            "outcomes",
            "determinism",
            "coverage",
            "endpoints",
            "routing",
            "best_single",
            "mix",
            "oracle",
            "cost_saved",
            "sweep",
            "overpay",
            "gamma",
            "tiers",
            "picks",
            "groups",
        ]
    )
    assert "per_prompt" not in blob and "generated_at" not in blob


def test_a_flat_config_prints_one_tier(work, run):
    assert [t["tier"] for t in report(run, "b.yaml")["tiers"]] == ["default"]


# --- the text report --------------------------------------------------------------

SNAPSHOT_A = """\
routing report  config=a.yaml  tier=default  outcomes=o.jsonl (source=fixture)
rows: 8  scored: 7  excluded: 1 (choice has no cell: 1)  ignored endpoints: alt
determinism: seed=0 scores=recorded:mf,sw_ranking  frozen: sidecar=-  not replayed: -
endpoint   score   $/req     total$
big        0.7143  0.100000  0.700000
mid        0.5714  0.020000  0.140000
small      0.5714  0.004000  0.028000
routing    0.7143  0.049714  0.348000
best single:        big  0.7143 @ $0.100000/req
cost-matched mix:   big/small w=0.4762  score 0.6395  Delta +0.0748 [-0.1929, +0.3426]
                    mix needs $0.100000 for score 0.7143; routing saves $0.050286/req
oracle:             0.8571 @ $0.020000/req   gap 0.1429 score, +$0.029714/req
cost saved at best-single score: $0.050286/req (50.29%)  [point: shipped]
overpay 0.2857  opportunity 0.8571  cond 0.3333  overpaid $0.016000/req  quality errors 0.1429
gamma(difficulty, chosen ability) -0.1111   gamma(answer length, chosen cost) +0.6250
all-fail prompts: 1
picks: big 3 (0.4286)  mid 2 (0.2857)  small 2 (0.2857)
tier default  n 7  strong(big) 0.4286  routing 0.7143 @ $0.049714/req  best single big 0.7143 @ $0.100000/req  oracle 0.8571 @ $0.020000/req  overpay 0.2857
tier lower  n 4  strong(mid) 0.5000  routing 0.7500 @ $0.012000/req  best single small 0.5000 @ $0.004000/req  oracle 0.7500 @ $0.008000/req  overpay 0.2500
group g1  n 3  routing 1.0000 @ $0.041333/req  best single big 1.0000 @ $0.100000/req  oracle 1.0000 @ $0.041333/req
group g2  n 4  routing 0.5000 @ $0.056000/req  best single small 0.7500 @ $0.004000/req  oracle 0.7500 @ $0.004000/req
group best single (in-sample):  0.8571 @ $0.045143/req  Delta +0.1429 [-0.1371, +0.4229] vs big  saves $0.054857/req
group best single (cross-fit):  0.7143 @ $0.022286/req  Delta +0.0000 [-0.4277, +0.4277] vs big  saves $0.077714/req
group cross-fit vs mix:  big/small w=0.1905  Delta +0.1156 [-0.1252, +0.3565]
verdict: per-group quality pays: the cross-fitted line ties best single on score at lower dollars
ability: measured
caveat: in-sample on the scored set; the mix pair and weight are fitted on it
"""


def test_the_text_report_for_config_a_is_the_snapshot(work, run):
    code, out, err = run("--config", "a.yaml", "--outcomes", "o.jsonl")
    assert (code, err) == (0, "")
    assert out == SNAPSHOT_A


def test_the_text_report_names_what_was_not_replayed(work, run):
    write_config(work / "c.yaml", {**CONFIG_B, "cache": {"enabled": True}})
    _, out, _ = run("--config", "c.yaml", "--outcomes", "o.jsonl")
    assert "NOT REPLAYED: cache" in out
    assert "not replayed: cache" in out.splitlines()[2]


def test_the_sweep_is_printed_in_the_text_report(work, run):
    _, out, _ = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--sweep", "0,0.5,1")
    assert "  t=0  0.7143 @ $0.100000/req  dominated\n" in out
    assert "  t=0.5  0.7143 @ $0.049714/req  frontier\n" in out
    assert "  t=1  0.5714 @ $0.004000/req  frontier\n" in out


# --- determinism ------------------------------------------------------------------


def test_two_runs_give_byte_identical_json(work, run):
    flags = (
        "--config",
        "a.yaml",
        "--outcomes",
        "o.jsonl",
        "--format",
        "json",
        "--sweep",
        "0,0.5,1",
    )
    first = run(*flags, "--per-prompt", "--seed", "3")
    second = run(*flags, "--per-prompt", "--seed", "3")
    assert first[0] == second[0] == 0
    assert first[1] == second[1]
    assert first[1].endswith("\n")
    assert json.loads(first[1])["determinism"]["seed"] == 3


def test_json_is_sorted_with_no_nan_and_floats_by_repr(work, run):
    _, out, _ = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--format", "json")
    assert out == json.dumps(json.loads(out), sort_keys=True, allow_nan=False, indent=2) + "\n"
    assert "NaN" not in out and "Infinity" not in out
    assert repr(5 / 7) in out


def test_out_writes_the_same_json_to_a_file(work, run):
    code, out, err = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--out", "r.json")
    assert (code, err) == (0, "")
    assert out == SNAPSHOT_A  # stdout still follows --format
    code, json_out, _ = run(
        "--config", "a.yaml", "--outcomes", "o.jsonl", "--format", "json", "--out", "r2.json"
    )
    assert (work / "r.json").read_text() == (work / "r2.json").read_text() == json_out
    same(json.loads((work / "r.json").read_text()), EXPECTED_A)


def test_stamp_adds_a_timestamp_and_nothing_else_does(work, run):
    plain = report(run)
    stamped = report(run, "a.yaml", "--stamp")
    assert "generated_at" in stamped
    del stamped["generated_at"]
    assert stamped == plain


def test_resolved_config_values_are_never_printed(work, run, monkeypatch):
    secret = "not-a-real-credential-value"
    monkeypatch.setenv("ROUTELLM_TEST_SECRET", secret)
    endpoints = {
        **ENDPOINTS,
        "big": {"model": "gpt-4o", "api_base": "http://${ROUTELLM_TEST_SECRET}"},
    }
    write_config(work / "s.yaml", {**CONFIG_B, "endpoints": endpoints})
    for flags in ((), ("--format", "json"), ("--out", "s.json")):
        code, out, err = run("--config", "s.yaml", "--outcomes", "o.jsonl", *flags)
        assert code == 0
        assert secret not in out + err
    assert secret not in (work / "s.json").read_text()


def test_a_config_error_does_not_echo_the_value_it_rejected(work, run):
    secret = "not-a-real-credential-value"
    endpoints = {**ENDPOINTS, "big": {"model": "gpt-4o", "api_key": secret}}
    write_config(work / "s.yaml", {**CONFIG_B, "endpoints": endpoints})
    code, out, err = run("--config", "s.yaml", "--outcomes", "o.jsonl")
    assert (code, out) == (2, "")
    one_error(err)
    assert "api_key" in err and secret not in err


# --- per prompt -------------------------------------------------------------------


def test_per_prompt_lists_id_choice_path_score_cost(work, run):
    rows = report(run, "a.yaml", "--per-prompt")["per_prompt"]
    assert [r["id"] for r in rows] == ["p1", "p2", "p3", "p4", "p5", "p6", "p7"]  # the scored set
    assert [r["choice"] for r in rows] == ["small", "mid", "big", "big", "mid", "small", "big"]
    assert [r["score"] for r in rows] == [1, 1, 1, 1, 0, 1, 0]
    assert [r["cost"] for r in rows] == [0.004, 0.02, 0.1, 0.1, 0.02, 0.004, 0.1]
    assert [e["tier"] for e in rows[0]["path"]] == ["default", "lower"]
    assert [e["picked"] for e in rows[0]["path"]] == ["lower", "small"]
    assert set(rows[0]) == {"id", "choice", "path", "score", "cost"}


def test_per_prompt_is_also_in_the_text_report(work, run):
    _, out, _ = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--per-prompt")
    assert "p3" in out and "default->big" in out


# --- options ----------------------------------------------------------------------


def test_pool_all_adds_the_ignored_endpoint(work, run):
    blob = report(run, "a.yaml", "--pool", "all")
    assert [e["id"] for e in blob["endpoints"]] == ["alt", "big", "mid", "small"]
    assert blob["coverage"]["ignored_endpoints"] == []
    assert [e["id"] for e in report(run, "a.yaml")["endpoints"]] == ["big", "mid", "small"]


def _gamma_by_hand(ability):
    picks = ["small", "mid", "big", "big", "mid", "small", "big"]
    scores = {
        "big": [1, 1, 1, 1, 0, 1, 0],
        "mid": [1, 1, 0, 1, 0, 0, 1],
        "small": [1, 0, 0, 1, 0, 1, 1],
    }
    hard = [sum(scores[e][i] < 0.5 for e in scores) for i in range(7)]
    chosen = [ability[p] for p in picks]
    conc = disc = 0
    for i, j in itertools.combinations(range(7), 2):
        product = (hard[i] - hard[j]) * (chosen[i] - chosen[j])
        conc += product > 0
        disc += product < 0
    return (conc - disc) / (conc + disc)


def test_ability_from_a_file(work, run):
    ability = {"big": 3.0, "mid": 2.0, "small": 1.0}
    (work / "ability.yaml").write_text(yaml.safe_dump(ability))
    got = report(run, "a.yaml", "--ability", "ability.yaml")["gamma"]["difficulty_ability"]
    assert got["gamma"] == pytest.approx(_gamma_by_hand(ability), abs=1e-9)
    assert got["ability_source"] == "file"
    assert got["gamma"] != pytest.approx(-1 / 9)


def test_ability_from_the_configured_quality(work, run):
    quality = {"big": 90, "mid": 60, "small": 30}
    endpoints = {
        k: {**v, "quality": quality[k]} if k in quality else v for k, v in ENDPOINTS.items()
    }
    write_config(work / "q.yaml", {**CONFIG_A, "endpoints": endpoints})
    got = report(run, "q.yaml", "--ability", "config")["gamma"]["difficulty_ability"]
    assert got["gamma"] == pytest.approx(_gamma_by_hand(quality), abs=1e-9)
    assert got["ability_source"] == "config"


def test_ability_config_needs_every_pool_endpoint_to_have_a_quality(work, run):
    code, out, err = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--ability", "config")
    assert (code, out) == (2, "")
    one_error(err)
    assert "quality" in err


def test_a_forced_mix_pair(work, run):
    blob = report(run, "a.yaml", "--mix-pair", "big,mid")
    assert blob["mix"]["pair"] == ["big", "mid"]
    assert blob["mix"]["w"] == pytest.approx((0.348 / 7 - 0.02) / 0.08, abs=1e-9)


def test_tolerance_and_pass_threshold_reach_the_figures(work, run):
    assert report(run, "a.yaml", "--tolerance", "1")["overpay"]["n_quality_errors"] == 0
    assert report(run, "a.yaml", "--pass-threshold", "1.5")["overpay"]["n_all_fail"] == 7


def test_acc_tol_lets_a_cheaper_point_count_as_reaching_the_best_single(work, run):
    plain = report(run, "a.yaml", "--sweep", "1")["cost_saved"]
    loose = report(run, "a.yaml", "--sweep", "1", "--acc-tol", "0.2")["cost_saved"]
    assert plain["point"] == "shipped"
    assert loose["point"] == "threshold=1"


# --- exit codes: 0 and 2 ----------------------------------------------------------


@pytest.mark.parametrize("config", ["a.yaml", "b.yaml"])
def test_a_report_exits_0(work, run, config):
    code, out, err = run("--config", config, "--outcomes", "o.jsonl")
    assert (code, err) == (0, "")
    assert out.startswith("routing report  ")


def test_a_missing_config_exits_2_with_one_error_line(work, run):
    code, out, err = run("--config", "nope.yaml", "--outcomes", "o.jsonl")
    assert (code, out) == (2, "")
    one_error(err)
    assert "nope.yaml" in err


def test_a_missing_outcome_file_exits_2(work, run):
    code, out, err = run("--config", "a.yaml", "--outcomes", "nope.jsonl")
    assert (code, out) == (2, "")
    one_error(err)
    assert "nope.jsonl" in err


def test_a_malformed_outcome_set_exits_2_naming_the_line(work, run):
    lines = (work / "o.jsonl").read_text().splitlines()
    lines[2] = '{"prompt_id": "p2", oops'
    (work / "bad.jsonl").write_text("\n".join(lines) + "\n")
    code, out, err = run("--config", "a.yaml", "--outcomes", "bad.jsonl")
    assert (code, out) == (2, "")
    one_error(err)
    assert "line 3" in err


def test_a_config_that_is_not_yaml_exits_2(work, run):
    (work / "bad.yaml").write_text("endpoints: [unclosed\n")
    code, _, err = run("--config", "bad.yaml", "--outcomes", "o.jsonl")
    assert code == 2
    one_error(err)


def test_an_unknown_entry_tier_exits_2(work, run):
    code, _, err = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--tier", "nowhere")
    assert code == 2
    one_error(err)
    assert "nowhere" in err


@pytest.mark.parametrize("sweep", ["a,b", "0,2", ""])
def test_a_bad_sweep_exits_2(work, run, sweep):
    code, _, err = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--sweep", sweep)
    assert code == 2
    one_error(err)


def test_an_unscorable_router_exits_2_and_names_it(work, run):
    write_config(work / "r.yaml", with_lower_router(CONFIG_A, "random"))
    code, out, err = run("--config", "r.yaml", "--outcomes", "o.jsonl")
    assert (code, out) == (2, "")
    one_error(err)
    assert "random" in err and "lower" in err


def test_allow_partial_reports_the_unscorable_prompts_as_counted(work, run):
    write_config(work / "r.yaml", with_lower_router(CONFIG_A, "random"))
    blob = report(run, "r.yaml", "--allow-partial")
    assert blob["coverage"]["scored"] == 3  # p3, p4, p7 never reach `lower`
    assert blob["coverage"]["excluded"]["no_router_score"] == 5
    assert [t["tier"] for t in blob["tiers"]] == ["default"]


def test_strict_exits_2_when_any_prompt_is_excluded(work, run):
    code, out, err = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--strict")
    assert (code, out) == (2, "")
    one_error(err)
    assert "strict" in err and "choice_no_cell" in err


def test_strict_passes_when_nothing_is_excluded(work, run):
    outcomes = make_scored_outcomes()
    outcomes.prompts = outcomes.prompts[:7]
    write_outcomes(work / "full.jsonl", outcomes)
    code, _, err = run("--config", "a.yaml", "--outcomes", "full.jsonl", "--strict")
    assert (code, err) == (0, "")


def test_an_empty_scored_set_exits_2(work, run):
    outcomes = make_scored_outcomes()
    outcomes.prompts = [p for p in outcomes.prompts if p.prompt_id == "p8"]
    write_outcomes(work / "p8.jsonl", outcomes)
    code, out, err = run("--config", "a.yaml", "--outcomes", "p8.jsonl")
    assert (code, out) == (2, "")
    one_error(err)


@pytest.mark.parametrize("pair", ["big,ghost", "big", "big,big", "big,mid,small"])
def test_a_mix_pair_naming_an_unknown_endpoint_exits_2(work, run, pair):
    code, out, err = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--mix-pair", pair)
    assert (code, out) == (2, "")
    one_error(err)


def test_an_ability_file_that_misses_a_chosen_endpoint_exits_2(work, run):
    (work / "ability.yaml").write_text(yaml.safe_dump({"big": 1.0}))
    code, _, err = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--ability", "ability.yaml")
    assert code == 2
    one_error(err)


def test_a_missing_ability_file_exits_2(work, run):
    code, _, err = run("--config", "a.yaml", "--outcomes", "o.jsonl", "--ability", "nope.yaml")
    assert code == 2
    one_error(err)


# --- exit code 1: the gate --------------------------------------------------------


@pytest.mark.parametrize("config", ["a.yaml", "b.yaml"])
def test_the_gate_passes_on_both_fixture_configs(work, run, config):
    code, out, err = run("--config", config, "--outcomes", "o.jsonl", "--gate", "beats-mix")
    assert (code, err) == (0, "")
    assert out.startswith("routing report  ")


def _worse_than_its_mix(path):
    """Four prompts where the router sends each to the endpoint that fails it.

    Its cost is the midpoint of big and small, so the matched mix is half and
    half and scores 0.5 on every prompt; the routing scores 0 on every one.
    """
    prompts = []
    for pid, big, small, mf in (
        ("a", 0, 1, 0.9),
        ("b", 0, 1, 0.9),
        ("c", 1, 0, 0.1),
        ("d", 1, 0, 0.1),
    ):
        cells = {"big": Cell(float(big), 0.10), "small": Cell(float(small), 0.004)}
        prompts.append(Prompt(pid, cells=cells, scores={"mf": mf}))
    write_outcomes(path, OutcomeSet(Meta(source="constructed"), prompts))
    config = {
        "endpoints": {"big": {"model": "gpt-4o"}, "small": {"model": "ollama_chat/qwen3:8b"}},
        "tiers": {"default": {"router": "mf", "threshold": 0.5, "strong": "big", "weak": "small"}},
    }
    return write_config(path.with_suffix(".yaml"), config)


def test_the_gate_exits_1_when_the_interval_lies_below_zero(work, run):
    config = _worse_than_its_mix(work / "worse.jsonl")
    base = ("--config", str(config), "--outcomes", "worse.jsonl")
    code, out, err = run(*base, "--format", "json")
    assert (code, err) == (0, "")  # without the gate it is a report
    ci = json.loads(out)["mix"]["ci"]
    assert ci[1] < 0
    code, out, err = run(*base, "--gate", "beats-mix")
    assert code == 1
    assert out.startswith("routing report  ")  # the report is still printed
    one_error(err)
    assert "beats-mix" in err


def test_the_gate_cannot_pass_without_a_mix_interval(work, run):
    config = {**CONFIG_B, "tiers": {"default": {**CONFIG_B["tiers"]["default"], "weak": "big"}}}
    write_config(work / "one.yaml", config)
    code, out, err = run("--config", "one.yaml", "--outcomes", "o.jsonl", "--gate", "beats-mix")
    assert (code, out) == (2, "")
    one_error(err)
    assert "unmatched" in err


def test_the_module_has_one_subcommand(capsys):
    with pytest.raises(SystemExit) as raised:
        main(["score"])
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
