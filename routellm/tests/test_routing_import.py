"""The outcome-set importers: trace directories and a local benchmark release.

Traces come from the real trace writer; the release is a synthetic tarball in
the real layout (`routing_import_world`). Expected values are worked out from
the fixture tables in that module.
"""

import hashlib
import json
import shutil

import pytest

from routellm.evals.outcomes import dumps, read_outcomes, write_outcomes
from routellm.evals.routing import main
from routellm.evals.routing_import_bench import import_bench
from routellm.evals.routing_import_traces import import_traces
from routellm.tests import routing_import_world as world
from routellm.tests.routing_replay_world import CONFIG_B, write_config

CREATED = "2026-01-01T00:00:00+00:00"


def h(query):
    return hashlib.sha256(query.encode()).hexdigest()[:16]


def cell(prompt, endpoint):
    c = prompt.cells[endpoint]
    return (c.score, c.cost_usd, c.answer_len)


def by_id(outcomes):
    return {p.prompt_id: p for p in outcomes.prompts}


# --- traces ----------------------------------------------------------------------------


def test_judged_compare_replay(tmp_path):
    outcomes, report = import_traces(world.replay_dir(tmp_path / "t"), created=CREATED)
    meta = outcomes.meta
    assert (meta.source, meta.answer_len_unit, meta.created) == ("traces", "tokens", CREATED)
    c = by_id(outcomes)
    assert list(c) == ["c1", "c2"]
    assert cell(c["c1"], "big") == (0.9, 0.10, 4.0)
    assert cell(c["c1"], "mid") == (0.6, 0.02, 4.0)
    assert cell(c["c1"], "small") == (0.2, 0.004, 4.0)
    assert cell(c["c2"], "big") == (0.8, 0.10, 4.0)
    assert set(c["c2"].cells) == {"big", "mid"}  # the timed-out call has no cell
    assert c["c1"].messages == [{"role": "user", "content": "first question"}]
    assert c["c1"].group is None and c["c1"].scores == {}
    assert (report.prompts, report.cells, report.cells_without_score) == (2, 5, 0)
    assert report.skipped == {"comparison error": 1}


def test_unjudged_compare_replay_keeps_cells_without_a_score(tmp_path):
    outcomes, report = import_traces(world.replay_dir(tmp_path / "t", judged=False))
    c = by_id(outcomes)
    assert cell(c["c1"], "big") == (None, 0.10, 4.0)
    assert not c["c1"].cells["big"].complete
    assert report.cells_without_score == 5 and report.cells_without_cost == 0


def test_no_capture_means_no_messages(tmp_path):
    outcomes, _ = import_traces(world.replay_dir(tmp_path / "t", capture=False))
    assert all(p.messages is None for p in outcomes.prompts)


def test_primary_has_cost_but_no_score_and_shadow_carries_the_router_score(tmp_path):
    outcomes, _ = import_traces(world.shadow_dir(tmp_path / "t"))
    s = by_id(outcomes)
    assert cell(s["s1"], "big") == (None, 0.10, 4.0)  # priced in routellm.cost_usd, never judged
    assert cell(s["s1"], "mid") == (0.5, 0.02, 4.0)
    assert cell(s["s2"], "mid") == (None, 0.03, 4.0)
    assert s["s1"].scores == {"mf": 0.7} and s["s2"].scores == {"mf": 0.3}
    assert s["s1"].group == "code" and s["s2"].group is None
    assert s["s1"].messages is None


def test_a_scores_file_fills_the_missing_scores_and_judge_scores_win(tmp_path):
    directory = world.shadow_dir(tmp_path / "t")
    ids = {k: v["id"] for k, v in world.traces_of(directory).items()}
    rows = [
        {"trace_id": ids[("s1", "big")], "endpoint": "big", "score": 0.95},
        {"trace_id": ids[("s2", "big")], "endpoint": "big", "score": 0.85},
        {"trace_id": ids[("s2", "mid")], "endpoint": "mid", "score": 0.4},
        {"trace_id": ids[("s1", "mid")], "endpoint": "mid", "score": 0.1},  # judged: .5 stays
        {"trace_id": "trace-unknown", "score": None},
    ]
    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    outcomes, report = import_traces(directory, scores_path=path)
    s = by_id(outcomes)
    assert cell(s["s1"], "big")[0] == 0.95
    assert cell(s["s2"], "big")[0] == 0.85
    assert cell(s["s2"], "mid")[0] == 0.4
    assert cell(s["s1"], "mid")[0] == 0.5
    assert report.cells_without_score == 0


def test_the_comparison_score_is_the_fallback_to_the_reward_score(tmp_path):
    directory = world.replay_dir(tmp_path / "t")

    def drop_reward(trace):
        trace["reward"]["score"] = None
        trace["routellm"]["comparison"]["score"] = 0.4

    def disagree(trace):
        trace["routellm"]["comparison"]["score"] = 0.1

    world.rewrite(directory, "c1", "big", disagree)
    world.rewrite(directory, "c1", "mid", drop_reward)
    c = by_id(import_traces(directory)[0])
    assert c["c1"].cells["big"].score == 0.9
    assert c["c1"].cells["mid"].score == 0.4


def test_cached_answers_and_non_comparison_traces_are_left_out(tmp_path):
    directory = world.replay_dir(tmp_path / "t")
    world.rewrite(directory, "c1", "small", lambda t: t["routellm"].update(cached=True))
    qm = world.manager(directory, capture=True)
    qm.record_trace("plain", "big", world.response(), endpoint="big")
    (directory / "junk.json").write_text("not json")
    (directory / "scores.txt").write_text("ignored")
    outcomes, report = import_traces(directory)
    assert "small" not in by_id(outcomes)["c1"].cells
    assert report.skipped == {"comparison error": 1, "cache hit": 1, "no comparison": 1,
                              "unreadable file": 1}  # fmt: skip


def test_two_traces_for_one_endpoint_make_the_cell_missing(tmp_path):
    directory = world.replay_dir(tmp_path / "t")
    original = next(
        p for p in directory.glob("*.json")
        if json.loads(p.read_text())["routellm"]["comparison"]["id"] == "c1"
        and json.loads(p.read_text())["routellm"]["endpoint"] == "big"
    )  # fmt: skip
    shutil.copy(original, directory / "trace-copy.json")
    outcomes, report = import_traces(directory)
    big = by_id(outcomes)["c1"].cells["big"]
    assert (big.score, big.cost_usd) == (None, None)
    assert report.duplicate_cells == 1


def test_answer_length_is_in_characters_when_any_cell_has_no_token_count(tmp_path):
    directory = world.replay_dir(tmp_path / "t")

    def no_usage(trace):
        trace["frontier"]["usage"] = {"prompt_tokens": 0, "completion_tokens": 0}

    world.rewrite(directory, "c1", "big", no_usage)
    outcomes, _ = import_traces(directory)
    assert outcomes.meta.answer_len_unit == "chars"
    assert by_id(outcomes)["c1"].cells["big"].answer_len == len("big says")


def test_a_judge_score_outside_the_range_is_refused_when_written(tmp_path):
    directory = world.replay_dir(tmp_path / "t")
    world.rewrite(directory, "c1", "big", lambda t: t["reward"].update(score=7.0))
    outcomes, _ = import_traces(directory)
    with pytest.raises(ValueError, match="above"):
        dumps(outcomes)


def test_traces_errors(tmp_path):
    with pytest.raises(ValueError, match="not a directory"):
        import_traces(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no comparison traces"):
        import_traces(tmp_path / "empty")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n")
    with pytest.raises(ValueError, match="scores file line 1"):
        import_traces(world.replay_dir(tmp_path / "t"), scores_path=bad)
    bad.write_text('{"score": 1}\n')
    with pytest.raises(ValueError, match="trace_id"):
        import_traces(tmp_path / "t", scores_path=bad)
    with pytest.raises(ValueError, match="cannot read the scores file"):
        import_traces(tmp_path / "t", scores_path=tmp_path / "nope")


def test_imported_shadow_traces_go_through_the_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROUTELLM_NO_USER_CONFIG", "1")
    directory = world.shadow_dir(tmp_path / "t")
    ids = {k: v["id"] for k, v in world.traces_of(directory).items()}
    rows = [
        {"trace_id": ids[("s1", "big")], "score": 0.95},
        {"trace_id": ids[("s2", "big")], "score": 0.85},
        {"trace_id": ids[("s2", "mid")], "score": 0.4},
    ]
    (tmp_path / "scores.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    write_config(tmp_path / "b.yaml", CONFIG_B)
    code = main(["import", "traces", "--traces", "t", "--scores", "scores.jsonl",
                 "--out", "o.jsonl"])  # fmt: skip
    err = capsys.readouterr().err
    assert code == 0 and "wrote 2 prompts to o.jsonl" in err and "prompts: 2, cells: 4" in err
    code = main(["report", "--config", "b.yaml", "--outcomes", "o.jsonl", "--format", "json",
                 "--per-prompt"])  # fmt: skip
    blob = json.loads(capsys.readouterr().out)
    assert code == 0 and blob["outcomes"]["source"] == "traces"
    assert (blob["coverage"]["n"], blob["coverage"]["scored"]) == (2, 2)
    got = {p["id"]: (p["choice"], p["score"], p["cost"]) for p in blob["per_prompt"]}
    assert got == {"s1": ("big", 0.95, 0.10), "s2": ("mid", 0.4, 0.03)}


def test_without_scores_the_shadow_set_reports_nothing_scored(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROUTELLM_NO_USER_CONFIG", "1")
    world.shadow_dir(tmp_path / "t")
    write_config(tmp_path / "b.yaml", CONFIG_B)
    assert main(["import", "traces", "--traces", "t", "--out", "o.jsonl"]) == 0
    capsys.readouterr()
    code = main(["report", "--config", "b.yaml", "--outcomes", "o.jsonl"])
    assert code == 2 and capsys.readouterr().err.startswith("error: ")


# --- benchmark release -----------------------------------------------------------------


@pytest.fixture
def release(tmp_path):
    return world.write_release_tar(tmp_path / "bench-release.tar.gz")


def test_the_release_in_the_real_layout(release):
    outcomes, _ = import_bench(release, created=CREATED)
    assert (outcomes.meta.source, outcomes.meta.answer_len_unit) == ("bench", "tokens")
    c = by_id(outcomes)
    assert list(c) == [
        *(f"alpha/test/{h(q)}" for q in world.ALPHA),
        *(f"alpha/test/{h(q)}" for q in ("x1", "x2", "x3", "x4")),  # only `odd` has these
        *(f"arenahard_coding/-/{h(q)}" for q in ("c1", "c2")),  # no split dir, no split field
        f"beta/v1/{h('qa')}",
        f"beta/v1/{h('qb')}",
        f"beta/v1/{h('qa')}#2",  # a query repeated inside a file
        f"gamma/test/{h('g1')}",  # the two files share no query: kept, one endpoint each
        f"gamma/test/{h('h1')}",
    ]
    q3 = c[f"alpha/test/{h('q3')}"]
    assert q3.group == "alpha"
    assert q3.messages == [{"role": "user", "content": "templated: q3"}]
    assert set(q3.cells) == {"big", "mid", "small", "openrouter"}  # `odd` lacks q3: no cell
    assert set(c[f"alpha/test/{h('x1')}"].cells) == {"odd"}
    assert cell(q3, "big") == (0.0, 0.10, 10.0)  # the newer big file, not the older one
    assert cell(q3, "mid") == (None, 0.02, 10.0)  # a null score is a missing cell
    assert not q3.cells["mid"].complete
    assert cell(c[f"alpha/test/{h('q4')}"], "openrouter") == (0.0, 0.05, 10.0)  # a router run
    assert set(c[f"arenahard_coding/-/{h('c1')}"].cells) == {"big", "mid"}
    dup = c[f"beta/v1/{h('qa')}#2"]
    assert (dup.cells["big"].score, dup.cells["mid"].score) == (1.0, 0.0)


def test_the_release_report_counts_coverage_and_what_was_left_out(release):
    _, report = import_bench(release)
    assert report.files_read == 12 and report.files_used == 11 and report.unreadable == 0
    assert report.prompts == 15 and report.complete_prompts == 0 and report.cells_missing == 1
    # absent: alpha q1-q4 lack `odd` (4), x1-x4 lack four models (16), gamma one each (2)
    assert report.cells_absent == 22
    assert report.duplicate_queries == 1
    assert report.models == {"big": 10, "mid": 10, "small": 4, "openrouter": 4, "odd": 4}
    assert report.datasets == {"alpha": 8, "arenahard_coding": 2, "beta": 3, "gamma": 2}
    assert len(report.older_duplicates) == 1 and "20250101" in report.older_duplicates[0]
    text = "\n".join(report.lines())
    assert "absent cells (file lacks the prompt): 22" in text
    assert "repeated queries (prompts suffixed #n): 1" in text


def test_a_directory_gives_the_same_file_as_the_tarball(tmp_path, release):
    from_dir = world.write_release_dir(tmp_path / "extracted")
    a, _ = import_bench(release, created=CREATED)
    b, _ = import_bench(from_dir, created=CREATED)
    assert dumps(a) == dumps(b)


def test_release_content_beyond_prompts_is_never_copied(release):
    text = dumps(import_bench(release)[0])
    assert "SECRET" not in text and "ground_truth" not in text and "raw_output" not in text


def test_models_and_datasets_select(release):
    outcomes, report = import_bench(release, models="big, mid", datasets="alpha")
    assert len(outcomes.prompts) == 4 and outcomes.endpoints == ("big", "mid")
    assert report.complete_prompts == 3
    assert report.unselected_models == ["odd", "openrouter", "small"]
    # one model at a time: nothing to disagree with, the gamma split is usable
    one, _ = import_bench(release, models="big", datasets="gamma")
    assert [p.prompt_id for p in one.prompts] == [f"gamma/test/{h('g1')}"]
    both, report = import_bench(release, models="big,mid", datasets="gamma")
    assert len(both.prompts) == 2 and report.cells_absent == 2


def test_a_release_with_nothing_selected_is_refused(release, tmp_path):
    with pytest.raises(ValueError, match="no usable results"):
        import_bench(release, models="nobody")
    with pytest.raises(ValueError, match="neither a file nor a directory"):
        import_bench(tmp_path / "missing")
    junk = tmp_path / "junk.tar.gz"
    junk.write_bytes(b"not a tarball")
    with pytest.raises(ValueError, match="cannot read"):
        import_bench(junk)


def test_files_that_are_not_results_are_counted_unreadable(tmp_path):
    files = dict(world.RELEASE)
    files["bench-release/notes.json"] = {"hello": 1}
    files["bench-release/alpha/test/x/no-name.json"] = {"records": [], "dataset_name": "alpha"}
    _, report = import_bench(world.write_release_tar(tmp_path / "r.tgz", files))
    assert report.unreadable == 2


def test_a_score_outside_the_range_names_the_file(tmp_path):
    files = {
        "r/a/test/m/a-test-m-20250101_000000.json": world.result(
            "m", "a", "test", world.rows(["q"], [3], 0.1)
        )
    }
    with pytest.raises(ValueError, match=r"a-test-m-20250101_000000\.json: score 3\.0"):
        import_bench(world.write_release_dir(tmp_path / "x", files))


def test_a_subset_or_reordered_file_joins_by_query_and_leaves_absent_cells(tmp_path):
    queries = {"x": ["q1", "q2"], "y": ["q1", "q2"], "z": ["q2"], "w": ["q2", "q1"]}
    files = {
        f"r/a/test/{m}/a-test-{m}-20250101_000000.json": world.result(
            m, "a", "test", world.rows(q, [1] * len(q), 0.1)
        )
        for m, q in queries.items()
    }
    outcomes, report = import_bench(world.write_release_tar(tmp_path / "r.tgz", files))
    c = by_id(outcomes)
    assert outcomes.endpoints == ("w", "x", "y", "z")
    assert set(c[f"a/test/{h('q2')}"].cells) == {"w", "x", "y", "z"}
    assert set(c[f"a/test/{h('q1')}"].cells) == {"w", "x", "y"}  # z lacks q1
    assert report.cells_absent == 1 and report.complete_prompts == 1


def test_imported_bench_goes_through_the_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROUTELLM_NO_USER_CONFIG", "1")
    world.write_release_tar(tmp_path / "r.tar.gz")
    write_config(tmp_path / "b.yaml", CONFIG_B)
    code = main(["import", "bench", "--path", "r.tar.gz", "--datasets", "alpha",
                 "--models", "big,mid", "--out", "o.jsonl"])  # fmt: skip
    err = capsys.readouterr().err
    assert code == 0 and "wrote 4 prompts to o.jsonl" in err
    # the release has no router scores; add the one the config's router reads
    outcomes = read_outcomes(tmp_path / "o.jsonl")
    for p in outcomes.prompts:
        p.scores = {"mf": 0.4}  # below 0.5: the weak endpoint, `mid`
    write_outcomes(tmp_path / "o.jsonl", outcomes)
    code = main(["report", "--config", "b.yaml", "--outcomes", "o.jsonl", "--format", "json"])
    blob = json.loads(capsys.readouterr().out)
    assert code == 0 and blob["outcomes"]["source"] == "bench"
    assert (blob["coverage"]["n"], blob["coverage"]["scored"]) == (4, 3)
    assert blob["coverage"]["excluded"]["choice_no_cell"] == 1  # q3: mid's null score


def test_import_errors_are_one_line_exit_2(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["import", "bench", "--path", "missing", "--out", "o.jsonl"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1
