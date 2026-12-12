"""`score-routers`: fill the outcome set's scores column with the config's routers.

Config A (`mf` over `sw_ranking`) and the eight-prompt set from
`routing_replay_world`, with the `scores` columns stripped. Stub router classes
answer from the table's `mf` and `sw_ranking` columns by prompt text, so a set
that could not be replayed becomes replayable and picks the hand-derived
endpoints (`routing_eval_world.A_PICKS`). The ML-router case builds a tiny BERT
checkpoint on disk and runs the CLI in a subprocess; it needs the `ml` extra.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import routellm.controller
from routellm.evals.outcomes import read_outcomes, write_outcomes
from routellm.evals.routing import main
from routellm.evals.routing_replay import (
    ReplayOptions,
    UnscorableRouter,
    config_from_mapping,
    replay_inputs,
)
from routellm.evals.routing_scores import ScoreError, ScoreOptions, notice, score_routers
from routellm.routers.base import Router
from routellm.tests.routing_eval_world import A_PICKS, decisions
from routellm.tests.routing_replay_world import (
    CONFIG_A,
    ENDPOINTS,
    MF,
    SW,
    make_scored_outcomes,
    write_config,
)

#: Config A plus the embedding endpoint a router that embeds prompts needs.
CONFIG = {
    **CONFIG_A,
    "endpoints": {
        **ENDPOINTS,
        "embedding": {
            "model": "openai/text-embedding-3-small",
            "api_base": "http://emb.invalid/v1",
        },
    },
}
REPO_ROOT = Path(__file__).resolve().parents[2]
BY_TEXT = {f"question {pid}": pid for pid in MF}


class Log:
    """What the stub routers saw, in order."""

    def __init__(self):
        self.events = []


def stubs(log, *, fail=None):
    def make(name, column):
        class Stub(Router):
            requires_embedding = name == "sw_ranking"

            def __init__(self, **_):
                log.events.append(("built", name))

            def calculate_strong_win_rate(self, prompt):
                log.events.append(("scored", name, prompt))
                if fail == name:
                    raise RuntimeError("upstream unreachable")
                return column[BY_TEXT[prompt]]

        Stub.__name__ = f"Stub_{name}"
        return Stub

    return {"mf": make("mf", MF), "sw_ranking": make("sw_ranking", SW)}


@pytest.fixture
def scoreless():
    return make_scored_outcomes(messages=True, scores=())


@pytest.fixture
def config():
    return config_from_mapping(CONFIG)


def test_a_set_with_no_scores_cannot_be_replayed_until_scored(scoreless, config):
    with pytest.raises(UnscorableRouter):
        replay_inputs(config, scoreless, ReplayOptions())


def test_scoring_makes_the_set_replayable_for_the_config(scoreless, config):
    log = Log()
    result = score_routers(config, scoreless, router_classes=stubs(log))
    assert [(c.router, c.scored) for c in result.counts] == [("mf", 8), ("sw_ranking", 8)]
    assert {p.prompt_id: p.scores for p in scoreless.prompts}["p3"] == {
        "mf": 0.8,
        "sw_ranking": 0.1,
    }
    inputs = replay_inputs(config, scoreless, ReplayOptions())
    assert inputs.decisions == decisions(A_PICKS)
    assert inputs.pre_excluded == ()


def test_the_notice_comes_before_any_router_is_built(scoreless, config):
    log = Log()
    score_routers(
        config,
        scoreless,
        router_classes=stubs(log),
        announce=lambda text: log.events.append(("notice", text)),
    )
    assert log.events[0][0] == "notice"
    text = log.events[0][1]
    assert "embedding endpoint 'embedding'" in text and "sw_ranking" in text
    assert "never calls an answer model" in text


def test_notice_names_a_hosted_routers_upstream(config):
    class Hosted(Router):
        requires_upstream = True

        def calculate_strong_win_rate(self, prompt):
            return 0.5

    cfg = config_from_mapping({**CONFIG, "remote": {"upstream": "scorer"}})
    text = notice(cfg, ["remote"], {"remote": Hosted}, 3)
    assert "upstream endpoint 'scorer'" in text and "hosted router 'remote'" in text
    assert "embedding endpoint" not in text


def test_recorded_scores_are_kept_unless_overwrite(config):
    outcomes = make_scored_outcomes(messages=True, scores=("mf",))
    outcomes.prompts[0].scores["mf"] = 0.99
    log = Log()
    result = score_routers(config, outcomes, router_classes=stubs(log))
    assert outcomes.prompts[0].scores["mf"] == 0.99
    assert [c.scored for c in result.counts] == [0, 8]
    assert not any(e[:2] == ("scored", "mf") for e in log.events)
    score_routers(config, outcomes, ScoreOptions(overwrite=True), router_classes=stubs(Log()))
    assert outcomes.prompts[0].scores["mf"] == MF["p1"]


def test_a_prompt_without_text_is_left_unscored_and_counted(scoreless, config):
    scoreless.prompts[2].messages = None
    result = score_routers(config, scoreless, router_classes=stubs(Log()))
    assert scoreless.prompts[2].scores == {}
    assert [(c.scored, c.no_text) for c in result.counts] == [(7, 1), (7, 1)]
    inputs = replay_inputs(config, scoreless, ReplayOptions())
    assert inputs.pre_excluded == ("p3",)


def test_router_selection_limits_the_run(scoreless, config):
    score_routers(config, scoreless, ScoreOptions(routers=("mf",)), router_classes=stubs(Log()))
    assert all(set(p.scores) == {"mf"} for p in scoreless.prompts)
    with pytest.raises(ScoreError, match="not reached from tier 'default': nope"):
        score_routers(
            config, scoreless, ScoreOptions(routers=("nope",)), router_classes=stubs(Log())
        )


def test_a_failing_router_names_itself_and_writes_nothing(scoreless, config):
    with pytest.raises(ScoreError, match="router 'sw_ranking' failed: RuntimeError: upstream"):
        score_routers(config, scoreless, router_classes=stubs(Log(), fail="sw_ranking"))


def test_a_non_finite_score_is_refused(scoreless, config):
    classes = stubs(Log())

    class Nan(classes["mf"]):
        def calculate_strong_win_rate(self, prompt):
            return float("nan")

    with pytest.raises(ScoreError, match="router 'mf' gave prompt 'p1' a non-finite score"):
        score_routers(config, scoreless, router_classes={**classes, "mf": Nan})


# --- the CLI, end to end ------------------------------------------------------------


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROUTELLM_NO_USER_CONFIG", "1")
    write_config(tmp_path / "a.yaml", CONFIG)
    write_outcomes(tmp_path / "o.jsonl", make_scored_outcomes(messages=True, scores=()))
    for name, cls in stubs(Log()).items():
        monkeypatch.setitem(routellm.controller.ROUTER_CLS, name, cls)
    return tmp_path


def test_cli_scores_then_report_replays(work, capsys):
    argv = ["score-routers", "--config", "a.yaml", "--outcomes", "o.jsonl", "--out", "s.jsonl"]
    assert main(argv) == 0
    out = capsys.readouterr()
    assert out.err.startswith("score-routers: scoring up to 8 prompt(s)")
    assert "router mf: scored 8, kept 0 recorded, no text 0" in out.out
    assert "wrote s.jsonl" in out.out
    scored = read_outcomes(work / "s.jsonl")
    assert scored.prompts[3].scores == {"mf": 0.9, "sw_ranking": 0.2}
    # the input is untouched
    assert read_outcomes(work / "o.jsonl").prompts[3].scores == {}

    code = main(["report", "--config", "a.yaml", "--outcomes", "s.jsonl", "--format", "json"])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["coverage"]["scored"] == 7
    assert report["determinism"]["score_source"]["mf"]["prompts"] == 8


def test_cli_report_alone_still_refuses_an_unscored_set(work, capsys):
    assert main(["report", "--config", "a.yaml", "--outcomes", "o.jsonl"]) == 2
    assert "no recorded score for router(s)" in capsys.readouterr().err


def test_cli_errors_are_one_line(work, capsys):
    argv = ["score-routers", "--config", "a.yaml", "--outcomes", "o.jsonl", "--out", "s.jsonl"]
    assert main([*argv, "--router", "nope"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1
    assert main([*argv, "--workers", "0"]) == 2
    assert capsys.readouterr().err == "error: --workers must be 1 or more\n"


def test_cli_with_nothing_to_score_says_nothing_about_the_network(work, capsys):
    write_outcomes(work / "full.jsonl", make_scored_outcomes(messages=True))
    argv = ["score-routers", "--config", "a.yaml", "--outcomes", "full.jsonl", "--out", "s.jsonl"]
    assert main(argv) == 0
    out = capsys.readouterr()
    assert out.err == "" and "scored 0, kept 8 recorded" in out.out


# --- an ML router, for real ---------------------------------------------------------

CHILD = """
import json, sys
from pathlib import Path
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

root = Path(sys.argv[1])
vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "question", "p1", "p2"]
(root / "ckpt").mkdir()
(root / "vocab.txt").write_text("\\n".join(vocab))
BertTokenizerFast(vocab_file=str(root / "vocab.txt")).save_pretrained(root / "ckpt")
cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                 num_attention_heads=2, intermediate_size=16, num_labels=3)
BertForSequenceClassification(cfg).save_pretrained(root / "ckpt")
(root / "c.yaml").write_text(
    "endpoints:\\n  big: {model: gpt-4o}\\n  small: {model: gpt-4o-mini}\\n"
    "tiers:\\n  default: {router: bert, threshold: 0.5, strong: big, weak: small}\\n"
    f"bert: {{checkpoint_path: {str(root / 'ckpt')!r}}}\\n"
)
rows = [{"kind": "meta", "schema": 1}] + [
    {"kind": "prompt", "prompt_id": p, "prompt": f"question {p}",
     "cells": {"big": {"score": 1, "cost_usd": 0.1}, "small": {"score": 0, "cost_usd": 0.01}}}
    for p in ("p1", "p2")
]
(root / "o.jsonl").write_text("".join(json.dumps(r) + "\\n" for r in rows))
from routellm.evals.routing import main
code = main(["score-routers", "--config", str(root / "c.yaml"),
             "--outcomes", str(root / "o.jsonl"), "--out", str(root / "s.jsonl")])
scores = [json.loads(l).get("scores") for l in (root / "s.jsonl").read_text().splitlines()[1:]]
print(json.dumps({"code": code, "scores": scores}))
"""


@pytest.mark.slow
@pytest.mark.needs("ml")
def test_a_real_bert_router_scores_offline(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", CHILD, str(tmp_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": ".",
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "ROUTELLM_NO_USER_CONFIG": "1",
            "HF_HUB_OFFLINE": "1",
        },
    )
    assert result.returncode == 0, result.stderr
    assert "score-routers: scoring up to 2 prompt(s) with router(s) bert" in result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["code"] == 0
    assert [list(s) for s in payload["scores"]] == [["bert"], ["bert"]]
    assert all(0.0 <= s["bert"] <= 1.0 for s in payload["scores"])
