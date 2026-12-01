"""Eval CLI: recall per class, confusion table, latency, floor exit code."""

import asyncio
import json

import pytest

from routellm.decision.eval import NO_HIT, main, run_eval
from routellm.tests.decision_fakes import FakeTransport, answer, make_classifier


def labelled(tmp_path, rows):
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(path)


def by_text(table):
    """A transport answering from the request text; unknown text -> general."""

    def reply(messages):
        text = messages[-1]["content"]
        for needle, cls in table.items():
            if needle in text:
                return answer(cls, "chat")
        return answer("general", "chat")

    return FakeTransport(reply)


ROWS = [
    {"text": "alpha one", "data_class": "private"},
    {"text": "alpha two", "data_class": "private"},
    {"text": "beta three", "data_class": "private"},  # model misses this one
    {"text": "plain talk", "data_class": "general"},
]


def test_recall_precision_and_confusion(tmp_path):
    clf, _ = make_classifier(by_text({"alpha": "private"}))
    report = asyncio.run(run_eval(clf, ROWS))
    private = report["per_class"]["private"]
    assert private["support"] == 3
    assert abs(private["recall"] - 2 / 3) < 1e-9
    assert private["precision"] == 1.0
    assert report["confusion"]["private"] == {"private": 2, "general": 1}
    assert {"p50", "p90", "p99", "max"} <= set(report["latency_ms"])


def test_cli_prints_recall_and_fails_under_floor(tmp_path, capsys):
    clf, _ = make_classifier(by_text({"alpha": "private"}))
    code = main(["--data", labelled(tmp_path, ROWS), "--min-recall", "private=0.9"], clf)
    out = capsys.readouterr()
    assert code == 1
    assert "private" in out.out and "0.667" in out.out
    assert "recall for 'private'" in out.err


def test_cli_passes_at_or_above_floor(tmp_path, capsys):
    clf, _ = make_classifier(by_text({"alpha": "private", "beta": "private"}))
    assert main(["--data", labelled(tmp_path, ROWS), "--min-recall", "private=1.0"], clf) == 0


def test_floor_from_config(tmp_path):
    clf, _ = make_classifier(by_text({"alpha": "private"}), eval_min_recall={"private": 0.9})
    assert main(["--data", labelled(tmp_path, ROWS)], clf) == 1


def test_failures_count_as_most_restrictive(tmp_path):
    clf, _ = make_classifier(FakeTransport(ConnectionError("down")))
    report = asyncio.run(run_eval(clf, ROWS))
    assert report["errors"] == 4
    assert report["per_class"]["private"]["recall"] == 1.0
    assert report["per_class"]["general"]["recall"] == 0.0


def test_bad_data_file_exits_2(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"text": "x"}\n')
    clf, _ = make_classifier()
    assert main(["--data", str(bad)], clf) == 2
    assert "data_class" in capsys.readouterr().err


def test_floor_on_class_with_no_rows_fails(tmp_path):
    clf, _ = make_classifier(by_text({}))
    rows = [{"text": "x", "data_class": "general"}]
    assert main(["--data", labelled(tmp_path, rows), "--min-recall", "private=0.5"], clf) == 1


class _Marker:
    """A recognizer raising `private` on the word `alpha`."""

    blocking = False

    def recognize(self, text, language=None):
        from routellm.decision.recognizers import Match

        return Match("marker", "private", {}) if "alpha" in text else None


def test_recognizers_only_never_calls_the_model_and_counts_misses_as_no_hit():
    transport = by_text({"alpha": "private", "beta": "private"})
    clf, _ = make_classifier(transport, [_Marker()])
    report = asyncio.run(run_eval(clf, ROWS, use_model=False))
    assert transport.calls == []
    assert report["errors"] == 0
    assert abs(report["per_class"]["private"]["recall"] - 2 / 3) < 1e-9
    assert report["per_class"]["private"]["precision"] == 1.0
    assert report["confusion"]["private"] == {"private": 2, NO_HIT: 1}
    assert report["confusion"]["general"] == {NO_HIT: 1}


def test_cli_recognizers_only_runs_with_no_model_bound(tmp_path, capsys):
    from routellm.decision import DecisionClassifier
    from routellm.tests.decision_fakes import make_config

    clf = DecisionClassifier(make_config(), [_Marker()])  # no provider, no transport
    argv = ["--data", labelled(tmp_path, ROWS), "--recognizers-only", "--min-recall", "private=0.6"]
    assert main(argv, clf) == 0
    assert NO_HIT in capsys.readouterr().out


def test_model_only_and_recognizers_only_exclude_each_other(tmp_path, capsys):
    clf, _ = make_classifier()
    with pytest.raises(SystemExit) as info:
        main(["--data", labelled(tmp_path, ROWS), "--model-only", "--recognizers-only"], clf)
    assert info.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


# -- a configured class with no labelled rows -----------------------------------------
# The fake config has `general`, `internal`, `private`; ROWS label no `internal`.


def _confusion_lines(out):
    lines = out.splitlines()
    return lines[lines.index("confusion (expected -> predicted):") + 1 :]


@pytest.mark.parametrize("only", [[], ["--recognizers-only"]])
def test_a_class_with_no_rows_has_no_confusion_row_and_is_named_under_it(tmp_path, capsys, only):
    clf, _ = make_classifier(by_text({"alpha": "private"}), [_Marker()])
    assert main(["--data", labelled(tmp_path, ROWS), *only], clf) == 0
    out = capsys.readouterr().out
    assert not any(line.strip() == "internal:" for line in out.splitlines())
    confusion = _confusion_lines(out)
    assert not any(line.lstrip().startswith("internal:") for line in confusion)
    assert "no rows (recall not applicable): internal" in confusion
    # The per-class row keeps its zero support; recall and precision read `-`.
    assert ["internal", "0", "-", "-"] in [line.split() for line in out.splitlines()]


@pytest.mark.parametrize("only", [[], ["--recognizers-only"]])
def test_the_json_report_names_classes_with_no_rows_and_stays_valid(tmp_path, capsys, only):
    clf, _ = make_classifier(by_text({"alpha": "private"}), [_Marker()])
    assert main(["--data", labelled(tmp_path, ROWS), "--json", *only], clf) == 0
    out = capsys.readouterr().out
    report = json.loads(out, parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))
    assert "internal" not in report["confusion"]
    assert report["no_rows"] == ["internal"]
    assert report["per_class"]["internal"] == {"support": 0, "recall": None, "precision": None}


def test_a_class_with_no_rows_but_predictions_has_precision_zero_and_no_recall():
    clf, _ = make_classifier(by_text({"alpha": "private", "beta": "internal"}))
    report = asyncio.run(run_eval(clf, ROWS))
    assert report["per_class"]["internal"] == {"support": 0, "recall": None, "precision": 0.0}
    assert report["confusion"]["private"] == {"private": 2, "internal": 1}
    assert "internal" not in report["confusion"] and report["no_rows"] == ["internal"]


def test_every_class_with_rows_leaves_no_rows_empty_and_prints_no_note(tmp_path, capsys):
    clf, _ = make_classifier(by_text({"alpha": "private", "beta": "internal"}))
    rows = [*ROWS, {"text": "beta four", "data_class": "internal"}]
    assert main(["--data", labelled(tmp_path, rows)], clf) == 0
    assert "no rows" not in capsys.readouterr().out
    assert asyncio.run(run_eval(clf, rows))["no_rows"] == []
