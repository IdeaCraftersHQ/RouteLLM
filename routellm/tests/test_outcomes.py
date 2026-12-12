"""Tests for the matched-outcome file format: what loads, what is refused, what round trips."""

import json

import pytest

from routellm.evals.outcomes import (
    Cell,
    Meta,
    OutcomeError,
    OutcomeSet,
    Prompt,
    dumps,
    parse_outcomes,
    read_outcomes,
    write_outcomes,
)

META = {"kind": "meta", "schema": 1, "source": "bench", "score_range": [0, 1]}


def _prompt(prompt_id="p1", **extra):
    record = {"kind": "prompt", "prompt_id": prompt_id, "cells": {}}
    record.update(extra)
    return record


def _text(*records):
    return "\n".join(r if isinstance(r, str) else json.dumps(r) for r in records) + "\n"


def _load(*records):
    return parse_outcomes(_text(META, *records))


def test_a_minimal_file_loads():
    got = _load(
        _prompt(
            messages=[{"role": "user", "content": "hi"}],
            group="g1",
            scores={"mf": 0.25},
            cells={"big": {"score": 1.0, "cost_usd": 0.1, "answer_len": 20}},
        )
    )
    (prompt,) = got.prompts
    assert got.meta.source == "bench"
    assert prompt.group == "g1"
    assert prompt.scores == {"mf": 0.25}
    assert prompt.cells["big"] == Cell(score=1.0, cost_usd=0.1, answer_len=20.0)
    assert got.endpoints == ("big",)


def test_a_prompt_string_is_one_user_message():
    (prompt,) = _load(_prompt(prompt="what is 2+2")).prompts
    assert prompt.messages == [{"role": "user", "content": "what is 2+2"}]


def test_messages_and_text_are_optional():
    (prompt,) = _load(_prompt()).prompts
    assert prompt.messages is None


@pytest.mark.parametrize(
    "cell",
    [
        {"cost_usd": 0.1},
        {"score": None, "cost_usd": 0.1},
        {"score": 1.0},
        {"score": 1.0, "cost_usd": None},
        None,
    ],
)
def test_a_cell_without_score_or_cost_is_missing_not_an_error(cell):
    (prompt,) = _load(_prompt(cells={"big": cell})).prompts
    assert not prompt.cells["big"].complete


def test_a_free_endpoint_with_zero_cost_is_complete():
    (prompt,) = _load(_prompt(cells={"local": {"score": 0.5, "cost_usd": 0}})).prompts
    assert prompt.cells["local"].complete


def test_endpoints_outside_a_pool_are_kept_and_listed_as_ignored():
    got = _load(
        _prompt(cells={"big": {"score": 1, "cost_usd": 1}, "alt": {"score": 0, "cost_usd": 0}})
    )
    assert got.endpoints == ("alt", "big")
    assert got.ignored_endpoints(["big", "mid"]) == ("alt",)
    assert got.ignored_endpoints(["alt", "big"]) == ()


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([_prompt("p1"), _prompt("p1")], "duplicate prompt_id 'p1'"),
        ([_prompt("")], "prompt_id"),
        ([_prompt(cells={"big": {"score": 1.5, "cost_usd": 1}})], "above 1.0"),
        ([_prompt(cells={"big": {"score": -0.1, "cost_usd": 1}})], "below 0.0"),
        ([_prompt(cells={"big": {"score": 1, "cost_usd": -0.01}})], "cost_usd"),
        ([_prompt(cells={"big": {"score": 1, "cost_usd": 1, "answer_len": -1}})], "answer_len"),
        ([_prompt(cells={"big": {"score": "1", "cost_usd": 1}})], "must be a number"),
        ([_prompt(cells={"big": {"score": True, "cost_usd": 1}})], "must be a number"),
        ([_prompt(cells={"big": 3})], "must be an object or null"),
        ([_prompt(scores={"mf": "high"})], "must be a number"),
        ([_prompt(messages=[], prompt="x")], "not both"),
        ([{"kind": "other", "prompt_id": "p"}], "expected a prompt record"),
    ],
)
def test_the_loader_refuses_a_bad_prompt_line(records, message):
    with pytest.raises(OutcomeError, match=message) as err:
        _load(*records)
    assert "line " in str(err.value)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_non_finite_numbers_are_refused(literal):
    line = (
        f'{{"kind":"prompt","prompt_id":"p","cells":{{"big":{{"score":{literal},"cost_usd":1}}}}}}'
    )
    with pytest.raises(OutcomeError, match=r"line 2: .*(non-finite|not finite)"):
        parse_outcomes(_text(META, line))


@pytest.mark.parametrize("schema", [2, 0, "1", True, None])
def test_an_unknown_schema_is_refused(schema):
    with pytest.raises(OutcomeError, match="unknown schema"):
        parse_outcomes(_text({**META, "schema": schema}, _prompt()))


def test_a_missing_schema_is_refused():
    meta = {k: v for k, v in META.items() if k != "schema"}
    with pytest.raises(OutcomeError, match="unknown schema None"):
        parse_outcomes(_text(meta, _prompt()))


def test_the_first_line_must_be_the_meta_record():
    with pytest.raises(OutcomeError, match="first line must be the meta record"):
        parse_outcomes(_text(_prompt()))


@pytest.mark.parametrize("text", ["", "\n\n  \n"])
def test_an_empty_file_is_refused(text):
    with pytest.raises(OutcomeError, match="empty"):
        parse_outcomes(text)


def test_a_file_with_no_prompt_is_refused():
    with pytest.raises(OutcomeError, match="no prompt"):
        parse_outcomes(_text(META))


def test_invalid_json_names_its_line():
    with pytest.raises(OutcomeError, match="line 2: not valid JSON"):
        parse_outcomes(_text(META, "{nope"))


def test_a_score_range_other_than_zero_one_is_honoured():
    meta = {**META, "score_range": [0, 100]}
    got = parse_outcomes(_text(meta, _prompt(cells={"big": {"score": 80, "cost_usd": 1}})))
    assert got.prompts[0].cells["big"].score == 80
    with pytest.raises(OutcomeError, match="above 100"):
        parse_outcomes(_text(meta, _prompt(cells={"big": {"score": 101, "cost_usd": 1}})))


def test_an_unreadable_path_is_an_outcome_error(tmp_path):
    with pytest.raises(OutcomeError, match="cannot read"):
        read_outcomes(tmp_path / "absent.jsonl")


def _sample() -> OutcomeSet:
    return OutcomeSet(
        meta=Meta(source="bench", answer_len_unit="tokens", created="2026-01-01T00:00:00Z"),
        prompts=[
            Prompt(
                "p1",
                messages=[{"role": "user", "content": "héllo"}],
                group="g1",
                scores={"mf": 0.5},
                cells={
                    "big": Cell(1.0, 0.1, 20.0),
                    "mid": Cell(None, None, None),
                    "small": Cell(0.0, 0.0),
                },
            ),
            Prompt("p2"),
        ],
    )


def test_write_then_read_gives_the_same_set(tmp_path):
    path = tmp_path / "o.jsonl"
    write_outcomes(path, _sample())
    assert read_outcomes(path) == _sample()


def test_the_file_is_a_meta_line_then_one_line_per_prompt():
    lines = dumps(_sample()).splitlines()
    assert [json.loads(line)["kind"] for line in lines] == ["meta", "prompt", "prompt"]


def test_the_writer_refuses_what_the_reader_would_refuse():
    bad = _sample()
    bad.prompts.append(Prompt("p1"))
    with pytest.raises(OutcomeError, match="duplicate"):
        dumps(bad)
    nan = _sample()
    nan.prompts[0].cells["big"] = Cell(float("nan"), 0.1)
    with pytest.raises(OutcomeError, match="non-finite"):
        dumps(nan)
