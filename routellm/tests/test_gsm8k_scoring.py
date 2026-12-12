"""Tests for GSM8K scoring: the labels and the answer extraction.

The endpoint-quality harness scores a fresh endpoint with these, and the
per-model correctness columns bundled with the benchmark were produced
by the same extraction against the same labels. Rescoring the bundled
responses must therefore give the bundled columns back; if it stops
doing so, a number the harness writes no longer means what the
benchmark's own numbers mean.
"""

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

RESPONSES = REPO_ROOT / "routellm" / "evals" / "gsm8k" / "gsm8k_responses.csv"

BUNDLED_MODELS = ["mistralai/Mixtral-8x7B-Instruct-v0.1", "gpt-4-1106-preview"]


def _responses() -> pd.DataFrame:
    # An empty reply must stay an empty string, not become NaN.
    return pd.read_csv(RESPONSES, keep_default_na=False)


@pytest.mark.parametrize(
    ("reply", "value"),
    [
        ("She makes 9 * 2 = $18 every day.", 18),
        ("First 3 apples, then 4 more.\n#### 7", 7),
        ("#### 1,234", 1234),
    ],
)
def test_the_answer_is_the_last_number_in_the_reply(reply, value):
    from routellm.evals.gsm8k import scoring

    assert scoring.get_answer_value(reply) == value


def test_a_reply_without_a_number_has_no_answer():
    from routellm.evals.gsm8k import scoring

    assert scoring.get_answer_value("I cannot tell.") == scoring.INVALID


def test_every_bundled_prompt_has_a_label():
    from routellm.evals.gsm8k import scoring

    labels = scoring.load_labels()

    assert [prompt for prompt in _responses()["prompt"] if prompt not in labels] == []
    assert scoring.INVALID not in labels.values()


@pytest.mark.parametrize("model", BUNDLED_MODELS)
def test_rescoring_the_bundled_replies_gives_the_bundled_column_back(model):
    from routellm.evals.gsm8k import scoring

    labels = scoring.load_labels()
    frame = _responses()

    rescored = [
        scoring.get_answer_value(reply) == labels[prompt]
        for prompt, reply in zip(frame["prompt"], frame[f"{model}_response"], strict=True)
    ]

    assert rescored == frame[model].tolist()
