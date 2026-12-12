"""GSM8K scoring: the test split's labels and the answer extraction.

Both live here, importable without running anything, so a reply scored
through this module is scored exactly as the per-model correctness
columns in `gsm8k_responses.csv` were. `generate_responses.py`, which
wrote those columns, takes its extraction from here too.

The extraction is adapted from SGLang:
https://github.com/sgl-project/sglang/blob/main/benchmark/gsm8k/bench_sglang.py
"""

import ast
import json
import os
import re

#: What `get_answer_value` returns for text that holds no number.
INVALID = -9999999

#: The bundled GSM8K test split: one `{"question", "answer"}` per line.
TEST_SPLIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test.jsonl")


def read_jsonl(filename: str):
    """Read a JSONL file."""
    rets = []
    with open(filename) as fin:
        for line in fin:
            if line.startswith("#"):
                continue
            rets.append(json.loads(line))
    return rets


def get_answer_value(answer_str):
    """Return the last whole number in `answer_str`, or `INVALID`.

    Thousands separators are dropped first. A sign is not read: `-10`
    yields 10, for a label and for a reply alike, so the two still
    compare equal.
    """
    answer_str = answer_str.replace(",", "")
    numbers = re.findall(r"\d+", answer_str)
    if len(numbers) < 1:
        return INVALID
    try:
        return ast.literal_eval(numbers[-1])
    except SyntaxError:
        return INVALID


def load_labels(filename: str = TEST_SPLIT) -> dict[str, int]:
    """Return each test question's label, keyed by the question text.

    The label is `get_answer_value` of the reference answer, which is
    how `generate_responses.py` builds the labels it scores against.

    Parameters
    ----------
    filename : str, optional
        A GSM8K split in JSONL form. Defaults to the bundled test split.

    Returns
    -------
    dict[str, int]
        Question text to the number a correct reply must end on.
    """
    return {line["question"]: get_answer_value(line["answer"]) for line in read_jsonl(filename)}
