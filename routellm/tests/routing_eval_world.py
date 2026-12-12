"""The routing-figure fixture: eight prompts, three priced endpoints, one missing cell.

Endpoints big/mid/small, plus an `alt` column nobody routes to, and one
missing cell (p8, `mid`). Two routings are written out by hand as
decision vectors: A (all three endpoints in the pool) and B (big and mid
only). Expected values in the tests are worked out from this table.
"""

import pytest

from routellm.evals.outcomes import Cell, Meta, OutcomeSet, Prompt

PRICE = {"big": 0.10, "mid": 0.02, "small": 0.004, "alt": 0.001}

# id: (big, mid, small, answer_len); mid None = missing cell
TABLE = {
    "p1": (1, 1, 1, 20),
    "p2": (1, 1, 0, 60),
    "p3": (1, 0, 0, 200),
    "p4": (1, 1, 1, 30),
    "p5": (0, 0, 0, 100),
    "p6": (1, 0, 1, 40),
    "p7": (0, 1, 1, 150),
    "p8": (1, None, 0, 90),
}
A_PICKS = ["small", "mid", "big", "big", "mid", "small", "big", "mid"]
B_PICKS = ["mid", "mid", "big", "big", "mid", "mid", "big", "mid"]
POOL_A = ("big", "mid", "small")
POOL_B = ("big", "mid")


def make_outcomes() -> OutcomeSet:
    prompts = []
    for pid, (big, mid, small, length) in TABLE.items():
        scores = {"big": big, "mid": mid, "small": small, "alt": 0}
        cells = {
            e: Cell(float(s), PRICE[e], float(length)) for e, s in scores.items() if s is not None
        }
        prompts.append(Prompt(pid, group="g1" if pid in ("p1", "p2", "p3") else "g2", cells=cells))
    return OutcomeSet(Meta(source="fixture", answer_len_unit="tokens"), prompts)


def decisions(picks):
    return dict(zip(TABLE, picks, strict=True))


def close(got, want):
    assert got == pytest.approx(float(want), abs=1e-9)
