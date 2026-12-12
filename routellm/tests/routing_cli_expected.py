"""Hand-derived figures for the routing CLI tests, from the fixture table.

`EXPECTED_A` and `EXPECTED_B` are what `report --format json` gives for
configs A (two levels) and B (flat) over the eight-prompt outcome set, as
literals worked out by hand (the tier, pick and interval figures from their
formulas on that table). `same` compares a report to one of them.
"""

import math

import pytest

Z = 1.959964


SD_A = 11 / 21 * math.sqrt(10 / 21)
DELTA_A = 11 / 147
HALF_A = Z * SD_A / math.sqrt(7)

EXPECTED_A = {
    "schema": 1,
    "entry_tier": "default",
    "coverage": {
        "n": 8,
        "scored": 7,
        "excluded": {
            "no_router_score": 0,
            "choice_not_in_outcomes": 0,
            "choice_no_cell": 1,
            "incomplete_pool": 0,
        },
        "ignored_endpoints": ["alt"],
    },
    "endpoints": [
        {"id": "big", "score": 5 / 7, "cost_per_req": 0.10, "cost_total": 0.7},
        {"id": "mid", "score": 4 / 7, "cost_per_req": 0.02, "cost_total": 0.14},
        {"id": "small", "score": 4 / 7, "cost_per_req": 0.004, "cost_total": 0.028},
    ],
    "routing": {"score": 5 / 7, "cost_per_req": 0.348 / 7, "cost_total": 0.348},
    "best_single": {"id": "big", "score": 5 / 7, "cost_per_req": 0.10, "cost_total": 0.7},
    "mix": {
        "pair": ["big", "small"],
        "w": 10 / 21,
        "score": 94 / 147,
        "delta": DELTA_A,
        "sd": SD_A,
        "ci": [DELTA_A - HALF_A, DELTA_A + HALF_A],
        "mix_saving": 0.10 - 0.348 / 7,
        "unmatched": None,
    },
    "oracle": {
        "score": 6 / 7,
        "cost_per_req": 0.02,
        "acc_gap": 1 / 7,
        "cost_gap": 0.348 / 7 - 0.02,
        "rel_gap": 1 / 6,
    },
    "cost_saved": {
        "point": "shipped",
        "saved_per_req": 0.10 - 0.348 / 7,
        "saved_total": 0.352,
        "saved_frac": 1 - 0.348 / 0.7,
    },
    "sweep": [],
    "overpay": {
        "overpay_rate": 2 / 7,
        "opportunity_rate": 6 / 7,
        "conditional": 2 / 6,
        "overpaid_per_req": 0.016,
        "quality_error_rate": 1 / 7,
        "n_overpay": 2,
        "n_opportunity": 6,
        "n_quality_errors": 1,
        "n_all_fail": 1,
    },
    "gamma": {
        "difficulty_ability": {
            "gamma": -1 / 9,
            "concordant": 4,
            "discordant": 5,
            "ties": 12,
            "n": 7,
            "ability_source": "measured",
        },
        "length_cost": {
            "gamma": 0.625,
            "concordant": 13,
            "discordant": 3,
            "ties": 5,
            "n": 7,
            "excluded": 0,
        },
    },
    "tiers": [
        {
            "tier": "default",
            "n": 7,
            "strong": "big",
            "strong_share": 3 / 7,
            "leaves": ["big", "mid", "small"],
            "routing": {"score": 5 / 7, "cost_per_req": 0.348 / 7},
            "best_single": {"id": "big", "score": 5 / 7, "cost_per_req": 0.10},
            "oracle": {"score": 6 / 7, "cost_per_req": 0.02},
            "overpay_rate": 2 / 7,
        },
        {
            "tier": "lower",
            "n": 4,
            "strong": "mid",
            "strong_share": 0.5,
            "leaves": ["mid", "small"],
            "routing": {"score": 0.75, "cost_per_req": 0.012},
            "best_single": {"id": "small", "score": 0.5, "cost_per_req": 0.004},
            "oracle": {"score": 0.75, "cost_per_req": 0.008},
            "overpay_rate": 0.25,
        },
    ],
    "picks": [
        {"id": "big", "picks": 3, "share": 3 / 7},
        {"id": "mid", "picks": 2, "share": 2 / 7},
        {"id": "small", "picks": 2, "share": 2 / 7},
    ],
}

SD_B = math.sqrt(278 / 2058)
DELTA_B = -3 / 49
HALF_B = Z * SD_B / math.sqrt(7)

EXPECTED_B = {
    "entry_tier": "default",
    "coverage": {**EXPECTED_A["coverage"], "ignored_endpoints": ["alt", "small"]},
    "endpoints": [
        {"id": "big", "score": 5 / 7, "cost_per_req": 0.10, "cost_total": 0.7},
        {"id": "mid", "score": 4 / 7, "cost_per_req": 0.02, "cost_total": 0.14},
    ],
    "routing": {"score": 4 / 7, "cost_per_req": 0.38 / 7, "cost_total": 0.38},
    "best_single": {"id": "big", "score": 5 / 7, "cost_per_req": 0.10},
    "mix": {
        "pair": ["big", "mid"],
        "w": 3 / 7,
        "score": 31 / 49,
        "delta": DELTA_B,
        "sd": SD_B,
        "ci": [DELTA_B - HALF_B, DELTA_B + HALF_B],
        "mix_saving": 0.02 - 0.38 / 7,
        "unmatched": None,
    },
    "oracle": {
        "score": 6 / 7,
        "cost_per_req": 0.3 / 7,
        "acc_gap": 2 / 7,
        "cost_gap": 0.08 / 7,
        "rel_gap": 1 / 3,
    },
    "cost_saved": "not_reached",
    "overpay": {
        "overpay_rate": 1 / 7,
        "opportunity_rate": 4 / 7,
        "conditional": 1 / 4,
        "overpaid_per_req": 0.08 / 7,
        "quality_error_rate": 2 / 7,
        "n_all_fail": 1,
    },
    "gamma": {"difficulty_ability": {"gamma": 0.0}, "length_cost": {"gamma": 0.5}},
    "tiers": [
        {
            "tier": "default",
            "n": 7,
            "strong_share": 3 / 7,
            "leaves": ["big", "mid"],
            "routing": {"score": 4 / 7, "cost_per_req": 0.38 / 7},
            "best_single": {"id": "big", "score": 5 / 7, "cost_per_req": 0.10},
            "oracle": {"score": 6 / 7, "cost_per_req": 0.3 / 7},
            "overpay_rate": 1 / 7,
        }
    ],
    "picks": [
        {"id": "big", "picks": 3, "share": 3 / 7},
        {"id": "mid", "picks": 4, "share": 4 / 7},
    ],
}


def same(got, want, where="$"):
    """`got` equals `want`: dicts on `want`'s keys only, floats to 1e-9."""
    if isinstance(want, dict):
        assert isinstance(got, dict), where
        for key, value in want.items():
            assert key in got, f"{where}.{key} is missing"
            same(got[key], value, f"{where}.{key}")
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), where
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            same(g, w, f"{where}[{i}]")
    elif isinstance(want, float):
        assert got == pytest.approx(want, abs=1e-9), where
    else:
        assert got == want, where
