"""The two output forms of a routing report: deterministic JSON and the text layout.

Both are pure functions of the report dict `routellm.evals.routing` builds,
so what is printed is what is in the JSON. JSON has sorted keys, floats by
`repr`, `null` for a figure that does not exist and never NaN. Money is
dollars per request, six decimals; scores and shares four.
"""

import json
import math
from typing import Any

import numpy as np

__all__ = ["dump_json", "group_lines", "render_text"]

REASON_LABELS = {
    "no_router_score": "no router score",
    "choice_not_in_outcomes": "choice not in outcomes",
    "choice_no_cell": "choice has no cell",
    "incomplete_pool": "incomplete pool",
}
LABEL_WIDTH = 20


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, bool | int | str):
        return value
    return str(value)


def dump_json(report: dict[str, Any]) -> str:
    """The report as JSON text: sorted keys, two-space indent, one trailing newline."""
    return json.dumps(_plain(report), sort_keys=True, allow_nan=False, indent=2) + "\n"


def _num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def _signed(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.4f}"


def _usd(x: float) -> str:
    return f"${x:.6f}"


def _row(label: str, text: str) -> str:
    return label.ljust(LABEL_WIDTH) + text


def _path(path: list[dict[str, Any]]) -> str:
    return " > ".join(f"{e['tier']}->{e['picked']}" for e in path)


def _header(r: dict[str, Any]) -> list[str]:
    cov, det = r["coverage"], r["determinism"]
    excluded = {k: v for k, v in cov["excluded"].items() if v}
    detail = ", ".join(f"{REASON_LABELS.get(k, k)}: {v}" for k, v in excluded.items())
    stamp = f"  at={r['generated_at']}" if "generated_at" in r else ""
    sidecar = (det.get("quality_sidecar") or {}).get("path", "-")
    unreplayed = ", ".join(x.removeprefix("NOT REPLAYED: ") for x in det["not_replayed"]) or "-"
    scores = ",".join(sorted(det["score_source"])) or "-"
    return [
        f"routing report  config={r['config']['path'] or '-'}  tier={r['entry_tier']}  "
        f"outcomes={r['outcomes']['path']} (source={r['outcomes']['source'] or '-'}){stamp}",
        f"rows: {cov['n']}  scored: {cov['scored']}  excluded: {sum(excluded.values())}"
        + (f" ({detail})" if detail else "")
        + f"  ignored endpoints: {', '.join(cov['ignored_endpoints']) or '-'}",
        f"determinism: seed={det['seed']} scores=recorded:{scores}  "
        f"frozen: sidecar={sidecar}  not replayed: {unreplayed}",
    ]


def _table(r: dict[str, Any]) -> list[str]:
    rows = [*r["endpoints"], {"id": "routing", **r["routing"]}]
    width = max(10, *(len(row["id"]) for row in rows))
    lines = [f"{'endpoint'.ljust(width)} {'score':<7} {'$/req':<9} total$"]
    for row in rows:
        lines.append(
            f"{row['id'].ljust(width)} {_num(row['score']):<7} "
            f"{row['cost_per_req']:<9.6f} {row['cost_total']:.6f}"
        )
    return lines


def _mix(r: dict[str, Any]) -> list[str]:
    mix, routing = r["mix"], r["routing"]
    label = "cost-matched mix:"
    if mix["unmatched"]:
        return [_row(label, f"n/a (unmatched: {mix['unmatched']})")]
    ci = mix["ci"]
    interval = f"[{_signed(ci[0])}, {_signed(ci[1])}]" if ci else "[n/a]"
    lines = [
        _row(
            label,
            f"{mix['pair'][0]}/{mix['pair'][1]} w={mix['w']:.4f}  score {_num(mix['score'])}  "
            f"Delta {_signed(mix['delta'])} {interval}",
        )
    ]
    saving, target = mix["mix_saving"], _num(routing["score"])
    if saving is None:
        lines.append(_row("", f"mix cannot reach score {target} on this pair"))
    else:
        needs = _usd(routing["cost_per_req"] + saving)
        verdict = (
            f"routing saves {_usd(saving)}/req"
            if saving >= 0
            else f"routing costs {_usd(-saving)}/req more"
        )
        lines.append(_row("", f"mix needs {needs} for score {target}; {verdict}"))
    return lines


def _figures(r: dict[str, Any]) -> list[str]:
    best, oracle, saved = r["best_single"], r["oracle"], r["cost_saved"]
    gap = oracle["cost_gap"]
    sign = "+" if gap >= 0 else "-"
    lines = [
        _row(
            "best single:",
            f"{best['id']}  {_num(best['score'])} @ {_usd(best['cost_per_req'])}/req",
        ),
        *_mix(r),
        _row(
            "oracle:",
            f"{_num(oracle['score'])} @ {_usd(oracle['cost_per_req'])}/req   "
            f"gap {_num(oracle['acc_gap'])} score, {sign}{_usd(abs(gap))}/req",
        ),
    ]
    if saved == "not_reached":
        lines.append("cost saved at best-single score: not reached")
    else:
        frac = "n/a" if saved["saved_frac"] is None else f"{saved['saved_frac'] * 100:.2f}%"
        lines.append(
            f"cost saved at best-single score: {_usd(saved['saved_per_req'])}/req ({frac})  "
            f"[point: {saved['point']}]"
        )
    for point in r["sweep"]:
        flag = "frontier" if point["frontier"] else "dominated"
        lines.append(
            f"  t={point['t']:g}  {_num(point['score'])} @ {_usd(point['cost'])}/req  {flag}"
        )
    return lines


def _overpay(r: dict[str, Any]) -> list[str]:
    o, g = r["overpay"], r["gamma"]
    return [
        f"overpay {_num(o['overpay_rate'])}  opportunity {_num(o['opportunity_rate'])}  "
        f"cond {_num(o['conditional'])}  overpaid {_usd(o['overpaid_per_req'])}/req  "
        f"quality errors {_num(o['quality_error_rate'])}",
        f"gamma(difficulty, chosen ability) {_signed(g['difficulty_ability']['gamma'])}   "
        f"gamma(answer length, chosen cost) {_signed(g['length_cost']['gamma'])}",
        f"all-fail prompts: {o['n_all_fail']}",
    ]


def _tiers(r: dict[str, Any]) -> list[str]:
    lines = [
        "picks: " + "  ".join(f"{p['id']} {p['picks']} ({_num(p['share'])})" for p in r["picks"])
    ]
    for t in r["tiers"]:
        best, oracle = t["best_single"], t["oracle"]
        lines.append(
            f"tier {t['tier']}  n {t['n']}  strong({t['strong']}) {_num(t['strong_share'])}  "
            f"routing {_num(t['routing']['score'])} @ {_usd(t['routing']['cost_per_req'])}/req  "
            f"best single {best['id']} {_num(best['score'])} @ {_usd(best['cost_per_req'])}/req  "
            f"oracle {_num(oracle['score'])} @ {_usd(oracle['cost_per_req'])}/req  "
            f"overpay {_num(t['overpay_rate'])}"
        )
    return lines


VERDICTS = {
    "beats_best_single_and_mix": "per-group quality pays: the cross-fitted line beats best "
    "single and the cost-matched mix, each with an interval above 0",
    "beats_best_single_not_mix": "per-group quality does not pay: the cross-fitted line beats "
    "best single but not the cost-matched mix with an interval above 0",
    "ties_at_lower_cost": "per-group quality pays: the cross-fitted line ties best single "
    "on score at lower dollars",
    "no_gain": "per-group quality does not pay: no cross-fitted gain over best single",
}


def _group_line(label: str, line: dict[str, Any], best: str) -> str:
    ci = line["ci"]
    interval = f" [{_signed(ci[0])}, {_signed(ci[1])}]" if ci else ""
    saved = line["saved_per_req"]
    money = f"saves {_usd(saved)}/req" if saved >= 0 else f"costs {_usd(-saved)}/req more"
    return (
        f"{label}  {_num(line['score'])} @ {_usd(line['cost_per_req'])}/req  "
        f"Delta {_signed(line['delta'])}{interval} vs {best}  {money}"
    )


def group_lines(r: dict[str, Any]) -> list[str]:
    """The group block's lines; empty when the report has none."""
    g = r.get("groups")
    if not g:
        return []
    lines = []
    for row in g["rows"]:
        best, oracle, routing = row["best_single"], row["oracle"], row["routing"]
        lines.append(
            f"group {row['group']}  n {row['n']}  routing {_num(routing['score'])} @ "
            f"{_usd(routing['cost_per_req'])}/req  best single {best['id']} "
            f"{_num(best['score'])} @ {_usd(best['cost_per_req'])}/req  "
            f"oracle {_num(oracle['score'])} @ {_usd(oracle['cost_per_req'])}/req"
        )
    lines.append(
        _group_line("group best single (in-sample):", g["group_best_single"], g["best_single"])
    )
    lines.append(_group_line("group best single (cross-fit):", g["cross_fitted"], g["best_single"]))
    mix = g["cross_fitted"]["mix"]
    if mix["unmatched"]:
        lines.append(f"group cross-fit vs mix:  n/a (unmatched: {mix['unmatched']})")
    else:
        ci = mix["ci"]
        interval = f" [{_signed(ci[0])}, {_signed(ci[1])}]" if ci else ""
        lines.append(
            f"group cross-fit vs mix:  {mix['pair'][0]}/{mix['pair'][1]} w={mix['w']:.4f}  "
            f"Delta {_signed(mix['delta'])}{interval}"
        )
    lines.append(f"verdict: {VERDICTS[g['verdict']['reason']]}")
    return lines


def _per_prompt(r: dict[str, Any]) -> list[str]:
    if "per_prompt" not in r:
        return []
    lines = ["per prompt:"]
    for row in r["per_prompt"]:
        lines.append(
            f"  {row['id']}  {row['choice']}  {_path(row['path'])}  "
            f"{_num(row['score'])}  {_usd(row['cost'])}"
        )
    return lines


def render_text(r: dict[str, Any]) -> str:
    """The report in its printed layout."""
    gamma = r["gamma"]["difficulty_ability"]
    lines = [
        *_header(r),
        *_table(r),
        *_figures(r),
        *_overpay(r),
        *_tiers(r),
        *group_lines(r),
        *_per_prompt(r),
        *r["determinism"]["not_replayed"],
        f"ability: {gamma['ability_source']}",
        "caveat: in-sample on the scored set; the mix pair and weight are fitted on it",
    ]
    return "\n".join(lines) + "\n"
