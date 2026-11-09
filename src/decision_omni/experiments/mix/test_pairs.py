"""Pair two runs' saved test outputs question by question: rules A and C of the Mix evaluation
rules (decisions table, milestone 4).

Rule A is mix 1 against LoRA run 2, rule C mix 2 against mix 1. Both read the outputs
`test_outputs.py` saved, so no model is asked anything. Every number is the later run minus the
earlier one, with a 95% paired cluster bootstrap: each draw takes the same clusters (as
`test_report.py` defines them) for both runs, so how hard the drawn questions are cancels out.

Per set both runs finished:
- choice and yes/no: accuracy;
- SLURP and Audio2Tool choice: right actions under the 1% cap, each run at the threshold set on its
  own devel questions, with both runs' wrong actions beside it;
- "finished?": AUC by kind of cut;
- When2Call: four-class macro F1 on the items offering all four actions, and tool hallucination;
- NISQA's test sets: LCC; score sets: absolute error in levels;
- calibration error per head, pooled over the test sets both runs have.

Each difference is read against its rule. Where the rule asks for a gain, "above 0" means the
whole interval is. Everywhere else in C, and on the SLURP tests in A, a loss counts when the
interval's worse end is past the margin: 2% of the metric's range, so 2 points of accuracy,
right actions, F1 or hallucination; 0.02 of AUC, LCC or calibration error; 2% of the levels in
score error.

Run from the repo root: `python -m decision_omni.experiments.mix.test_pairs C` (or `A`).
Results go to <later run>/rule_<A or C>.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ...data.choice import NONE
from ...tools.metrics import CALIBRATION_BINS, calibration_error, threshold_for
from .test_outputs import test_sets
from .test_report import (
    CAP,
    NISQA_SETS,
    SELECTIVE_SETS,
    THRESHOLD_FROM,
    WHEN2CALL_CLASSES,
    interval,
    macro_f1,
    results_by_set,
)
from .turn_devel import clips_of, groups, our_p_finished

RUNS = {  # rule: (earlier run, later run)
    "A": (("LoRA run 2", Path("artifacts/lora_renamed")), ("mix 1", Path("artifacts/lora_mix"))),
    "C": (("mix 1", Path("artifacts/lora_mix")), ("mix 2", Path("artifacts/lora_mix_stop"))),
}
GAINS = {  # sets where the rule asks for an interval above 0, and what that would mean
    "A": {
        "slurp_iot": "the mix carries better to commands never trained",
        "audio2tool_heldout": "the mix carries better to commands never trained",
        "slurp_test_kind": "it reads new groupings better",
    },
    "C": {
        "stop_test": "STOP gains on its own test",
        "slurp_iot": "STOP helps unseen intents",
        "audio2tool_heldout": "STOP helps unseen intents",
        "slurp_test_kind": "STOP helps unseen intents",
    },
}
COSTS = {"A": {"slurp_test", "slurp_test_renamed"}}  # C: every set that isn't a gain set
POINTS = 0.02  # the 2-point margin, as a share of the metric's range


def pair(metric, a, b, difference, better, margin, percent=False) -> dict:
    return {
        "metric": metric,
        "a": float(a),
        "b": float(b),
        "difference": difference,
        "better": better,
        "margin": margin,
        "percent": percent,
    }


def accuracy_pair(ra: list[dict], rb: list[dict]) -> dict:
    ca, cb = (np.array([r["correct"] for r in rs], float) for rs in (ra, rb))

    def difference(i):
        return cb[i].mean() - ca[i].mean()

    return pair("accuracy", ca.mean(), cb.mean(), interval(difference, ra), "higher", POINTS, True)


def acted(results: list[dict], threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per question: acted rightly, acted wrongly, and whether an action was asked for, as
    `tools.metrics.selective` counts them."""
    acts = np.array([r["top"] != NONE and r["top_probability"] >= threshold for r in results])
    right = np.array([r["top"] == r["answer"] for r in results])
    asked = np.array([r["answer"] != NONE for r in results])
    return acts & right, acts & ~right, asked


def right_actions_pair(ra, rb, threshold_a: float, threshold_b: float) -> dict:
    """Right actions, each run at its own devel threshold; both runs' wrong actions beside it."""
    (right_a, wrong_a, asked), (right_b, wrong_b, _) = (
        acted(ra, threshold_a),
        acted(rb, threshold_b),
    )

    def share(right, i):
        return right[i].sum() / max(asked[i].sum(), 1)

    def difference(i):
        return share(right_b, i) - share(right_a, i)

    everything = np.arange(len(ra))
    out = pair(
        "right actions under the cap",
        share(right_a, everything),
        share(right_b, everything),
        interval(difference, ra),
        "higher",
        POINTS,
        True,
    )
    return out | {"wrong_actions": [wrong_a.mean(), wrong_b.mean()]}


def turn_pairs(rows: list[dict], ra, rb) -> list[dict]:
    """AUC of a clip's P(finished), per group of clips with both labels, as `test_report.py`."""
    clips = clips_of(rows)
    pa, pb = (our_p_finished(rows, [r["p_yes"] for r in rs]) for rs in (ra, rb))
    out = []
    for name, mask in groups(clips).items():
        group = [clip for clip, keep in zip(clips, mask) if keep]
        if len({clip["finished"] for clip in group}) == 2 and (name == "all" or not mask.all()):
            out.append(auc_pair(name, group, pa, pb))
    return out


def auc_pair(name: str, group: list[dict], pa: dict, pb: dict) -> dict:
    y = np.array([clip["finished"] for clip in group])
    a, b = (np.array([p[clip["audio"]] for clip in group]) for p in (pa, pb))
    clusters = [{"cluster": clip["recording"]} for clip in group]

    def difference(i):
        return roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i])

    auc_a, auc_b = roc_auc_score(y, a), roc_auc_score(y, b)
    return pair(f"AUC, {name}", auc_a, auc_b, interval(difference, clusters), "higher", POINTS)


def when2call_pairs(rows: list[dict], ra, rb) -> list[dict]:
    """Four-class macro F1 on the items offering all four actions, and tool hallucination on the
    items listing no tools, as `test_report.when2call_summary` counts them."""
    items = [k for k, row in enumerate(rows) if row["kind"] == "action" and ra[k]["answer"] != NONE]
    gold = np.array([ra[k]["answer"] for k in items])
    picked_a, picked_b = (np.array([rs[k]["top"] for k in items]) for rs in (ra, rb))
    no_tools = [
        k for k, row in enumerate(rows) if row["kind"] == "action" and row["tools_listed"] == 0
    ]
    called_a, called_b = (
        np.array([rs[k]["top"] == "call" for k in no_tools], float) for rs in (ra, rb)
    )

    def f1_difference(i):
        return macro_f1(gold[i], picked_b[i], WHEN2CALL_CLASSES) - macro_f1(
            gold[i], picked_a[i], WHEN2CALL_CLASSES
        )

    def hallucination_difference(i):
        return called_b[i].mean() - called_a[i].mean()

    f1_a, f1_b = (macro_f1(gold, p, WHEN2CALL_CLASSES) for p in (picked_a, picked_b))
    f1_interval = interval(f1_difference, [ra[k] for k in items])
    hallucination_interval = interval(hallucination_difference, [ra[k] for k in no_tools])
    return [
        pair("macro F1, four classes", f1_a, f1_b, f1_interval, "higher", 100 * POINTS),
        pair(
            "tool hallucination",
            called_a.mean(),
            called_b.mean(),
            hallucination_interval,
            "lower",
            POINTS,
            True,
        ),
    ]


def lcc_pair(ra: list[dict], rb: list[dict]) -> dict:
    """Pearson correlation between the expected level and the rating."""
    y = np.array([r["score"] for r in ra])
    xa, xb = (np.array([r["expected"] for r in rs]) for rs in (ra, rb))

    def lcc(x, i):
        return float(np.corrcoef(x[i], y[i])[0, 1])

    def difference(i):
        return lcc(xb, i) - lcc(xa, i)

    everything = np.arange(len(y))
    return pair(
        "LCC", lcc(xa, everything), lcc(xb, everything), interval(difference, ra), "higher", POINTS
    )


def error_pair(rows: list[dict], ra, rb) -> dict:
    """Absolute error in levels; the margin is 2% of the question's levels."""
    levels = len(rows[0]["question"]["criteria"])
    ea, eb = (np.array([r["error"] for r in rs]) for rs in (ra, rb))

    def difference(i):
        return eb[i].mean() - ea[i].mean()

    error_interval = interval(difference, ra)
    return pair("error in levels", ea.mean(), eb.mean(), error_interval, "lower", POINTS * levels)


def calibration_of(correct: np.ndarray, top: np.ndarray, i: np.ndarray) -> float:
    """`calibration_error` on the questions `i`, without Python loops, for the bootstrap: each
    bin's share times its gap is the bin's summed gap over all questions."""
    bins = np.minimum((top[i] * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    gap = np.bincount(bins, correct[i], CALIBRATION_BINS) - np.bincount(
        bins, top[i], CALIBRATION_BINS
    )
    return float(np.abs(gap).sum() / len(i))


def calibration_pair(head: str, ra: list[dict], rb: list[dict]) -> dict:
    correct_a, correct_b = (np.array([r["correct"] for r in rs], float) for rs in (ra, rb))
    top_a, top_b = (np.array([r["top_probability"] for r in rs]) for rs in (ra, rb))
    everything = np.arange(len(ra))
    a, b = (
        calibration_of(correct_a, top_a, everything),
        calibration_of(correct_b, top_b, everything),
    )
    assert abs(a - calibration_error(ra)) < 1e-9 and abs(b - calibration_error(rb)) < 1e-9

    def difference(i):
        return calibration_of(correct_b, top_b, i) - calibration_of(correct_a, top_a, i)

    return pair(f"calibration error, {head}", a, b, interval(difference, ra), "lower", POINTS)


def head_calibration_pairs(results_a: dict, results_b: dict, rows_of: dict) -> list[dict]:
    """Calibration error per head over the test sets both runs have (devel sets left out)."""
    out = []
    for head in ("choice", "noul", "score"):
        names = [
            name
            for name in results_a
            if rows_of[name][0]["question"]["type"] == head and name not in THRESHOLD_FROM.values()
        ]
        if names:
            ra = [r for name in names for r in results_a[name]]
            rb = [r for name in names for r in results_b[name]]
            out.append(calibration_pair(head, ra, rb) | {"set": "all test sets"})
    return out


def thresholds(results: dict) -> dict[str, float]:
    """Each source's 1% threshold, set on that run's own devel questions."""
    return {
        source: threshold_for(results[devel], CAP, NONE)
        for source, devel in THRESHOLD_FROM.items()
        if devel in results
    }


def set_pairs(name: str, rows: list[dict], ra, rb, thresholds_a: dict, thresholds_b: dict):
    """Every paired comparison for one set."""
    if rows[0]["question"]["type"] == "score":
        lcc = [lcc_pair(ra, rb)] if name in NISQA_SETS else []
        return lcc + [error_pair(rows, ra, rb)]
    out = [accuracy_pair(ra, rb)]
    source = next((s for s, names in SELECTIVE_SETS.items() if name in names), None)
    if source in thresholds_a and source in thresholds_b:
        out.append(right_actions_pair(ra, rb, thresholds_a[source], thresholds_b[source]))
    if name.startswith("turn_"):
        out += turn_pairs(rows, ra, rb)
    if name == "when2call_test":
        out += when2call_pairs(rows, ra, rb)
    return out


def reading(rule: str, comparison: dict) -> str:
    """What the rule says about this difference: "above 0", "includes 0" or "below 0" where it
    asks for a gain; "within" or "past" the margin where it asks for no loss; "" elsewhere."""
    _, low, high = comparison["difference"]
    name = comparison["set"]
    if name in GAINS[rule] and comparison["metric"] in ("accuracy", "right actions under the cap"):
        return "above 0" if low > 0 else "below 0" if high < 0 else "includes 0"
    if name in COSTS.get(rule, set()) or (rule == "C" and name not in GAINS[rule]):
        worse_end = -low if comparison["better"] == "higher" else high
        return "within" if worse_end <= comparison["margin"] else "past"
    return ""


def compare(rule: str, a: Path, b: Path) -> list[dict]:
    """Every paired comparison of run b against run a on the sets both have, each with the rule's
    reading."""
    sets = {
        name: rows
        for name, rows in test_sets().items()
        if all((run / "test" / f"{name}.jsonl").exists() for run in (a, b))
    }
    results_a, rows_of = results_by_set(a / "test", sets)
    results_b, _ = results_by_set(b / "test", sets)
    shared = {name: results_a[name] for name in results_a if name in results_b}
    thresholds_a, thresholds_b = thresholds(results_a), thresholds(results_b)
    comparisons = []
    for name in shared:
        if name not in THRESHOLD_FROM.values():
            ra, rb = results_a[name], results_b[name]
            for c in set_pairs(name, rows_of[name], ra, rb, thresholds_a, thresholds_b):
                comparisons.append(c | {"set": name})
    comparisons += head_calibration_pairs(shared, results_b, rows_of)
    return [c | {"reading": reading(rule, c)} for c in comparisons]


def conclusion(rule: str, comparisons: list[dict]) -> list[str]:
    """The rule's summary lines: each gain above 0 with what it means, every loss past the
    margin, and for C whether STOP stays."""
    above = [c for c in comparisons if c["reading"] == "above 0"]
    past = [f"{c['set']} {c['metric']}" for c in comparisons if c["reading"] == "past"]
    lines = [f"  {c['set']} {c['metric']}: {GAINS[rule][c['set']]}" for c in above]
    lines.append(f"  past the margin: {', '.join(past) or 'none'}")
    if rule == "C":
        stop = [c for c in comparisons if c["set"] == "stop_test"]
        gained = bool(stop) and all(c["reading"] == "above 0" for c in stop)
        unseen = [c for c in above if c["set"] != "stop_test"]
        if gained and not past:
            lines.append("  STOP stays" + (", a clear keep" if unseen else ""))
        else:
            lines.append("  the rule's condition for keeping STOP isn't met")
    return lines


def value(v: float, percent: bool) -> str:
    return f"{v:.1%}" if percent else f"{v:.3f}"


def difference_text(c: dict) -> str:
    d, low, high = (100 * x if c["percent"] else x for x in c["difference"])
    digits = 1 if c["percent"] else 3
    return f"{d:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def print_comparisons(rule: str, name_a: str, name_b: str, comparisons: list[dict]) -> None:
    print(f"\nrule {rule}: {name_b} minus {name_a}, paired 95% cluster bootstrap")
    print(f"  {'set':30} {'metric':30} {name_a:>10} {name_b:>10}  difference")
    for c in comparisons:
        extra = ""
        if "wrong_actions" in c:
            wrong_a, wrong_b = c["wrong_actions"]
            extra = f"  (wrong {wrong_a:.1%}, {wrong_b:.1%})"
        print(
            f"  {c['set']:30} {c['metric']:30} {value(c['a'], c['percent']):>10} "
            f"{value(c['b'], c['percent']):>10}  {difference_text(c):24} {c['reading']}{extra}"
        )
    print("\n".join(["", f"rule {rule}:", *conclusion(rule, comparisons)]))


def main(rule: str) -> None:
    (name_a, a), (name_b, b) = RUNS[rule]
    comparisons = compare(rule, a, b)
    print_comparisons(rule, name_a, name_b, comparisons)
    path = b / f"rule_{rule}.json"
    path.write_text(json.dumps(comparisons, indent=2))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main(sys.argv[1])
