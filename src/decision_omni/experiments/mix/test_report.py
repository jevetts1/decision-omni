"""Score a mixed run's saved test outputs by the Mix evaluation rules (milestone 4).

Reads <run>/test/<set>.jsonl from `test_outputs.py` (logits with the run's temperatures applied)
and asks no model anything. Every interval is a 95% cluster bootstrap: whole SLURP sentences,
STOP and Audio2Tool sentences (several speakers read each), turn recordings (a cut clip and its
whole recording), When2Call items (an item's action and tool questions); other clips stand alone.

- Choice and yes/no sets: accuracy, and calibration error after temperature.
- SLURP and Audio2Tool choice sets: right actions under a 1% cap on wrong ones, at the threshold
  set on each source's devel questions (`slurp_devel_check`, `audio2tool_devel`), and at the best
  threshold for the set itself (`right_at_cap`), as milestone 3 reported them.
- "Finished?": a clip's P(finished) is the mean over its two wordings, as in `turn_devel.py`.
  AUC on `cut_test` by kind of cut and on `test_human_5`, each against Smart Turn on the same
  clips (paired), and against the frozen body on `test_human_5` if its outputs exist
  (`test_outputs.py --frozen`).
- When2Call as agreed (decisions table): macro F1 and accuracy on the action items that offer all
  four actions, picking none_of_these counted wrong; F1 over four classes with direct (perfect 75,
  as the paper) and over three without it; tool hallucination on the items listing no tools.
- NISQA: LCC (Pearson) between the expected level and the rating per test set, and their mean,
  which is how the paper's 0.768 / 0.861 / 0.894 are averaged (2409.16644, Table I).
- Score sets: absolute error in levels, overall and per level (rounded rating).
- Calibration error per head, pooled over every test set of that head.

Run from the repo root: `python -m decision_omni.experiments.mix.test_report artifacts/lora_mix_stop`.
Results go to <run>/test_report.json. Sets whose outputs are missing or unfinished are skipped.
"""

import json
import statistics
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ...data.choice import NONE, option_intents
from ...tools.metrics import (
    calibration_error,
    paired_bootstrap,
    right_at_cap,
    selective,
    threshold_for,
)
from .test_outputs import test_sets
from .turn_devel import BANDS, banded_auc, clips_of, groups, our_p_finished

CAP = 0.01
FROZEN = Path("artifacts/frozen_body")  # test_outputs.py --frozen
SMART_TURN = Path("artifacts/smart_turn")  # Smart Turn v3.2's P(complete) per clip
THRESHOLD_FROM = {"slurp": "slurp_devel_check", "audio2tool": "audio2tool_devel"}
SELECTIVE_SETS = {
    "slurp": ["slurp_test", "slurp_test_renamed", "slurp_test_kind", "slurp_iot"],
    "audio2tool": ["audio2tool_test", "audio2tool_heldout"],
}
TURN_REFERENCES = {  # milestone 2 on cut_test: Smart Turn, best probe (AUC)
    "cut at a pause": {"Smart Turn": 0.683, "best probe": 0.705},
    "cut inside speech": {"Smart Turn": 0.877, "best probe": 0.918},
}
NISQA_SETS = ["nisqa_for", "nisqa_livetalk", "nisqa_p501"]
NISQA_REFERENCES = {"Qwen2-Audio": 0.768, "SALMONN": 0.861, "NISQA": 0.894}
WHEN2CALL_CLASSES = ["direct", "call", "ask", "refuse"]
WHEN2CALL_REFERENCES = {  # Ross et al. 2025, Table 12: macro F1, tool hallucination
    "Qwen 2.5 3B Instruct, untrained": (29.8, 0.23),
    "Minitron 4B, When2Call SFT": (48.1, 0.043),
    "Minitron 4B, When2Call RPO": (51.0, 0.019),
    "Minitron 8B, When2Call SFT": (49.4, 0.070),
    "Minitron 8B, When2Call RPO": (52.4, 0.012),
}


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    return e / e.sum()


def load_logits(folder: Path, name: str, rows: list[dict]) -> list[np.ndarray] | None:
    """A set's saved logits in question order, or None if the set isn't finished."""
    path = folder / f"{name}.jsonl"
    if not path.exists():
        return None
    saved = [json.loads(line) for line in path.open()]
    if len(saved) != len(rows):
        return None
    for row, out in zip(rows, saved):
        if out["line"] != row["line"]:
            raise ValueError(f"{name}: output for line {out['line']} where line {row['line']} was")
    return [np.array(out["logits"]) for out in saved]


def recording(audio: str) -> str:
    return audio.removesuffix(".flac").removesuffix("-full").removesuffix("-cut")


def cluster(row: dict) -> str:
    """What a row's near-copies share, so the bootstrap draws them together."""
    if "slurp_id" in row:
        return f"slurp:{row['slurp_id']}"
    source = row.get("source")
    if source == "smart_turn":
        return recording(row["audio"])
    if source in ("audio2tool", "stop"):
        return f"{source}:{row['sentence'].lower()}"
    if source == "when2call":
        return row["id"]
    return row["audio"]


def choice_results(rows: list[dict], logits: list[np.ndarray]) -> list[dict]:
    out = []
    for row, question_logits in zip(rows, logits):
        p = softmax(question_logits)
        top = option_intents(row)[int(p.argmax())]
        out.append(
            {
                "answer": row["answer"],
                "top": top,
                "top_probability": float(p.max()),
                "correct": top == row["answer"],
                "cluster": cluster(row),
            }
        )
    return out


def noul_results(rows: list[dict], logits: list[np.ndarray]) -> list[dict]:
    out = []
    for row, question_logits in zip(rows, logits):
        p_yes = float(softmax(question_logits)[0])
        out.append(
            {
                "p_yes": p_yes,
                "top_probability": max(p_yes, 1 - p_yes),
                "correct": (p_yes >= 0.5) == row["answer"],
                "cluster": cluster(row),
            }
        )
    return out


def score_results(rows: list[dict], logits: list[np.ndarray]) -> list[dict]:
    out = []
    for row, question_logits in zip(rows, logits):
        p = softmax(question_logits)
        expected = float((p * np.arange(len(p))).sum())
        level = min(round(row["score"]), len(p) - 1)
        out.append(
            {
                "expected": expected,
                "score": row["score"],
                "error": abs(expected - row["score"]),
                "level": level,
                "top_probability": float(p.max()),
                "correct": int(p.argmax()) == level,
                "cluster": cluster(row),
            }
        )
    return out


def interval(metric, results: list[dict]) -> list[float]:
    """`metric(indices)` on every result, and a 95% interval from resampling clusters."""
    clusters = [r["cluster"] for r in results]
    return list(paired_bootstrap(metric, len(results), clusters=clusters))


def mean_interval(results: list[dict], key: str) -> list[float]:
    values = np.array([r[key] for r in results], float)
    return interval(lambda i: values[i].mean(), results)


def accuracy_summary(results: list[dict]) -> dict:
    return {
        "n": len(results),
        "accuracy": mean_interval(results, "correct"),
        "calibration_error": calibration_error(results),
    }


def selective_summary(results: list[dict], threshold: float) -> dict:
    """Right and wrong actions at the devel threshold, and the best right actions under CAP."""
    return {
        "threshold": threshold,
        **selective(results, threshold, NONE),
        "right_at_cap": right_at_cap(results, CAP, NONE),
    }


def turn_summary(rows: list[dict], results: list[dict], theirs: dict, frozen=None) -> dict:
    """`turn_group` for each group of clips with both finished and unfinished ones."""
    clips = clips_of(rows)
    ours = our_p_finished(rows, [r["p_yes"] for r in results])
    out = {}
    for name, mask in groups(clips).items():
        group = [clip for clip, keep in zip(clips, mask) if keep]
        same_as_all = name != "all" and mask.all()
        if len({clip["finished"] for clip in group}) == 2 and not same_as_all:
            out[name] = turn_group(group, ours, theirs, frozen)
    return out


def turn_group(group: list[dict], ours: dict, theirs: dict, frozen: dict | None) -> dict:
    """Our accuracy and AUC, Smart Turn's, ours minus theirs paired, and banded AUC; and ours
    minus the frozen body's if its P(finished) is given."""
    y = np.array([clip["finished"] for clip in group])
    mine = np.array([ours[clip["audio"]] for clip in group])
    other = np.array([theirs[clip["audio"].removesuffix(".flac")] for clip in group])
    clusters = [{"cluster": clip["recording"]} for clip in group]
    out = {
        "n": len(group),
        "accuracy": float(((mine >= 0.5) == y).mean()),
        "auc": interval(lambda i: roc_auc_score(y[i], mine[i]), clusters),
        "smart_turn_auc": float(roc_auc_score(y, other)),
        "minus_smart_turn": interval(
            lambda i: roc_auc_score(y[i], mine[i]) - roc_auc_score(y[i], other[i]), clusters
        ),
        "banded_auc": {
            "ours": banded_auc(group, ours),
            "smart_turn": banded_auc(group, dict(zip([c["audio"] for c in group], other))),
            "length": banded_auc(group, {c["audio"]: c["seconds"] for c in group}),
        },
    }
    if frozen is not None:
        body = np.array([frozen[clip["audio"]] for clip in group])
        out["frozen_body_auc"] = float(roc_auc_score(y, body))
        out["minus_frozen_body"] = interval(
            lambda i: roc_auc_score(y[i], mine[i]) - roc_auc_score(y[i], body[i]), clusters
        )
    return out


def smart_turn_scores(set_name: str) -> dict[str, float]:
    """Smart Turn's P(complete) by clip name without .flac."""
    with open(SMART_TURN / f"{set_name}.jsonl") as f:
        return {r["id"]: r["p"] for r in map(json.loads, f)}


def class_f1(gold: np.ndarray, picked: np.ndarray, label: str) -> float:
    """F1 for one class: 2TP / (2TP + FP + FN), 0 when it's never both gold and picked."""
    tp = np.sum((gold == label) & (picked == label))
    fp = np.sum((gold != label) & (picked == label))
    fn = np.sum((gold == label) & (picked != label))
    return float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0


def macro_f1(gold: np.ndarray, picked: np.ndarray, labels: list[str]) -> float:
    return 100 * statistics.fmean(class_f1(gold, picked, label) for label in labels)


def when2call_summary(rows: list[dict], results: list[dict]) -> dict:
    """The paper's numbers on the items that offer all four actions, and hallucination on the
    items with no tools; plus accuracy over every question, our own score."""
    paper = [
        (row, r) for row, r in zip(rows, results) if row["kind"] == "action" and r["answer"] != NONE
    ]
    gold = np.array([r["answer"] for _, r in paper])
    picked = np.array([r["top"] for _, r in paper])
    items = [r for _, r in paper]
    no_tools = [
        r for row, r in zip(rows, results) if row["kind"] == "action" and row["tools_listed"] == 0
    ]
    called = np.array([r["top"] == "call" for r in no_tools], float)
    confusion = {
        g: {p: int(np.sum((gold == g) & (picked == p))) for p in [*WHEN2CALL_CLASSES, NONE]}
        for g in WHEN2CALL_CLASSES[1:]
    }
    return {
        "n_items": len(paper),
        "macro_f1_4": interval(lambda i: macro_f1(gold[i], picked[i], WHEN2CALL_CLASSES), items),
        "macro_f1_3": interval(
            lambda i: macro_f1(gold[i], picked[i], WHEN2CALL_CLASSES[1:]), items
        ),
        "class_f1": {label: class_f1(gold, picked, label) for label in WHEN2CALL_CLASSES},
        "accuracy": interval(lambda i: float((gold[i] == picked[i]).mean()), items),
        "confusion": confusion,
        "n_no_tools": len(no_tools),
        "hallucination": interval(lambda i: called[i].mean(), no_tools),
        "all_questions": accuracy_summary(results),
    }


def nisqa_summary(results: dict[str, list[dict]]) -> dict:
    """LCC per test set with its interval, and the mean of the three."""
    out = {name: lcc_interval(results[name]) for name in NISQA_SETS}
    out["mean_lcc"] = statistics.fmean(out[name][0] for name in NISQA_SETS)
    return out


def lcc_interval(results: list[dict]) -> list[float]:
    """Pearson correlation between the expected level and the rating, with its interval."""
    x = np.array([r["expected"] for r in results])
    y = np.array([r["score"] for r in results])
    return interval(lambda i: float(np.corrcoef(x[i], y[i])[0, 1]), results)


def score_summary(results: list[dict]) -> dict:
    """Absolute error overall, and per level of the rating: rising at the ends means answers are
    squeezed towards the middle."""
    by_level = {}
    for level in sorted({r["level"] for r in results}):
        group = [r for r in results if r["level"] == level]
        by_level[level] = {"n": len(group), "error": statistics.fmean(r["error"] for r in group)}
    return {"n": len(results), "error": mean_interval(results, "error"), "by_level": by_level}


def results_by_set(folder: Path, sets: dict) -> tuple[dict, dict]:
    """Each finished set's per-question results, by the type of its questions."""
    results, rows_of = {}, {}
    for name, rows in sets.items():
        logits = load_logits(folder, name, rows)
        if logits is None:
            print(f"  {name}: outputs missing or unfinished, skipped")
            continue
        kind = rows[0]["question"]["type"]
        build = {"choice": choice_results, "noul": noul_results, "score": score_results}[kind]
        results[name], rows_of[name] = build(rows, logits), rows
    return results, rows_of


def head_calibration(results: dict, rows_of: dict) -> dict[str, float]:
    """Calibration error per head over all its test questions (devel sets left out)."""
    pooled = {}
    for name, set_results in results.items():
        if name not in THRESHOLD_FROM.values():
            pooled.setdefault(rows_of[name][0]["question"]["type"], []).extend(set_results)
    return {head: calibration_error(r) for head, r in pooled.items()}


def report(results: dict, rows_of: dict) -> dict:
    out = {"sets": {}, "selective": {}}
    for name, set_results in results.items():
        kind = rows_of[name][0]["question"]["type"]
        if kind == "score":
            out["sets"][name] = score_summary(set_results)
        else:
            out["sets"][name] = accuracy_summary(set_results)
    for source, names in SELECTIVE_SETS.items():
        if THRESHOLD_FROM[source] in results:
            threshold = threshold_for(results[THRESHOLD_FROM[source]], CAP, NONE)
            for name in [n for n in names if n in results]:
                out["selective"][name] = selective_summary(results[name], threshold)
    if "when2call_test" in results:
        out["when2call"] = when2call_summary(rows_of["when2call_test"], results["when2call_test"])
    if all(name in results for name in NISQA_SETS):
        out["nisqa_lcc"] = nisqa_summary(results)
    for name, set_name in [("turn_cut_test", "cut_test"), ("turn_test_human_5", "test_human_5")]:
        if name in results:
            frozen = frozen_p_finished(name, rows_of[name])
            theirs = smart_turn_scores(set_name)
            out[name] = turn_summary(rows_of[name], results[name], theirs, frozen)
    out["head_calibration"] = head_calibration(results, rows_of)
    return out


def frozen_p_finished(name: str, rows: list[dict]) -> dict[str, float] | None:
    """The frozen body's per-clip P(finished), if `test_outputs.py --frozen` saved its outputs."""
    logits = load_logits(FROZEN / "test", name, rows)
    if logits is None:
        return None
    return our_p_finished(rows, [float(softmax(l)[0]) for l in logits])


def fmt(value: list[float], percent: bool = False) -> str:
    v, low, high = value
    return f"{v:.1%} [{low:.1%}, {high:.1%}]" if percent else f"{v:.3f} [{low:.3f}, {high:.3f}]"


def print_report(out: dict) -> None:
    print("\naccuracy (95% interval), calibration error")
    for name, s in out["sets"].items():
        if "accuracy" in s:
            print(
                f"  {name:32} n {s['n']:6,}  {fmt(s['accuracy'], True)}  {s['calibration_error']:.3f}"
            )
    print(
        f"\nright actions under a {CAP:.0%} cap: at the devel threshold (wrong, right), best on the set"
    )
    for name, s in out["selective"].items():
        print(
            f"  {name:32} threshold {s['threshold']:.3f}  wrong {s['wrong_actions']:5.1%}  "
            f"right {s['right_actions']:5.1%}  best {s['right_at_cap']:5.1%}"
        )
    for name in ("turn_cut_test", "turn_test_human_5"):
        print_turn(name, out.get(name, {}))
    if "when2call" in out:
        print_when2call(out["when2call"])
    if "nisqa_lcc" in out:
        lcc = out["nisqa_lcc"]
        print("\nNISQA LCC: " + ", ".join(f"{n} {fmt(lcc[n])}" for n in NISQA_SETS))
        refs = ", ".join(f"{k} {v}" for k, v in NISQA_REFERENCES.items())
        print(f"  mean {lcc['mean_lcc']:.3f} against {refs}")
    print("\nscore error in levels (95% interval), and per level of the rating")
    for name, s in out["sets"].items():
        if "by_level" in s:
            levels = "  ".join(
                f"{k}: {v['error']:.2f} ({v['n']})" for k, v in s["by_level"].items()
            )
            print(f"  {name:22} {fmt(s['error'])}\n      {levels}")
    print(
        "\ncalibration error per head: "
        + ", ".join(f"{h} {v:.3f}" for h, v in out["head_calibration"].items())
    )


def print_turn(name: str, groups_out: dict) -> None:
    if not groups_out:
        return
    print(
        f"\n{name}: AUC (95% interval), Smart Turn, ours minus Smart Turn; banded AUC ({BANDS} bands)"
    )
    for group, s in groups_out.items():
        refs = TURN_REFERENCES.get(group, {})
        print(
            f"  {group:18} n {s['n']:5,}  acc {s['accuracy']:.1%}  {fmt(s['auc'])}  "
            f"Smart Turn {s['smart_turn_auc']:.3f}  difference {fmt(s['minus_smart_turn'])}"
            + (f"  (milestone 2: {refs})" if refs else "")
        )
        b = s["banded_auc"]
        print(
            f"  {'':18} banded: ours {b['ours']:.3f}, Smart Turn {b['smart_turn']:.3f}, length {b['length']:.3f}"
        )
        if "frozen_body_auc" in s:
            print(
                f"  {'':18} frozen body {s['frozen_body_auc']:.3f}, ours minus it {fmt(s['minus_frozen_body'])}"
            )


def print_when2call(w: dict) -> None:
    print(f"\nWhen2Call, {w['n_items']:,} items offering all four actions:")
    print(
        f"  macro F1, four classes (perfect 75) {fmt(w['macro_f1_4'])}; three classes {fmt(w['macro_f1_3'])}"
    )
    print("  class F1: " + ", ".join(f"{k} {v:.3f}" for k, v in w["class_f1"].items()))
    print(f"  accuracy {fmt(w['accuracy'], True)}")
    print(
        f"  hallucination, {w['n_no_tools']} items with no tools: {fmt(w['hallucination'], True)}"
    )
    print("  gold \\ picked: " + "  ".join(f"{p:>13}" for p in [*WHEN2CALL_CLASSES, NONE]))
    for gold, row in w["confusion"].items():
        print(f"  {gold:14} " + "  ".join(f"{n:>13,}" for n in row.values()))
    print(
        "  paper (F1, hallucination): "
        + "; ".join(f"{k} {f} / {h:.1%}" for k, (f, h) in WHEN2CALL_REFERENCES.items())
    )
    print(
        f"  all {w['all_questions']['n']:,} questions: accuracy {fmt(w['all_questions']['accuracy'], True)}"
    )


def main(run: Path) -> None:
    results, rows_of = results_by_set(run / "test", test_sets())
    out = report(results, rows_of)
    print_report(out)
    (run / "test_report.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved {run / 'test_report.json'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
