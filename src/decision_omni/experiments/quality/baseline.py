"""Zero-shot baseline on NISQA speech-quality ratings (milestone 1).

Asks every clip in the three public test sets to rate the overall quality of the speech on the
listeners' own five levels, then compares score + 1 with the MOS: Pearson correlation and RMSE,
per clip and per condition (the average over its clips). For the baseline table it also reports
accuracy, Brier score and calibration error against the MOS rounded to the nearest level. Each
clip is asked twice, with the levels in order and reversed; a model without position bias gives
the same score both ways.

Run from the repo root with `python -m decision_omni.experiments.quality.baseline`; per-clip results
go to artifacts/baseline_nisqa.jsonl.
"""

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from ...data.nisqa.load import NISQA_DIR, TEST_SETS, load_clips
from ...model.decision_model import DecisionModel
from ...tools.metrics import brier, calibration_error, pearson, rmse

OUT = Path("artifacts/baseline_nisqa.jsonl")
LEVELS = ["Bad", "Poor", "Fair", "Good", "Excellent"]  # MOS 1-5 is level + 1
INSTRUCTIONS = "How would you rate the overall quality of this speech?"
QUESTION = {"type": "score", "instructions": INSTRUCTIONS, "criteria": LEVELS}
REVERSED = {"type": "score", "instructions": INSTRUCTIONS, "criteria": LEVELS[::-1]}


def ask(model: DecisionModel, clip: dict, question: dict) -> tuple[list[float], float]:
    """Probability per level, in the question's order, and the seconds the request took."""
    start = time.perf_counter()
    request = {"audio": str(NISQA_DIR / clip["audio"]), "questions": {"q": question}}
    probabilities = model.decide(request)["answers"]["q"]["probabilities"]
    return probabilities, time.perf_counter() - start


def expected_mos(probabilities: list[float]) -> float:
    """Score + 1: the probability-weighted level, moved onto the 1-5 MOS scale."""
    return sum(level * p for level, p in enumerate(probabilities)) + 1


def nearest_level(mos: float) -> int:
    """MOS rounded to the nearest level (halves up), as a level index 0-4."""
    return int(mos + 0.5) - 1


def evaluate(model: DecisionModel, clips: list[dict]) -> list[dict]:
    results = []
    for i, clip in enumerate(clips, 1):
        probabilities, seconds = ask(model, clip, QUESTION)
        reversed_probabilities, _ = ask(model, clip, REVERSED)
        reversed_probabilities = reversed_probabilities[::-1]  # back to Bad ... Excellent
        top = max(range(len(LEVELS)), key=probabilities.__getitem__)
        label = nearest_level(clip["mos"])
        results.append(
            {
                **clip,
                "probabilities": probabilities,
                "predicted_mos": expected_mos(probabilities),
                "reversed_predicted_mos": expected_mos(reversed_probabilities),
                "top": top,
                "reversed_top": max(range(len(LEVELS)), key=reversed_probabilities.__getitem__),
                "top_probability": probabilities[top],
                "correct": top == label,
                "within_one": abs(top - label) <= 1,
                "brier": brier(dict(zip(LEVELS, probabilities)), LEVELS[label]),
                "request_seconds": seconds,
            }
        )
        if i % 100 == 0:
            print(f"  {i}/{len(clips)}", flush=True)
    return results


def by_condition(results: list[dict]) -> list[dict]:
    """One row per condition: its clips' predicted MOS and MOS, each averaged."""
    groups = defaultdict(list)
    for r in results:
        groups[r["set"], r["condition"]].append(r)
    return [
        {
            "set": key[0],
            "predicted_mos": statistics.fmean(r["predicted_mos"] for r in rows),
            "mos": statistics.fmean(r["mos"] for r in rows),
        }
        for key, rows in groups.items()
    ]


def fit_line(name: str, rows: list[dict]) -> str:
    """PCC and RMSE against MOS, beside the blind RMSE (always the average MOS)."""
    blind = statistics.pstdev(r["mos"] for r in rows)
    return (
        f"  {name:<26}{len(rows):>5}{pearson(rows, 'predicted_mos', 'mos'):>7.3f}"
        f"{rmse(rows, 'predicted_mos', 'mos'):>7.3f}{blind:>8.3f}"
    )


def report(results: list[dict]) -> None:
    def mean(key, rows=results):
        return statistics.fmean(r[key] for r in rows)

    conditions = by_condition(results)
    print(f"  {'':<26}{'n':>5}{'PCC':>7}{'RMSE':>7}{'blind':>8}")
    print(fit_line("per clip", results))
    print(fit_line("per condition", conditions))
    for name in TEST_SETS:
        print(fit_line(f"  {name} clips", [r for r in results if r["set"] == name]))
        print(fit_line(f"  {name} conds", [r for r in conditions if r["set"] == name]))
    print(
        f"mean predicted MOS      {mean('predicted_mos'):.2f}   (mean MOS {mean('mos'):.2f}); "
        f"spread {statistics.pstdev(r['predicted_mos'] for r in results):.2f} "
        f"(MOS {statistics.pstdev(r['mos'] for r in results):.2f})"
    )
    print(f"accuracy                {mean('correct'):.1%}   top level = MOS rounded to a level")
    print(f"  within one level      {mean('within_one'):.1%}")
    print(f"Brier score             {mean('brier'):.3f}")
    print(f"calibration error       {calibration_error(results):.3f}")
    changed = statistics.fmean(r["top"] != r["reversed_top"] for r in results)
    shift = statistics.fmean(r["reversed_predicted_mos"] - r["predicted_mos"] for r in results)
    gap = statistics.fmean(abs(r["reversed_predicted_mos"] - r["predicted_mos"]) for r in results)
    print(f"levels reversed         top level changed {changed:.1%}")
    print(f"  predicted MOS moves   {gap:.2f} on average; reversed minus in order {shift:+.2f}")
    print(f"  PCC with reversed     {pearson(results, 'reversed_predicted_mos', 'mos'):.3f}")
    seconds = [r["request_seconds"] for r in results]
    print(
        f"time per question       median {statistics.median(seconds) * 1000:.0f} ms, "
        f"mean {statistics.fmean(seconds) * 1000:.0f} ms"
    )


def main() -> None:
    clips = load_clips()
    model = DecisionModel.load("models/Qwen2.5-Omni-3B")
    ask(model, clips[0], QUESTION)  # warm-up: the first request includes GPU setup
    results = evaluate(model, clips)
    report(results)
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in results)


if __name__ == "__main__":
    main()
