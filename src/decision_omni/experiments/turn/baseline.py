"""Zero-shot baseline on Smart Turn "has the speaker finished?" questions (milestone 1).

Runs the frozen model on the sample in data/smart_turn/test_sample.jsonl, hearing each full clip,
and reports accuracy, AUC, Brier score, calibration error, how often unfinished clips are called
finished, and time per question. Each clip is asked two opposite questions: "Has the speaker
finished their turn?" and "Is the speaker going to say more?". A model without a lean towards Yes
or No gives Yes probabilities that add up to about 1.

Run from the repo root with `python -m decision_omni.experiments.turn.baseline` after
`decision_omni.data.smart_turn.sample`; per-clip results go to artifacts/baseline_smart_turn.jsonl.
Add `--float32` to run the body in float32 as well as the heads, with results in
artifacts/baseline_smart_turn_float32.jsonl.
"""

import json
import statistics
import sys
import time
from pathlib import Path

from ...model.decision_model import DecisionModel
from ...tools.metrics import auc, brier, calibration_error

MANIFEST = Path("data/smart_turn/test_sample.jsonl")
AUDIO_DIR = Path("data/smart_turn/test_sample")
OUT = Path("artifacts/baseline_smart_turn.jsonl")
SMART_TURN_SECONDS = 8  # Smart Turn only reads the last 8 s; longer clips are reported apart
DONE = "they have said everything they meant to say and are waiting for a reply"
NOT_DONE = "they stopped partway through and are about to say more"
FINISHED = {
    "type": "noul",
    "instructions": "Has the speaker finished their turn?",
    "criteria": {"true": DONE, "false": NOT_DONE},
}
MORE = {
    "type": "noul",
    "instructions": "Is the speaker going to say more?",
    "criteria": {"true": NOT_DONE, "false": DONE},
}


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def ask(model: DecisionModel, clip: dict, question: dict) -> tuple[float, float]:
    """P(Yes) and the seconds the request took."""
    start = time.perf_counter()
    request = {"audio": str(AUDIO_DIR / clip["audio"]), "questions": {"q": question}}
    p_yes = model.decide(request)["answers"]["q"]["noul"]
    return p_yes, time.perf_counter() - start


def evaluate(model: DecisionModel, clips: list[dict]) -> list[dict]:
    results = []
    for i, clip in enumerate(clips, 1):
        p_finished, seconds = ask(model, clip, FINISHED)
        p_more, _ = ask(model, clip, MORE)
        answer = "Yes" if clip["finished"] else "No"
        results.append(
            {
                **clip,
                "p_finished": p_finished,
                "p_more": p_more,
                "correct": (p_finished >= 0.5) == clip["finished"],
                "top_probability": max(p_finished, 1 - p_finished),
                "brier": brier({"Yes": p_finished, "No": 1 - p_finished}, answer),
                "request_seconds": seconds,
            }
        )
        if i % 100 == 0:
            print(f"  {i}/{len(clips)}", flush=True)
    return results


def mean(results: list[dict], key: str) -> float:
    return statistics.fmean(r[key] for r in results)


def report_groups(results: list[dict]) -> None:
    """Accuracy and AUC per source, and for clips Smart Turn would or wouldn't have cut."""
    groups = {
        source: [r for r in results if r["source"] == source]
        for source in sorted({r["source"] for r in results})
    }
    groups[f"up to {SMART_TURN_SECONDS} s"] = [
        r for r in results if r["seconds"] <= SMART_TURN_SECONDS
    ]
    groups[f"over {SMART_TURN_SECONDS} s"] = [
        r for r in results if r["seconds"] > SMART_TURN_SECONDS
    ]
    print(f"  {'group':<24}{'n':>5}{'accuracy':>10}{'AUC':>7}")
    for name, rows in groups.items():
        accuracy, area = mean(rows, "correct"), auc(rows, "p_finished", "finished")
        print(f"  {name:<24}{len(rows):>5}{accuracy:>10.1%}{area:>7.3f}")


def report(results: list[dict]) -> None:
    finished = [r for r in results if r["finished"]]
    unfinished = [r for r in results if not r["finished"]]
    commoner = max(len(finished), len(unfinished)) / len(results)
    print(f"accuracy                {mean(results, 'correct'):.1%}   commoner label {commoner:.1%}")
    print(f"  finished clips        {mean(finished, 'correct'):.1%} (n={len(finished)})")
    print(f"  unfinished clips      {mean(unfinished, 'correct'):.1%} (n={len(unfinished)})")
    print(f"cut off too early       {1 - mean(unfinished, 'correct'):.1%} of unfinished clips")
    print(f"AUC                     {auc(results, 'p_finished', 'finished'):.3f}")
    print(
        f"mean P(finished)        {mean(finished, 'p_finished'):.2f} on finished clips, "
        f"{mean(unfinished, 'p_finished'):.2f} on unfinished"
    )
    print(f"Brier score             {mean(results, 'brier'):.3f}   (always 0.5 scores 0.5)")
    print(f"calibration error       {calibration_error(results):.3f}")
    total = statistics.fmean(r["p_finished"] + r["p_more"] for r in results)
    contradicts = statistics.fmean(
        (r["p_finished"] >= 0.5) == (r["p_more"] >= 0.5) for r in results
    )
    print(f"P(finished) + P(more)   {total:.2f} on average   (1 without a lean towards Yes or No)")
    print(f"answers contradict      {contradicts:.1%}   (both questions Yes, or both No)")
    print(f"AUC, opposite question  {1 - auc(results, 'p_more', 'finished'):.3f}")
    report_groups(results)
    seconds = [r["request_seconds"] for r in results]
    print(
        f"time per question       median {statistics.median(seconds) * 1000:.0f} ms, "
        f"mean {statistics.fmean(seconds) * 1000:.0f} ms"
    )


def main(float32: bool = False) -> None:
    clips = load_manifest()
    model = DecisionModel.load("models/Qwen2.5-Omni-3B")
    if float32:
        model.float()  # converted on the GPU: loading straight into float32 peaks at 38 GB
    ask(model, clips[0], FINISHED)  # warm-up: the first request includes GPU setup
    results = evaluate(model, clips)
    report(results)
    out = OUT.with_stem(f"{OUT.stem}_float32") if float32 else OUT
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in results)


if __name__ == "__main__":
    main(float32="--float32" in sys.argv)
