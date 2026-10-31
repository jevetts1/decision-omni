"""Zero-shot baseline on SLURP intent questions (milestone 1).

Runs the frozen model on a fixed sample of test questions from data/slurp/questions/ and reports
accuracy, Brier score, calibration error, position bias and time per question. Each question is
asked twice: as generated, and with its intents rotated one place (none_of_these stays last). A
model without position bias picks the same option both times.

Run from the repo root with `python -m decision_omni.experiments.choice.baseline`; per-question
results go to artifacts/baseline_slurp.jsonl.
"""

import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from ...data.slurp.questions import NONE
from ...model.decision_model import DecisionModel
from ...tools.metrics import brier, calibration_error

QUESTIONS = Path("data/slurp/questions/test.jsonl")
AUDIO_DIR = Path("data/slurp/audio")


def audio_path(row: dict) -> Path:
    """A question's audio file: under the row's own `audio_dir` if it has one (the user's takes),
    otherwise under SLURP's audio folder."""
    return Path(row.get("audio_dir", AUDIO_DIR)) / row["audio"]


OUT = Path("artifacts/baseline_slurp.jsonl")
SAMPLE_SIZE = 500
SEED = 0


def sample_questions(n: int = SAMPLE_SIZE, path: Path = QUESTIONS) -> list[dict]:
    with open(path) as f:
        questions = [json.loads(line) for line in f]
    return random.Random(SEED).sample(questions, n)


def rotated(question: dict) -> dict:
    """The same question with its intents moved one place up; none_of_these stays last."""
    *intents, last = question["criteria"]
    order = intents[1:] + intents[:1] + [last]
    return {**question, "criteria": {name: question["criteria"][name] for name in order}}


def ask(model: DecisionModel, row: dict, question: dict) -> tuple[dict[str, float], float]:
    """Option probabilities, in the question's order, and the seconds the request took."""
    start = time.perf_counter()
    request = {"audio": str(audio_path(row)), "questions": {"intent": question}}
    probabilities = model.decide(request)["answers"]["intent"]["probabilities"]
    return probabilities, time.perf_counter() - start


def evaluate(model: DecisionModel, rows: list[dict]) -> list[dict]:
    results = []
    for i, row in enumerate(rows, 1):
        probabilities, seconds = ask(model, row, row["question"])
        rotated_probabilities, _ = ask(model, row, rotated(row["question"]))
        top = max(probabilities, key=probabilities.get)
        results.append(
            {
                "audio": row["audio"],
                "sentence": row["sentence"],
                "answer": row["answer"],
                "unseen_speaker": row["unseen_speaker"],
                "probabilities": probabilities,
                "top": top,
                "top_probability": probabilities[top],
                "correct": top == row["answer"],
                "brier": brier(probabilities, row["answer"]),
                "rotated_top": max(rotated_probabilities, key=rotated_probabilities.get),
                "answer_position": list(probabilities).index(row["answer"]),
                "top_position": list(probabilities).index(top),
                "seconds": seconds,
            }
        )
        if i % 50 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
    return results


def accuracy(results: list[dict]) -> str:
    return f"{statistics.fmean(r['correct'] for r in results):.1%} (n={len(results)})"


def report(results: list[dict]) -> None:
    def where(test):
        return [r for r in results if test(r)]

    chance = statistics.fmean(1 / len(r["probabilities"]) for r in results)
    print(f"accuracy                {accuracy(results)}   chance {chance:.1%}")
    print(f"  answer is an intent   {accuracy(where(lambda r: r['answer'] != NONE))}")
    print(f"  answer is none        {accuracy(where(lambda r: r['answer'] == NONE))}")
    print(f"  seen speakers         {accuracy(where(lambda r: not r['unseen_speaker']))}")
    print(f"  unseen speakers       {accuracy(where(lambda r: r['unseen_speaker']))}")
    print(f"Brier score             {statistics.fmean(r['brier'] for r in results):.3f}")
    print(f"mean top probability    {statistics.fmean(r['top_probability'] for r in results):.1%}")
    print(f"calibration error       {calibration_error(results):.3f}")
    changed = statistics.fmean(r["top"] != r["rotated_top"] for r in results)
    print(f"answer changed by rotating the options: {changed:.1%}")
    picked, right = (
        Counter(r["top_position"] for r in results),
        Counter(r["answer_position"] for r in results),
    )
    print("position  " + "  ".join(f"{chr(65 + i)}" + " " * 4 for i in range(8)))
    print("picked    " + "  ".join(f"{picked[i]:<5}" for i in range(8)))
    print("right     " + "  ".join(f"{right[i]:<5}" for i in range(8)))
    seconds = [r["seconds"] for r in results]
    print(
        f"time per question       median {statistics.median(seconds) * 1000:.0f} ms, "
        f"mean {statistics.fmean(seconds) * 1000:.0f} ms"
    )
    print(
        "most common wrong picks:",
        Counter(r["top"] for r in results if not r["correct"]).most_common(5),
    )


def main() -> None:
    rows = sample_questions()
    model = DecisionModel.load("models/Qwen2.5-Omni-3B")
    ask(model, rows[0], rows[0]["question"])  # warm-up: the first request includes GPU setup
    results = evaluate(model, rows)
    report(results)
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in results)


if __name__ == "__main__":
    main()
