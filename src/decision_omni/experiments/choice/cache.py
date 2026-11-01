"""Hidden states from the frozen model for SLURP questions, to train the choice head on (milestone 3).

The choice head reads the language model's last position. That depends on the question's text
(its options, their order and their letters), so unlike the "finished?" vectors it takes one
forward pass per question, not per clip. The body is frozen, so each pass is done once and saved:
`hidden`, the 2048 numbers the head reads, in float32 (the body's bfloat16 values, exactly), and
`letters`, the question's letters, so vectors cached for other letters can't be mistaken for these.

Sets, built from data/slurp/questions/ by `question_set`:
- train: 20,000 train questions, the same share of each intent (seed 0);
- devel: every devel question;
- test, test_rotated: the 500 baseline test questions (`baseline.sample_questions()`), as
  generated and with their intents rotated one place;
- test_renamed: the same 500 questions with their options renamed using only the names held out
  of training (`slurp.names`);
- test_kind: 100 test recordings of each kind of request (800, outside `iot`), each asked for its
  kind, a grouping no run trains on (`slurp.regroup`);
- devel_check: 2,000 devel questions, the same share of each intent (seed 0), where each model's
  action threshold is chosen (`evaluate.py`, selective prediction);
- iot: every test question about a recording from the held-out scenario;
- length_test: the 500 baseline recordings with 4, 8, 16 and 26 options, and with 8 under random
  letters.

Run from the repo root with `python -m decision_omni.experiments.choice.cache [set ...]`, every set
if none is given, smallest first. Vectors go to data/slurp/vectors/<set>/, one file per 1,000
questions; a rerun skips files already written. After caching test, the saved vectors through
the head are checked against `decide()`.
"""

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ...data.own.choice import OUT as OWN_QUESTIONS
from ...data.own.choice import OUT_26 as OWN_QUESTIONS_26
from ...data.slurp.load import SLURP_DIR
from ...data.slurp.names import renamed
from ...data.slurp.questions import HELD_OUT_SCENARIO, scenario
from ...data.slurp.regroup import kind_test
from ...model.decision_model import DecisionModel, load_audio
from ...model.schema import parse_question
from ...tools.vectors import CHUNK, load_vectors, save_chunk
from .baseline import ask, audio_path, rotated, sample_questions

QUESTIONS_DIR = SLURP_DIR / "questions"
VECTORS_DIR = SLURP_DIR / "vectors"  # from the frozen body
LORA_VECTORS_DIR = SLURP_DIR / "vectors_lora"  # from the body with LoRA (train_lora.py)
LORA_RENAMED_VECTORS_DIR = SLURP_DIR / "vectors_lora_renamed"  # train_lora.py --renamed
LORA_REGROUPED_VECTORS_DIR = SLURP_DIR / "vectors_lora_regrouped"  # train_lora.py --regrouped
MODEL_DIR = "models/Qwen2.5-Omni-3B"
TRAIN_SIZE = 20_000
DEVEL_CHECK_SIZE = 2000
SEED = 0
SETS = [
    *("test", "test_rotated", "test_renamed", "test_kind", "devel_check", "length_test", "iot"),
    *("devel", "train"),
]
CHECKED = 20  # test questions compared with decide()


def load_questions(name: str) -> list[dict]:
    with open(QUESTIONS_DIR / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def stratified_by_intent(rows: list[dict], n: int) -> list[dict]:
    """The same fraction of each intent's questions, drawn with a fixed seed, in file order."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["intent"]].append(row["audio"])
    rng = random.Random(SEED)
    fraction = n / len(rows)
    chosen = {
        audio
        for intent in sorted(groups)
        for audio in rng.sample(groups[intent], round(fraction * len(groups[intent])))
    }
    return [row for row in rows if row["audio"] in chosen]


def question_set(name: str) -> list[dict]:
    match name:
        case "train":
            return stratified_by_intent(load_questions("train"), TRAIN_SIZE)
        case "devel" | "length_test":
            return load_questions(name)
        case "devel_check":
            return stratified_by_intent(load_questions("devel"), DEVEL_CHECK_SIZE)
        case "test":
            return sample_questions()
        case "test_rotated":
            return [{**row, "question": rotated(row["question"])} for row in sample_questions()]
        case "test_renamed":
            return [renamed(row, held_out=True) for row in sample_questions()]
        case "test_kind":
            return kind_test(load_questions("test"))
        case "iot":
            return [
                row
                for row in load_questions("test")
                if scenario(row["intent"]) == HELD_OUT_SCENARIO
            ]
        case "own" | "own_26":
            with open(OWN_QUESTIONS if name == "own" else OWN_QUESTIONS_26) as f:
                return [json.loads(line) for line in f]
    raise ValueError(f"unknown set: {name!r}")


@torch.inference_mode()
def question_vector(model: DecisionModel, row: dict) -> dict[str, np.ndarray]:
    """The hidden state the choice head reads for one question: [2048]."""
    inputs = model.inputs(
        parse_question(row["question"]),
        audio=load_audio(audio_path(row)),
        letters=row["letters"],
    )
    hidden = model.body(**inputs).last_hidden_state[0, -1]
    return {"hidden": hidden.float().cpu().numpy(), "letters": np.array("".join(row["letters"]))}


def cache(model: DecisionModel, name: str, root: Path = VECTORS_DIR) -> None:
    rows = question_set(name)
    print(f"{name}: {len(rows):,} questions", flush=True)
    for start in range(0, len(rows), CHUNK):
        path = root / name / f"{start:05d}.npz"
        if path.exists():
            continue
        began = time.perf_counter()
        chunk = rows[start : start + CHUNK]
        vectors = [question_vector(model, row) for row in chunk]
        save_chunk(path, [row["audio"] for row in chunk], vectors)
        seconds = (time.perf_counter() - began) / len(chunk)
        options = np.mean([len(row["question"]["criteria"]) for row in chunk])
        print(
            f"  {start + len(chunk):,}/{len(rows):,}  {seconds * 1000:.0f} ms per question, "
            f"{options:.1f} options on average",
            flush=True,
        )


@torch.inference_mode()
def check(model: DecisionModel, n: int = CHECKED, root: Path = VECTORS_DIR) -> float:
    """Largest difference between the saved test vectors through the head and `decide()`."""
    rows = question_set("test")[:n]
    hidden = torch.from_numpy(load_vectors("test", root)["hidden"][:n]).to(model.device)
    worst = 0.0
    for row, h in zip(rows, hidden):
        codes = range(len(row["question"]["criteria"]))
        saved = model.heads["choice"](h[None], codes).softmax(-1)[0].tolist()
        fresh, _ = ask(model, row, row["question"])
        worst = max(worst, max(abs(a - b) for a, b in zip(saved, fresh.values())))
    return worst


def main(names: list[str]) -> None:
    model = DecisionModel.load(MODEL_DIR)
    for name in names:
        cache(model, name)
        if name == "test":
            print(f"check against decide(): largest difference {check(model):.1e}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or SETS)
