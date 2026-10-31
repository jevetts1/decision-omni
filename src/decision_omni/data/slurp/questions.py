"""Typed `choice` questions from SLURP split rows: what does the speaker want?

Each recording gets 4-8 options: intents, shuffled, then `none_of_these` last. Intents are
drawn in proportion to how often each is the answer in real train recordings, so answers and
distractors come from the same distribution and the option list alone gives no hint which one
is right. Synthetic recordings are left out of those counts: nine of their intents are never
said by a real speaker, so as options they would never be right. In 15% of questions the right
intent is left out and the answer is `none_of_these`. Each recording's question is seeded by its
audio path, so it never changes.

HELD_OUT_SCENARIO is left out of train and devel entirely, as answers and as options, to test
whether the trained head handles intents it never saw. Test keeps every scenario. Train keeps
real recordings only, for now.

Run from the repo root with `python -m decision_omni.data.slurp.questions` after
`decision_omni.data.slurp.split`; it writes one JSONL file per split to data/slurp/questions/.
"""

import json
import random
from collections import Counter
from pathlib import Path

from .load import SLURP_DIR
from .split import load_split

SEED = 0
INSTRUCTIONS = "What does the speaker want?"
NONE = "none_of_these"
MIN_OPTIONS, MAX_OPTIONS = 4, 8  # including none_of_these
NONE_RATE = 0.15
HELD_OUT_SCENARIO = "iot"


def scenario(intent: str) -> str:
    """Intents are `scenario_action`, and no scenario name contains an underscore."""
    return intent.split("_")[0]


def is_real(row: dict) -> bool:
    """Synthetic recordings have no speaker."""
    return row["speaker"] is not None


def answer_weights(rows: list[dict], held_out: str | None = None) -> dict[str, int]:
    """How often each intent is the answer in real recordings, leaving out a held-out scenario."""
    return dict(
        Counter(
            row["intent"] for row in rows if is_real(row) and scenario(row["intent"]) != held_out
        )
    )


def question_rows(name: str, rows: list[dict]) -> list[dict]:
    """The recordings of one split that get a question: test keeps all of them, train and devel
    only real recordings outside the held-out scenario."""
    if name == "test":
        return rows
    return [row for row in rows if is_real(row) and scenario(row["intent"]) != HELD_OUT_SCENARIO]


def sample_intents(weights: dict[str, int], k: int, rng: random.Random, exclude=()) -> list[str]:
    """k distinct intents, each drawn in proportion to its weight."""
    names = [name for name in weights if name not in exclude]
    chosen = []
    while len(chosen) < k:
        pick = rng.choices(names, [weights[name] for name in names])[0]
        if pick not in chosen:
            chosen.append(pick)
    return chosen


def intent_question(row: dict, weights: dict[str, int]) -> dict:
    rng = random.Random(f"{SEED}:{row['audio']}")
    n_intents = rng.randint(MIN_OPTIONS, MAX_OPTIONS) - 1
    if rng.random() < NONE_RATE:
        answer = NONE
        options = sample_intents(weights, n_intents, rng, exclude={row["intent"]})
    else:
        answer = row["intent"]
        options = sample_intents(weights, n_intents, rng)
        if answer not in options:
            options[rng.randrange(n_intents)] = answer
    rng.shuffle(options)
    criteria = {name: None for name in options + [NONE]}
    question = {"type": "choice", "instructions": INSTRUCTIONS, "criteria": criteria}
    return {**row, "question": question, "answer": answer}


def blind_baselines(questions: list[dict], weights: dict[str, int]) -> dict[str, float]:
    """Accuracy of guesses that never hear the audio. Well above chance means the option list
    gives the answer away."""

    def options(q):
        return [name for name in q["question"]["criteria"] if name != NONE]

    def crowded_scenario(q):
        counts = Counter(scenario(name) for name in options(q))
        return max(options(q), key=lambda name: (counts[scenario(name)], weights[name]))

    guesses = {
        "chance": lambda q: None,
        "most common intent": lambda q: max(options(q), key=weights.__getitem__),
        "most common intent in the most crowded scenario": crowded_scenario,
    }
    scores = {
        name: sum(guess(q) == q["answer"] for q in questions) / len(questions)
        for name, guess in guesses.items()
    }
    scores["chance"] = sum(1 / len(q["question"]["criteria"]) for q in questions) / len(questions)
    return scores


def summarise(questions: list[dict], weights: dict[str, int]) -> None:
    n_options = Counter(len(q["question"]["criteria"]) for q in questions)
    positions = Counter(
        list(q["question"]["criteria"]).index(q["answer"]) for q in questions if q["answer"] != NONE
    )
    none = sum(q["answer"] == NONE for q in questions) / len(questions)
    held_out_recordings = sum(scenario(q["intent"]) == HELD_OUT_SCENARIO for q in questions)
    held_out_options = sum(
        any(scenario(name) == HELD_OUT_SCENARIO for name in q["question"]["criteria"])
        for q in questions
    )
    print(f"  options per question: {dict(sorted(n_options.items()))}")
    print(f"  answer position (A=0), none excluded: {dict(sorted(positions.items()))}")
    print(f"  answer is none_of_these: {none:.1%}")
    print(
        f"  {HELD_OUT_SCENARIO} recordings: {held_out_recordings:,}; "
        f"questions with a {HELD_OUT_SCENARIO} option: {held_out_options:,}"
    )
    for name, score in blind_baselines(questions, weights).items():
        print(f"  blind '{name}': {score:.1%}")


def main(root: Path = SLURP_DIR) -> None:
    split = {name: load_split(name, root) for name in ("train", "devel", "test")}
    every = answer_weights(split["train"])
    seen = answer_weights(split["train"], HELD_OUT_SCENARIO)
    out = root / "questions"
    out.mkdir(exist_ok=True)
    for name, rows in split.items():
        weights = every if name == "test" else seen
        questions = [intent_question(row, weights) for row in question_rows(name, rows)]
        print(f"{name}: {len(questions):,} questions")
        summarise(questions, weights)
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)


if __name__ == "__main__":
    main()
