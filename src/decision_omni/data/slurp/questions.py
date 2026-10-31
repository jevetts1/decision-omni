"""Typed `choice` questions from SLURP split rows: what does the speaker want?

Each recording gets a list of intents, shuffled, then `none_of_these` last: 2-26 options in train
and devel, so every answer code A-Z gets trained, and 4-8 in test. Intents are drawn in
proportion to how often each is the answer in real train recordings, so answers and distractors
come from the same distribution and the option list alone gives little hint which one is right.
Synthetic recordings are left out of those counts: nine of their intents are never said by a
real speaker, so as options they would never be right. In 15% of questions the right intent is
left out and the answer is `none_of_these`.

Everything is seeded by the recording's audio path. Whether the answer is `none_of_these` and
the order its distractors are drawn in depend only on the recording, and the number of options
has a seed of its own, so a longer list for the same recording keeps every option of a shorter
one. The length test uses this: the 500 baseline test recordings, each asked with 4, 8, 16 and
26 options, and with 8 options again under random letters.

Each question row also stores the letters that label its options (`letters`): A, B, C..., as
`decide()` does. Random letters (distinct letters drawn at random from A-Z, so every answer code
is trained equally) were tried for train and devel and dropped: the frozen model reads A, B, C
about 10 points better, and a head trained on random letters didn't carry over to A, B, C.

HELD_OUT_SCENARIO is left out of train and devel entirely, as answers and as options, to test
whether the trained head handles intents it never saw. Test keeps every scenario. Train keeps
real recordings only, for now.

Run from the repo root with `python -m decision_omni.data.slurp.questions` after
`decision_omni.data.slurp.split`; it writes one JSONL file per split, plus length_test.jsonl, to
data/slurp/questions/.
"""

import json
import random
from collections import Counter
from pathlib import Path

from ...model.prompts import CHOICE_CODES
from .load import SLURP_DIR
from .split import load_split

SEED = 0
INSTRUCTIONS = "What does the speaker want?"
NONE = "none_of_these"
MAX_OPTIONS = len(CHOICE_CODES)  # including none_of_these; one letter per option, A-Z
OPTION_RANGES = {"train": (2, MAX_OPTIONS), "devel": (2, MAX_OPTIONS), "test": (4, 8)}
RANDOM_LETTERS = {"train": False, "devel": False, "test": False}
NONE_RATE = 0.15
HELD_OUT_SCENARIO = "iot"
LENGTH_TEST_SIZE = 500  # the same recordings as experiments.choice.baseline.sample_questions()
LENGTH_TEST = [
    (4, False),
    (8, False),
    (16, False),
    (26, False),
    (8, True),
]  # options, random letters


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
    """k distinct intents in the order drawn. Each draw is in proportion to weight among the
    intents not drawn yet, so the first j of them are themselves a draw of j."""
    names = [name for name in weights if name not in exclude]
    if k > len(names):
        raise ValueError(f"asked for {k} intents, only {len(names)} to draw from")
    chosen = []
    for _ in range(k):
        pick = rng.choices(names, [weights[name] for name in names])[0]
        names.remove(pick)
        chosen.append(pick)
    return chosen


def option_count(row: dict, low: int, high: int) -> int:
    """How many options a recording's question gets, from a seed of its own, so the range
    changes nothing else about the question."""
    return random.Random(f"{SEED}:{row['audio']}:options").randint(low, high)


def intent_question(row: dict, weights: dict[str, int], n_options: int) -> dict:
    """The recording's question with `n_options` options, none_of_these included."""
    rng = random.Random(f"{SEED}:{row['audio']}")
    answer = NONE if rng.random() < NONE_RATE else row["intent"]
    distractors = sample_intents(weights, MAX_OPTIONS - 1, rng, exclude={row["intent"]})
    if answer == NONE:
        intents = distractors[: n_options - 1]
    else:
        intents = distractors[: n_options - 2] + [answer]
    rng.shuffle(intents)
    criteria = {name: None for name in intents + [NONE]}
    question = {"type": "choice", "instructions": INSTRUCTIONS, "criteria": criteria}
    return {**row, "question": question, "answer": answer}


def with_letters(question: dict, at_random: bool) -> dict:
    """The question with the letters that label its options: A, B, C... in order, or distinct
    letters drawn at random from A-Z in random order. In training, random letters use every
    answer code equally and tie no letter to a position or to none_of_these."""
    n = len(question["question"]["criteria"])
    if at_random:
        letters = random.Random(f"{SEED}:{question['audio']}:letters:{n}").sample(CHOICE_CODES, n)
    else:
        letters = CHOICE_CODES[:n]
    return {**question, "letters": letters}


def option_intents(question: dict) -> list[str]:
    """The intent behind each option, in order. A renamed question (`names.renamed`) keeps them in
    `intents`; otherwise each option is named by its intent."""
    return question.get("intents") or list(question["question"]["criteria"])


def answer_letter(question: dict) -> str:
    return question["letters"][option_intents(question).index(question["answer"])]


def length_test(test_rows: list[dict], weights: dict[str, int]) -> list[dict]:
    """The baseline's test recordings, each asked once per version in LENGTH_TEST."""
    rows = random.Random(SEED).sample(test_rows, LENGTH_TEST_SIZE)
    return [
        with_letters(intent_question(row, weights, n), at_random)
        for row in rows
        for n, at_random in LENGTH_TEST
    ]


def answer_rates(questions: list[dict]) -> dict[str, float]:
    """For each intent, how often it is the answer when it is shown."""
    shown, right = Counter(), Counter()
    for q in questions:
        for name in option_intents(q):
            shown[name] += 1
            right[name] += name == q["answer"]
    return {name: right[name] / shown[name] for name in shown}


def blind_baselines(
    questions: list[dict], weights: dict[str, int], rates: dict[str, float]
) -> dict[str, float]:
    """Accuracy of guesses that never hear the audio. Well above chance means the option list
    gives the answer away. `rates` come from the train questions: the most a head could learn
    from option names alone."""

    def options(q):
        return [name for name in option_intents(q) if name != NONE]

    def crowded_scenario(q):
        counts = Counter(scenario(name) for name in options(q))
        return max(options(q), key=lambda name: (counts[scenario(name)], weights[name]))

    guesses = {
        "chance": lambda q: None,
        "most common intent": lambda q: max(options(q), key=weights.__getitem__),
        "most common intent in the most crowded scenario": crowded_scenario,
        "answer rate per intent, learned from train": lambda q: max(
            options(q), key=lambda name: rates.get(name, 0)
        ),
    }
    scores = {
        name: sum(guess(q) == q["answer"] for q in questions) / len(questions)
        for name, guess in guesses.items()
    }
    scores["chance"] = sum(1 / len(q["question"]["criteria"]) for q in questions) / len(questions)
    return scores


def summarise(questions: list[dict], weights: dict[str, int], rates: dict[str, float]) -> None:
    n_options = Counter(len(q["question"]["criteria"]) for q in questions)
    none = sum(q["answer"] == NONE for q in questions) / len(questions)
    held_out_recordings = sum(scenario(q["intent"]) == HELD_OUT_SCENARIO for q in questions)
    held_out_options = sum(
        any(scenario(name) == HELD_OUT_SCENARIO for name in option_intents(q)) for q in questions
    )
    print(f"  options per question: {min(n_options)}-{max(n_options)}")
    print(f"  answer is none_of_these: {none:.1%}")
    print(
        f"  {HELD_OUT_SCENARIO} recordings: {held_out_recordings:,}; "
        f"questions with a {HELD_OUT_SCENARIO} option: {held_out_options:,}"
    )
    letters = Counter(answer_letter(q) for q in questions)
    shares = {letter: letters[letter] / len(questions) for letter in CHOICE_CODES}
    print(
        f"  answer letter: A {shares['A']:.1%}, Z {shares['Z']:.1%}, "
        f"range {min(shares.values()):.1%}-{max(shares.values()):.1%}"
    )
    scores = blind_baselines(questions, weights, rates)
    print("  blind: " + ", ".join(f"{name} {score:.1%}" for name, score in scores.items()))


def main(root: Path = SLURP_DIR) -> None:
    split = {name: load_split(name, root) for name in ("train", "devel", "test")}
    every = answer_weights(split["train"])
    seen = answer_weights(split["train"], HELD_OUT_SCENARIO)
    weights = {"train": seen, "devel": seen, "test": every, "length_test": every}
    questions = {
        name: [
            with_letters(
                intent_question(row, weights[name], option_count(row, *OPTION_RANGES[name])),
                RANDOM_LETTERS[name],
            )
            for row in question_rows(name, rows)
        ]
        for name, rows in split.items()
    }
    questions["length_test"] = length_test(split["test"], every)
    rates = answer_rates(questions["train"])
    out = root / "questions"
    out.mkdir(exist_ok=True)
    for name, rows in questions.items():
        print(f"{name}: {len(rows):,} questions")
        summarise(rows, weights[name], rates)
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
    for n, at_random in LENGTH_TEST:
        print(f"length_test, {n} options, letters {'at random' if at_random else 'in order'}:")
        version = [
            q
            for q in questions["length_test"]
            if len(q["question"]["criteria"]) == n
            and (q["letters"] != CHOICE_CODES[:n]) == at_random
        ]
        summarise(version, every, rates)


if __name__ == "__main__":
    main()
