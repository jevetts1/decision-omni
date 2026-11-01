"""What every source's choice questions share: how options are drawn, lettered and named.

A choice question offers 2-26 options, `none_of_these` last, labelled A, B, C... Distractors are
drawn in proportion to how often each intent is the answer, so the option list alone gives
little hint which one is right, and in NONE_RATE of questions the right intent is left out and
the answer is `none_of_these`. A renamed question keeps its intents, in option order, in
`intents`, and `option_intents` reads them. The source modules (`slurp/questions.py`,
`audio2tool/questions.py`) build questions from these pieces.
"""

import random
from collections import Counter

from ..model.prompts import CHOICE_CODES

SEED = 0
INSTRUCTIONS = "What does the speaker want?"
NONE = "none_of_these"
MAX_OPTIONS = len(CHOICE_CODES)  # including none_of_these; one letter per option, A-Z
NONE_RATE = 0.15

# How an option's name is written, from its lower-case words
FORMATS = {
    "snake": "_".join,
    "camel": lambda words: words[0] + "".join(word.capitalize() for word in words[1:]),
    "kebab": "-".join,
    "dotted": ".".join,
    "spaced": " ".join,
}
# How much each option says
DETAILS = ("name", "name and description", "description")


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
    """The intent behind each option, in order. A renamed question keeps them in `intents`;
    otherwise each option is named by its intent."""
    return question.get("intents") or list(question["question"]["criteria"])


def answer_letter(question: dict) -> str:
    return question["letters"][option_intents(question).index(question["answer"])]


def answer_rates(questions: list[dict]) -> dict[str, float]:
    """For each intent, how often it is the answer when it is shown."""
    shown, right = Counter(), Counter()
    for q in questions:
        for name in option_intents(q):
            shown[name] += 1
            right[name] += name == q["answer"]
    return {name: right[name] / shown[name] for name in shown}
