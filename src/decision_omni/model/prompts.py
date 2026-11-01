"""Prompt text for each question type, and the answer codes read back for it."""

import json
from collections.abc import Sequence

from .schema import Choice, Noul, Question, Score

SYSTEM_PROMPT = (
    "You are a decision model. Read the input, then answer the question with a single "
    "answer code and nothing else."
)

CHOICE_CODES = [chr(ord("A") + i) for i in range(26)]
NOUL_CODES = ["Yes", "No"]
SCORE_CODES = [str(i) for i in range(10)]


def format_state(state: str | dict | list) -> str:
    return state if isinstance(state, str) else json.dumps(state, indent=2, ensure_ascii=False)


def choice_letters(n_options: int, letters: Sequence[str] | None = None) -> list[str]:
    """The letters that label a choice question's options, in order: A, B, C... unless given.
    Given letters must be distinct codes, one per option."""
    if letters is None:
        return CHOICE_CODES[:n_options]
    letters = list(letters)
    if len(letters) != n_options or len(set(letters)) != n_options:
        raise ValueError(f"need {n_options} distinct letters, got {letters}")
    if not set(letters) <= set(CHOICE_CODES):
        raise ValueError(f"letters must be A-Z, got {letters}")
    return letters


def question_text(question: Question, letters: Sequence[str] | None = None) -> str:
    """The question as prompt text. `letters` label a choice question's options (A, B, C... if
    not given); other question types ignore them."""
    match question:
        case Choice(instructions, criteria):
            options = [
                f"{letter}. {name}" + (f": {description}" if description else "")
                for letter, (name, description) in zip(
                    choice_letters(len(criteria), letters), criteria.items()
                )
            ]
            return (
                f"Question: {instructions}\n\nOptions:\n"
                + "\n".join(options)
                + "\n\nAnswer with the letter of the best option."
            )
        case Noul(instructions, true, false):
            meanings = ""
            if true or false:
                meanings = (
                    f"\nYes means: {true or 'it is true'}\nNo means: {false or 'it is false'}\n"
                )
            return f"Question: {instructions}\n{meanings}\nAnswer Yes or No."
        case Score(instructions, criteria) if len(criteria) > 2 and not any(criteria[1:-1]):
            # only the ends described: say the scale as people do (the user's choice, 2026-11-01)
            return (
                f"Question: {instructions}\n\nAnswer with a number from 0 ({criteria[0]}) "
                f"to {len(criteria) - 1} ({criteria[-1]})."
            )
        case Score(instructions, criteria):
            levels = [f"{level}. {description}" for level, description in enumerate(criteria)]
            return (
                f"Question: {instructions}\n\nLevels:\n"
                + "\n".join(levels)
                + "\n\nAnswer with the number of the level that fits best."
            )
