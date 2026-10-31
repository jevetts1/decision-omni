"""Prompt text for each question type, and the answer codes read back for it."""

import json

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


def question_text(question: Question) -> str:
    match question:
        case Choice(instructions, criteria):
            options = [
                f"{code}. {name}" + (f": {description}" if description else "")
                for code, (name, description) in zip(CHOICE_CODES, criteria.items())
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
        case Score(instructions, criteria):
            levels = [f"{level}. {description}" for level, description in enumerate(criteria)]
            return (
                f"Question: {instructions}\n\nLevels:\n"
                + "\n".join(levels)
                + "\n\nAnswer with the number of the level that fits best."
            )
