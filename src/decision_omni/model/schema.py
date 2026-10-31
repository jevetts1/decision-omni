"""Question types, parsed from Jev-format request dicts."""

from dataclasses import dataclass

MAX_CHOICE_OPTIONS = 26  # one letter code per option
MIN_SCORE_LEVELS = 2
MAX_SCORE_LEVELS = 10  # one digit code per level


@dataclass(frozen=True)
class Choice:
    instructions: str
    criteria: dict[str, str | None]  # option name -> description


@dataclass(frozen=True)
class Noul:
    instructions: str
    true: str | None = None
    false: str | None = None


@dataclass(frozen=True)
class Score:
    instructions: str
    criteria: list[str]  # level descriptions; the index is the level


Question = Choice | Noul | Score


def parse_question(raw: dict) -> Question:
    kind = raw.get("type")
    instructions = raw.get("instructions")
    if not instructions:
        raise ValueError("question needs `instructions`")
    criteria = raw.get("criteria")

    if kind == "choice":
        if not isinstance(criteria, dict) or not 2 <= len(criteria) <= MAX_CHOICE_OPTIONS:
            raise ValueError(f"choice needs 2-{MAX_CHOICE_OPTIONS} options in `criteria`")
        return Choice(instructions, dict(criteria))
    if kind == "noul":
        criteria = criteria or {}
        return Noul(instructions, criteria.get("true"), criteria.get("false"))
    if kind == "score":
        if (
            not isinstance(criteria, list)
            or not MIN_SCORE_LEVELS <= len(criteria) <= MAX_SCORE_LEVELS
        ):
            raise ValueError(
                f"score needs {MIN_SCORE_LEVELS}-{MAX_SCORE_LEVELS} levels in `criteria`"
            )
        return Score(instructions, list(criteria))
    raise ValueError(f"unknown question type: {kind!r}")
