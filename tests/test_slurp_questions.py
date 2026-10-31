from decision_omni.data.slurp.questions import (
    MAX_OPTIONS,
    MIN_OPTIONS,
    NONE,
    intent_question,
)
from decision_omni.model.schema import parse_question

WEIGHTS = {f"scenario{i}_action{j}": 10 + i for i in range(6) for j in range(3)}
ROWS = [
    {"audio": f"slurp_real/{n}.flac", "intent": f"scenario{n % 6}_action{n % 3}"}
    for n in range(2000)
]
QUESTIONS = [intent_question(row, WEIGHTS) for row in ROWS]


def test_answer_is_an_option_and_none_is_last():
    for q in QUESTIONS:
        options = list(q["question"]["criteria"])
        assert MIN_OPTIONS <= len(options) <= MAX_OPTIONS
        assert options[-1] == NONE and q["answer"] in options


def test_none_answers_leave_the_right_intent_out():
    none = [q for q in QUESTIONS if q["answer"] == NONE]
    assert 0.12 < len(none) / len(QUESTIONS) < 0.18
    assert all(q["intent"] not in q["question"]["criteria"] for q in none)


def test_question_is_fixed_per_recording():
    assert intent_question(ROWS[0], WEIGHTS) == QUESTIONS[0]


def test_question_parses_as_a_choice():
    assert parse_question(QUESTIONS[0]["question"]).instructions == "What does the speaker want?"
