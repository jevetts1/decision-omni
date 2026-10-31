from decision_omni.data.slurp.questions import (
    HELD_OUT_SCENARIO,
    MAX_OPTIONS,
    NONE,
    answer_weights,
    intent_question,
    option_count,
    question_rows,
)
from decision_omni.model.schema import parse_question

WEIGHTS = {f"scenario{i}_action{j}": 10 + i for i in range(10) for j in range(3)}
ROWS = [
    {"audio": f"slurp_real/{n}.flac", "intent": f"scenario{n % 10}_action{n % 3}"}
    for n in range(2000)
]
QUESTIONS = [intent_question(row, WEIGHTS, option_count(row, 2, MAX_OPTIONS)) for row in ROWS]


def test_answer_is_an_option_and_none_is_last():
    for q in QUESTIONS:
        options = list(q["question"]["criteria"])
        assert options[-1] == NONE and q["answer"] in options


def test_option_counts_cover_the_range():
    counts = {len(q["question"]["criteria"]) for q in QUESTIONS}
    assert counts == set(range(2, MAX_OPTIONS + 1))


def test_none_answers_leave_the_right_intent_out():
    none = [q for q in QUESTIONS if q["answer"] == NONE]
    assert 0.12 < len(none) / len(QUESTIONS) < 0.18
    assert all(q["intent"] not in q["question"]["criteria"] for q in none)


def test_longer_lists_keep_the_answer_and_every_option():
    for row in ROWS[:100]:
        shorter = intent_question(row, WEIGHTS, 4)
        for n in (8, 16, 26):
            longer = intent_question(row, WEIGHTS, n)
            assert len(longer["question"]["criteria"]) == n
            assert longer["answer"] == shorter["answer"]
            assert set(shorter["question"]["criteria"]) <= set(longer["question"]["criteria"])
            shorter = longer


def test_question_is_fixed_per_recording():
    n = len(QUESTIONS[0]["question"]["criteria"])
    assert intent_question(ROWS[0], WEIGHTS, n) == QUESTIONS[0]


def test_question_parses_as_a_choice():
    assert parse_question(QUESTIONS[0]["question"]).instructions == "What does the speaker want?"


SPLIT_ROWS = [
    {"intent": f"{HELD_OUT_SCENARIO}_coffee", "speaker": "FE-1"},
    {"intent": "play_music", "speaker": "FE-1"},
    {"intent": "play_music", "speaker": None},
    {"intent": "general_affirm", "speaker": None},
]


def test_weights_count_real_recordings_outside_the_held_out_scenario():
    assert answer_weights(SPLIT_ROWS) == {f"{HELD_OUT_SCENARIO}_coffee": 1, "play_music": 1}
    assert answer_weights(SPLIT_ROWS, HELD_OUT_SCENARIO) == {"play_music": 1}


def test_only_test_keeps_the_held_out_scenario_and_synthetic_recordings():
    assert question_rows("test", SPLIT_ROWS) == SPLIT_ROWS
    for name in ("train", "devel"):
        assert question_rows(name, SPLIT_ROWS) == [SPLIT_ROWS[1]]
