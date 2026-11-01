import pytest

from decision_omni.data.noul import balanced, blind_scores, option_text
from decision_omni.data.slurp.names import DESCRIPTIONS, NAMES
from decision_omni.data.slurp.noul import (
    BLURS,
    GROUPS,
    LEFT_OUT,
    NO_ARGUMENTS,
    argument_question,
    askable_groups,
    check_types,
    groups_said,
    intent_question,
    intent_questions,
)
from decision_omni.data.slurp.questions import HELD_OUT_SCENARIO, scenario
from decision_omni.model.prompts import question_text
from decision_omni.model.schema import Noul, parse_question

WEIGHTS = {
    "alarm_set": 30,
    "play_music": 50,
    "weather_query": 40,
    "qa_maths": 10,
    "calendar_set": 25,
    "email_sendemail": 20,
}
IOT_WEIGHTS = {"iot_hue_lightoff": 30, "iot_hue_lighton": 10, "iot_coffee": 20, "iot_cleaning": 15}
ROWS = [
    {
        "slurp_id": n // 4,
        "audio": f"slurp_real/{n}.flac",
        "speaker": "FE-1",
        "sentence": "wake me up at seven",
        "intent": list(WEIGHTS)[n % len(WEIGHTS)],
    }
    for n in range(3000)
]
QUESTIONS = intent_questions(ROWS, WEIGHTS, "train")


def texts(intent: str, held_out: bool) -> list[str]:
    """Every way an intent can be named, lower-cased, words only."""
    side = 1 if held_out else 0
    return [text.lower().rstrip(".") for text in NAMES[intent][side] + DESCRIPTIONS[intent][side]]


def words_of(instructions: str) -> str:
    return instructions.lower().replace("_", " ").replace("-", " ").replace(".", " ")


def test_yes_asks_about_the_recordings_intent_and_no_about_another():
    for q in QUESTIONS:
        assert q["answer"] == (q["asked"] == q["intent"])
        assert q["asked"] in WEIGHTS


def test_about_half_are_yes_before_balancing():
    yes = sum(q["answer"] for q in QUESTIONS) / len(QUESTIONS)
    assert 0.46 < yes < 0.54


def test_distractors_follow_the_answer_weights():
    no = [q["asked"] for q in QUESTIONS if not q["answer"]]
    assert no.count("play_music") > no.count("qa_maths") * 3


def test_the_question_names_the_asked_intent_from_the_right_pool():
    for q in QUESTIONS[:300]:
        said = words_of(q["question"]["instructions"]).replace(" ", "")
        options = [t.replace(" ", "").replace("-", "") for t in texts(q["asked"], held_out=False)]
        assert any(option.replace("'", "") in said.replace("'", "") for option in options), q
    test = intent_questions(ROWS[:300], WEIGHTS, "test")
    for q in test:
        said = words_of(q["question"]["instructions"]).replace(" ", "")
        options = [t.replace(" ", "").replace("-", "") for t in texts(q["asked"], held_out=True)]
        assert any(option.replace("'", "") in said.replace("'", "") for option in options), q


def test_question_is_fixed_per_recording():
    assert intent_question(ROWS[0], WEIGHTS, False, "train") == QUESTIONS[0]


def test_question_parses_as_noul_and_renders():
    question = parse_question(QUESTIONS[0]["question"])
    assert isinstance(question, Noul)
    assert question_text(question).endswith("Answer Yes or No.")


def test_row_format():
    q = QUESTIONS[0]
    assert {"source", "kind", "id", "question", "answer", "asked", "weight"} <= set(q)
    assert (q["source"], q["kind"], q["weight"]) == ("slurp", "intent", 1.0)
    assert "audio_dir" not in q and q["question"]["type"] == "noul"
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)


def test_iot_questions_ask_only_about_iot_intents():
    rows = [{**row, "intent": list(IOT_WEIGHTS)[n % 4]} for n, row in enumerate(ROWS[:400])]
    questions = intent_questions(rows, IOT_WEIGHTS, "iot")
    assert all(scenario(q["asked"]) == HELD_OUT_SCENARIO for q in questions)
    assert {q["answer"] for q in questions} == {True, False}


def test_balanced_makes_yes_and_no_equal_for_each_asked_value():
    rows = [
        {"id": str(n), "asked": "a" if n < 100 else "b", "answer": n % 4 != 0} for n in range(160)
    ]
    kept = balanced(rows)
    for asked in "ab":
        answers = [row["answer"] for row in kept if row["asked"] == asked]
        assert answers.count(True) == answers.count(False) > 0
    assert balanced(rows) == kept
    assert [row["id"] for row in kept] == sorted((row["id"] for row in kept), key=int)


def test_blind_rules_find_a_planted_cue():
    train = [
        {
            "asked": "a",
            "answer": n % 2 == 0,
            "question": {"instructions": ["Is it blue?", "Is it red?"][n % 2]},
        }
        for n in range(200)
    ]
    scores = blind_scores(train, train)
    assert scores["always Yes"] == 0.5
    assert scores["Yes rate per question text, from train"] == 1.0
    assert scores["logistic regression on the question's words, from train"] == 1.0


def test_option_text():
    assert option_text("create_alarm", None) == "create_alarm"
    assert option_text("create_alarm", "Set an alarm.") == "create_alarm: Set an alarm"
    assert option_text("Set an alarm.", None) == "Set an alarm"


def test_every_entity_type_is_in_one_group_or_left_out():
    grouped = [kind for kinds, _ in GROUPS.values() for kind in kinds]
    assert len(grouped) == len(set(grouped))
    assert not set(grouped) & set(LEFT_OUT)
    assert len(grouped) + len(LEFT_OUT) == 56
    assert {group for groups in BLURS.values() for group in groups} <= set(GROUPS)
    check_types({1: ["date", "news_topic"]})
    with pytest.raises(ValueError):
        check_types({1: ["date", "made_up_type"]})


def recording(n: int, intent: str, kinds: list[str]) -> tuple[dict, list[str]]:
    row = {"slurp_id": n, "audio": f"slurp_real/{n}.flac", "speaker": "FE-1", "intent": intent}
    return {**row, "sentence": "s"}, kinds


def test_askable_groups_need_a_share_of_the_intents_recordings():
    said = {n: (["time"] if n < 50 else ["person"] if n < 55 else []) for n in range(100)}
    said[100] = ["date"]
    train = [{"slurp_id": n, "intent": "alarm_set", "speaker": "FE-1"} for n in range(100)] + [
        {"slurp_id": 100, "intent": "general_greet", "speaker": "FE-1"}
    ]
    askable = askable_groups(train, said)
    assert askable["alarm_set"] == {"when"}  # who is in 5%, under ASK_SHARE
    assert "general_greet" not in askable and scenario("general_greet") in NO_ARGUMENTS


def test_argument_answer_is_whether_the_group_was_said():
    askable = {"calendar_set": {"when", "who", "what event"}}
    for n in range(200):
        row, kinds = recording(n, "calendar_set", ["date"] if n % 2 else ["person"])
        q = argument_question(row, kinds, askable, "train")
        assert q["asked"] in askable["calendar_set"]
        assert q["answer"] == (q["asked"] in groups_said(kinds))
        assert q["question"]["instructions"] in GROUPS[q["asked"]][1]
        assert (q["kind"], q["source"]) == ("argument", "slurp")


def test_arguments_are_only_asked_when_the_intent_takes_them_and_nothing_blurs_them():
    askable = {"alarm_set": {"when"}, "takeaway_order": {"what food"}}
    row, kinds = recording(1, "qa_maths", [])
    assert argument_question(row, kinds, askable, "train") is None
    row, kinds = recording(2, "takeaway_order", ["meal_type"])  # "order lunch"
    assert argument_question(row, kinds, askable, "train") is None
    row, kinds = recording(3, "alarm_set", [])
    q = argument_question(row, kinds, askable, "train")
    assert (q["asked"], q["answer"]) == ("when", False)
