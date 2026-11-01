import re
from collections import Counter

from decision_omni.data.choice import NONE
from decision_omni.data.slurp.names import NAMES
from decision_omni.data.slurp.questions import HELD_OUT_SCENARIO, scenario
from decision_omni.data.slurp.regroup import (
    AREAS,
    KINDS,
    area_of,
    grouped_question,
    kind_of,
    kind_test,
    mixed_question,
    regrouped,
)

TRAINED = [i for i in NAMES if i != NONE and scenario(i) != HELD_OUT_SCENARIO]
INTENTS = Counter({intent: 10 for intent in TRAINED})
AREA_WEIGHTS = Counter({area: 10 for area in AREAS})
IOT_WORDS = {"light", "lights", "lamp", "bulb", "dim", "vacuum", "clean", "coffee", "plug", "hue"}


def row(intent: str, n: int = 0) -> dict:
    question = {"type": "choice", "instructions": "What does the speaker want?", "criteria": {}}
    return {"audio": f"slurp_real/{intent}_{n}.flac", "intent": intent, "question": question}


def test_every_trained_intent_has_one_area_and_one_kind():
    assert len(TRAINED) == 51
    for intent in TRAINED:
        assert area_of(intent) in AREAS and kind_of(intent) in KINDS
    in_kinds = [intent for intents, _, _ in KINDS.values() for intent in intents]
    assert sorted(in_kinds) == sorted(TRAINED)


def test_names_are_distinct_lower_case_words_without_iot_words():
    names = [n for _, ns, _ in AREAS.values() for n in ns] + [
        n for _, ns, _ in KINDS.values() for n in ns
    ]
    assert len(set(names)) == len(names)
    texts = names + [d for _, _, ds in AREAS.values() for d in ds]
    texts += [d for _, _, d in KINDS.values()]
    for text in texts:
        assert not IOT_WORDS & set(re.findall(r"[a-z]+", text.lower())), text
    for name in names:
        assert re.fullmatch(r"[a-z]+( [a-z]+)*", name), name


def test_area_questions_have_exactly_one_right_option():
    for n in range(100):
        q = grouped_question(row("alarm_set", n), AREA_WEIGHTS, area_of, 8, "area")
        assert q["intents"].count(q["answer"]) == 1
        assert q["answer"] in {"area:alarms", NONE}
        assert len(q["question"]["criteria"]) == len(q["intents"]) == len(q["letters"])


def test_mixed_questions_never_offer_an_intent_beside_its_own_area():
    answers = Counter()
    for n in range(300):
        q = mixed_question(row("play_music", n), AREA_WEIGHTS, INTENTS, 10)
        groups = {key.removeprefix("group:") for key in q["intents"] if key.startswith("group:")}
        singles = [key for key in q["intents"][:-1] if not key.startswith("group:")]
        assert not any(area_of(intent) in groups for intent in singles)
        assert q["intents"].count(q["answer"]) == 1
        if "area:media" in groups:
            assert q["answer"] == "group:area:media"
        answers[q["answer"]] += 1
    assert set(answers) == {"group:area:media", "play_music", NONE}


def test_kind_test_takes_up_to_100_of_each_kind_and_leaves_out_iot():
    rows = [row("alarm_remove", n) for n in range(50)] + [row("iot_hue_lighton")]
    rows += [row("play_music", n) for n in range(150)]
    questions = kind_test(rows)
    assert Counter(q["intent"] for q in questions) == {"alarm_remove": 50, "play_music": 100}
    assert {q["answer"] for q in questions} == {"kind:delete", "kind:play", NONE}
    assert all(4 <= len(q["intents"]) <= 8 for q in questions)


def test_training_mix_is_half_intent_quarter_area_quarter_mixed():
    shares = Counter(
        regrouped(row(TRAINED[n % 51], n), AREA_WEIGHTS, INTENTS)["kind"] for n in range(2000)
    )
    assert 0.46 < shares["intent"] / 2000 < 0.54
    assert 0.21 < shares["area"] / 2000 < 0.29
    assert 0.21 < shares["mixed"] / 2000 < 0.29
