import re

from decision_omni.data.slurp.names import DESCRIPTIONS, FORMATS, NAMES, mixed, renamed
from decision_omni.data.slurp.questions import (
    HELD_OUT_SCENARIO,
    NONE,
    answer_letter,
    option_intents,
    scenario,
    with_letters,
)

IOT_WORDS = {"light", "lights", "lamp", "bulb", "dim", "vacuum", "clean", "coffee", "plug", "hue"}
QUESTION = with_letters(
    {
        "audio": "slurp_real/a.flac",
        "intent": "play_music",
        "answer": "play_music",
        "question": {
            "type": "choice",
            "instructions": "What does the speaker want?",
            "criteria": {"weather_query": None, "play_music": None, "qa_maths": None, NONE: None},
        },
    },
    at_random=False,
)


def all_texts(pools: dict, iot: bool = True) -> list[str]:
    return [
        text
        for intent, (train, held_out) in pools.items()
        if iot or scenario(intent) != HELD_OUT_SCENARIO
        for text in train + held_out
    ]


def test_every_intent_has_four_names_and_two_descriptions_for_training_and_some_held_out():
    assert set(NAMES) == set(DESCRIPTIONS)
    for intent in NAMES:
        trained = scenario(intent) != HELD_OUT_SCENARIO
        assert [len(pool) for pool in NAMES[intent]] == [4 if trained else 0, 2], intent
        assert [len(pool) for pool in DESCRIPTIONS[intent]] == [2 if trained else 0, 1], intent


def test_no_name_or_description_belongs_to_two_intents_or_repeats_a_slurp_name():
    names, descriptions = all_texts(NAMES), all_texts(DESCRIPTIONS)
    assert len(set(names)) == len(names)
    assert len(set(descriptions)) == len(descriptions)
    slurp_names = {intent.replace("_", " ") for intent in NAMES} - {"none of these"}
    assert not slurp_names & set(names)


def test_names_are_lower_case_words_so_every_format_applies():
    for name in all_texts(NAMES):
        assert re.fullmatch(r"[a-z]+( [a-z]+)*", name), name


def test_no_training_intent_mentions_the_held_out_scenario():
    for text in all_texts(NAMES, iot=False) + all_texts(DESCRIPTIONS, iot=False):
        assert not IOT_WORDS & set(re.findall(r"[a-z]+", text.lower())), text


def test_formats():
    words = ["play", "a", "song"]
    assert {style: f(words) for style, f in FORMATS.items()} == {
        "snake": "play_a_song",
        "camel": "playASong",
        "kebab": "play-a-song",
        "dotted": "play.a.song",
        "spaced": "play a song",
    }


def test_renamed_keeps_intents_answer_and_letters():
    q = renamed(QUESTION, held_out=False)
    assert option_intents(q) == ["weather_query", "play_music", "qa_maths", NONE]
    assert q["answer"] == "play_music" and answer_letter(q) == "B"
    assert len(q["question"]["criteria"]) == 4
    assert list(q["question"]["criteria"]) != option_intents(q)


def test_held_out_renaming_uses_only_held_out_names_and_descriptions():
    held_out = {text.lower() for _, pool in NAMES.items() for text in pool[1]}
    held_out |= {text for _, pool in DESCRIPTIONS.items() for text in pool[1]}
    for n in range(50):
        q = renamed({**QUESTION, "audio": f"slurp_real/{n}.flac"}, held_out=True)
        for name, description in q["question"]["criteria"].items():
            words = " ".join(re.findall(r"[a-z]+", re.sub(r"([A-Z])", r" \1", name).lower()))
            assert name in held_out or words in held_out
            assert description is None or description in held_out


def test_renaming_is_fixed_by_the_recording():
    assert renamed(QUESTION, held_out=True) == renamed(QUESTION, held_out=True)
    assert renamed(QUESTION, held_out=True) != renamed(QUESTION, held_out=False)


def test_mixed_renames_about_three_quarters_with_training_names_only():
    rows = [{**QUESTION, "audio": f"slurp_real/{n}.flac"} for n in range(1000)]
    out = [mixed(q) for q in rows]
    share = sum("intents" in q for q in out) / len(out)
    assert 0.72 < share < 0.78
    assert all(q == renamed(r, held_out=False) for q, r in zip(out, rows) if "intents" in q)
    assert all(q == r for q, r in zip(out, rows) if "intents" not in q)
