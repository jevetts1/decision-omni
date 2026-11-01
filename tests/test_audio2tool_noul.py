import json
from collections import Counter

from decision_omni.data.audio2tool.noul import load_questions, tool_question, tool_questions
from decision_omni.data.audio2tool.questions import HELD_OUT
from decision_omni.model.prompts import question_text
from decision_omni.model.schema import Noul, parse_question

TOOLS = [
    "setLockState_home",
    "setTargetTemperature",
    "playMedia",
    "setSecurityMode",
    "getCameraStream",
    "setThermostatMode",
]
UNSEEN = ["setLighting", "setPowerState", "startCleaning"]
REGISTRY = {name: {"description": f"Does {name}."} for name in TOOLS + sorted(HELD_OUT)}
SEEN_WEIGHTS = Counter({name: 10 for name in TOOLS})
UNSEEN_WEIGHTS = Counter({"setLighting": 30, "setPowerState": 5, "startCleaning": 5})


def clip(n: int, **fields) -> dict:
    row = {
        "tier": "tier1_direct",
        "domain": "smart_home",
        "query": "Lock the front door",
        "tool_name": "setLockState_home",
        "speaker_id": "speaker_1",
        "path": f"tier1_direct_audios/query_{n:05}/speaker_01.wav",
        "duration": 2.0,
    }
    return {**row, **fields}


def question_row(clip: dict, intent: str) -> dict:
    """A clip as its choice question row keeps it."""
    return {
        "source": "audio2tool",
        "tier": clip["tier"],
        "domain": clip["domain"],
        "sentence": clip["query"],
        "speaker": clip["speaker_id"],
        "audio": clip["path"],
        "audio_dir": "data/audio2tool/public",
        "intent": intent,
        "question": {"type": "choice"},
        "letters": ["A", "B"],
    }


def questions(clips: list[dict], intent: str, weights: Counter, file: str = "train") -> list:
    rows = [question_row(c, intent) for c in clips]
    return tool_questions(
        rows, {c["path"]: c for c in clips}, {"smart_home": weights}, REGISTRY, file
    )


def test_yes_asks_about_the_clips_tool_and_no_about_another_of_its_domain():
    asked = questions([clip(n) for n in range(400)], "setLockState_home", SEEN_WEIGHTS)
    for q in asked:
        assert q["answer"] == (q["asked"] == "setLockState_home")
        assert q["asked"] in TOOLS
    assert 0.44 < sum(q["answer"] for q in asked) / len(asked) < 0.56


def test_no_never_names_one_of_the_clips_other_requests():
    calls = ["setTargetTemperature(temperature=71)", "playMedia"]
    clips = [clip(n, tier="tier3_multi_intent", additional_tool_calls=calls) for n in range(300)]
    for q in questions(clips, "setLockState_home", SEEN_WEIGHTS):
        assert q["asked"] not in {"setTargetTemperature", "playMedia"}


def test_no_asks_about_the_lure_when_there_is_one():
    corrected = [
        clip(n, tier="tier6_correction", original_tool_call="setSecurityMode(mode='Away')")
        for n in range(200)
    ]
    for q in questions(corrected, "setLockState_home", SEEN_WEIGHTS):
        assert q["asked"] == ("setLockState_home" if q["answer"] else "setSecurityMode")


def test_held_out_questions_ask_only_about_held_out_tools():
    clips = [clip(n, query="Lights on", tool_name="setLighting") for n in range(300)]
    asked = questions(clips, "setLighting", UNSEEN_WEIGHTS, "heldout")
    assert all(q["asked"] in UNSEEN for q in asked)
    assert {q["answer"] for q in asked} == {True, False}
    seen = questions([clip(n) for n in range(300)], "setLockState_home", SEEN_WEIGHTS)
    assert not HELD_OUT & {q["asked"] for q in seen}


def test_question_is_fixed_parses_as_noul_and_keeps_the_fields():
    c = clip(1)
    row = question_row(c, "setLockState_home")
    q = tool_question(row, c, SEEN_WEIGHTS, REGISTRY, "train")
    assert q == tool_question(row, c, SEEN_WEIGHTS, REGISTRY, "train")
    assert isinstance(parse_question(q["question"]), Noul)
    assert question_text(parse_question(q["question"])).endswith("Answer Yes or No.")
    assert (q["source"], q["kind"], q["weight"], q["audio_dir"]) == (
        "audio2tool",
        "intent",
        1.0,
        "data/audio2tool/public",
    )
    assert not {"letters", "intents", "naming"} & set(q)
    assert q["id"] == f"audio2tool/train/{c['path']}/intent"


def test_load_questions_keeps_one_row_per_clip(tmp_path):
    folder = tmp_path / "questions"
    folder.mkdir()
    rows = [question_row(clip(1), "playMedia"), question_row(clip(1), "playMedia")]
    rows.append(question_row(clip(2), "playMedia"))
    (folder / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [r["audio"] for r in load_questions("train", tmp_path)] == [
        clip(1)["path"],
        clip(2)["path"],
    ]
