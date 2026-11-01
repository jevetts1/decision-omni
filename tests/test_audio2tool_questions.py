from collections import Counter

from decision_omni.data.audio2tool.questions import (
    HELD_OUT,
    balanced,
    group,
    split_of,
    tool,
    tool_question,
    words,
)
from decision_omni.data.choice import NONE, answer_letter

TOOLS = [
    "setLockState_home",
    "setTargetTemperature",
    "playMedia",
    "setSecurityMode",
    "getCameraStream",
    "setThermostatMode",
    "setVolume",
    "getLockState",
]
REGISTRY = {name: {"description": f"Does {name}."} for name in TOOLS + sorted(HELD_OUT)}
WEIGHTS = Counter({name: 10 for name in TOOLS})


def clip(**fields) -> dict:
    row = {
        "tier": "tier1_direct",
        "domain": "smart_home",
        "query": "Lock the front door",
        "tool_name": "setLockState_home",
        "speaker_id": "speaker_1",
        "path": "tier1_direct_audios/query_00001/speaker_01.wav",
        "duration": 2.0,
    }
    return {**row, **fields}


def test_tool_merges_duplicates_and_uses_the_rows_own_domain():
    assert tool("controlLocks(state='Locked')", "smart_car") == "setLockState"
    assert tool("setLockState", "smart_home") == "setLockState_home"
    assert tool("controlLocks", "smart_home") == "setLockState_home"
    assert tool("streamCamera", "smart_home") == "getCameraStream"
    assert tool("rampBrightness(level=80)", "smart_home") == "setLighting"


def test_words():
    assert words("setLockState_home") == ["set", "lock", "state"]
    assert words("resetTPMSSensors") == ["reset", "tpms", "sensors"]
    assert words("getHRV") == ["get", "hrv"]


def test_group_holds_out_actions_and_drops_clips_that_mention_them():
    assert group(clip(tool_name="setLighting", query="Lights on")) == "heldout"
    assert group(clip(tool_name="setBrightness", query="Brighter")) == "heldout"
    extra = clip(tier="tier3_multi_intent", additional_tool_calls=["setLighting(state='On')"])
    assert group(extra) == "dropped: asks for a held-out action"
    corrected = clip(tier="tier6_correction", original_tool_call="startCleaning()")
    assert group(corrected) == "dropped: asks for a held-out action"
    background = clip(tier="tier8_intent_blending", background_tool_name="setColor")
    assert group(background) == "dropped: asks for a held-out action"
    said = clip(tier="tier8_intent_blending", background_query="switch the lamp off")
    assert group(said) == "dropped: names a held-out device"
    assert group(clip(duration=654.6)) == "dropped: too long"
    assert group(clip()) in {"train", "devel", "test"}


def test_split_is_fixed_by_the_request_text_and_about_80_10_10():
    assert split_of("Lock the front door") == split_of("  lock the FRONT door ")
    shares = Counter(split_of(f"request {n}") for n in range(10_000))
    assert 0.78 < shares["train"] / 10_000 < 0.82
    assert 0.08 < shares["devel"] / 10_000 < 0.12


def test_every_question_has_exactly_one_right_option():
    for n in range(200):
        q = tool_question(clip(path=f"a/{n}.wav"), WEIGHTS, 6, REGISTRY)
        assert q["intents"].count(q["answer"]) == 1
        assert q["intents"][-1] == NONE
        assert len(q["question"]["criteria"]) == len(q["intents"]) == len(q["letters"])
        assert q["letters"][: len(q["intents"])] == list("ABCDEF")[: len(q["intents"])]
        assert answer_letter(q) in q["letters"]
        assert q["answer"] in {"setLockState_home", NONE}


def test_other_requests_are_never_offered_and_lures_always_are():
    multi = clip(
        tier="tier3_multi_intent",
        additional_tool_calls=["setTargetTemperature(temperature=71)", "playMedia"],
    )
    corrected = clip(tier="tier6_correction", original_tool_call="setSecurityMode(mode='Away')")
    background = clip(tier="tier8_intent_blending", background_tool_name="getCameraStream")
    for n in range(100):
        q = tool_question({**multi, "path": f"m/{n}.wav"}, WEIGHTS, 8, REGISTRY)
        assert not {"setTargetTemperature", "playMedia"} & set(q["intents"])
        for row, lure in [(corrected, "setSecurityMode"), (background, "getCameraStream")]:
            q = tool_question({**row, "path": f"l/{n}.wav"}, WEIGHTS, 2, REGISTRY)
            assert lure in q["intents"] and q["answer"] != lure


def test_held_out_tools_are_only_offered_when_their_weights_are_given():
    for n in range(100):
        q = tool_question(clip(path=f"h/{n}.wav"), WEIGHTS, 8, REGISTRY)
        assert not HELD_OUT & set(q["intents"])


def test_balanced_gives_held_out_tools_the_same_total_weight_as_seen_ones():
    seen = {"smart_home": Counter({"playMedia": 30, "setVolume": 10}), "wearables": Counter(a=5)}
    weights = balanced(seen, {"smart_home": Counter({"setLighting": 4, "setColor": 1})})
    assert weights["smart_home"]["setLighting"] + weights["smart_home"]["setColor"] == 40
    assert weights["wearables"] == {"a": 5}
