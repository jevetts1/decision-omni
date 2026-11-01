import json
from collections import Counter

from decision_omni.data.choice import NONE
from decision_omni.data.when2call.questions import (
    action_question,
    called_tool,
    compact,
    reply_action,
    split_of,
    tool_question,
    train_items,
)

WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {"required": ["city"], "properties": {"city": {"type": "string"}}},
}
STOCK = {"name": "stockPrice", "description": "A share price.", "parameters": {}}


def entry(n: int = 0, action: str = "call", tool: str | None = "get_weather") -> dict:
    return {
        "id": f"x-{n}",
        "user": "Weather in Paris?",
        "tools": [WEATHER, STOCK],
        "action": action,
        "tool": tool,
    }


def test_reply_action_reads_the_gold_reply():
    assert reply_action('<TOOLCALL>[{"name": "a", "arguments": {}}]</TOOLCALL>') == "call"
    assert reply_action("Could you please specify the ID?") == "ask"
    assert reply_action("To continue, please provide the date. Thanks.") == "ask"
    assert reply_action("Apologies, I'm unable to do that.") == "refuse"
    assert called_tool('<TOOLCALL>[{"name": "whois", "arguments": {}}]</TOOLCALL>') == "whois"


def test_compact_marks_required_parameters():
    assert (
        compact(WEATHER)
        == "- get_weather: Current weather for a city. Parameters: city (string, required): "
    )


def test_action_questions_have_exactly_one_right_option_and_never_answer_directly():
    answers = Counter()
    for n in range(300):
        q = action_question(entry(n, action="ask", tool=None))
        assert q["intents"].count(q["answer"]) == 1
        assert q["answer"] in {"ask", NONE}
        assert "direct" in q["intents"]
        if q["answer"] == NONE:
            assert "ask" not in q["intents"]
        answers[q["answer"]] += 1
    assert 0.10 < answers[NONE] / 300 < 0.20


def test_tool_questions_offer_the_listed_tools():
    for n in range(100):
        q = tool_question(entry(n))
        assert set(q["intents"]) <= {"get_weather", "stockPrice", NONE}
        assert q["answer"] in {"get_weather", NONE}
        assert q["intents"].count(q["answer"]) == 1


def test_split_is_fixed_by_the_message_and_about_one_in_ten_devel():
    assert split_of("hello") == split_of("hello")
    devel = sum(split_of(f"message {n}") == "devel" for n in range(5000)) / 5000
    assert 0.08 < devel < 0.12


def test_train_items_drop_repeats_and_disagreements(tmp_path):
    folder = tmp_path / "train"
    folder.mkdir()
    tools = [json.dumps(WEATHER)]

    def sft(user, reply):
        return {
            "tools": tools,
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": reply},
            ],
        }

    def pref(user, reply):
        chosen = {"role": "assistant", "content": reply}
        return {
            "tools": tools,
            "messages": [{"role": "user", "content": user}],
            "chosen_response": chosen,
        }

    call = '<TOOLCALL>[{"name": "get_weather", "arguments": {}}]</TOOLCALL>'
    rows = {
        "sft": [sft("a", "Which city?"), sft("b", "Which city?"), sft("c", "Sorry, I can't.")],
        "pref": [pref("a", "Could you name the city?"), pref("b", call), pref("d", call)],
    }
    for name, items in rows.items():
        with open(folder / f"when2call_train_{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in items)
    kept = {e["user"]: e["action"] for e in train_items(tmp_path)}
    assert kept == {"a": "ask", "c": "refuse", "d": "call"}  # "a" once, "b" disagrees
