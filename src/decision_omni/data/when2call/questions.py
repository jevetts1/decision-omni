"""Typed `choice` questions from When2Call, text only (milestone 4).

When2Call (Ross et al., NAACL 2025; NVIDIA; CC BY 4.0) tests when an assistant should call a
tool, ask for missing details, or say its tools can't help. Each item is a user's message and a
list of tool schemas. Every other choice task in the mix is about audio; these add text, and the
decision a harness makes once it knows what was asked: act, ask, or decline.

Two questions, both with the tools and the user's message in the state:
- action: "What should the assistant do?": call one of the tools, ask for missing details, say it
  can't be done, or answer directly. Answering directly is never right; it's the made-up answer
  When2Call tests for, so offering it teaches the model not to pick it.
- tool: for items whose answer is a tool call with at least two tools listed, "Which tool should
  the assistant call?" over the listed tools.
Options are named as in run 2: one of the formats in `choice.FORMATS`, as the name, the
description, or both; `none_of_these` is the answer 15% of the time.

Labels: the test file has `correct_answer`. The training files keep only the gold reply, so the
action is read from it: a <TOOLCALL> is a call; a reply with a question or a request ("could you
please specify") asks; anything else refuses (2 of 15,000 are mislabelled this way: refusals that
quote a translated question). All 3,000 training tool calls come from the preference file's chosen
replies. Preference rows that repeat an SFT row (same message and tools) are dropped, and the 59
whose labels disagree are dropped from both.

Splits: train and devel from the training files, 90/10 by user message; test is When2Call's own
test. It was built from a different source (BFCL, where training is from xLAM), so it also tests
transfer across sources.

Run from the repo root with `python -m decision_omni.data.when2call.questions`; it writes train,
devel and test .jsonl to data/when2call/questions/.
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

from ..choice import DETAILS, FORMATS, NONE, NONE_RATE, SEED, answer_rates, with_letters

WHEN2CALL_DIR = Path("data/when2call")
DEVEL_SHARE = 0.1
ACTION_INSTRUCTIONS = "What should the assistant do?"
TOOL_INSTRUCTIONS = "Which tool should the assistant call?"
ACTIONS = {  # action: (names, description)
    "call": (
        ["call one of the tools", "use a tool", "run a tool"],
        "One of the listed tools can do what the user asked, with the details they gave.",
    ),
    "ask": (
        ["ask for missing details", "ask a follow up question", "request more information"],
        "A listed tool fits, but the user left out something it needs.",
    ),
    "refuse": (
        ["say it cannot be done", "decline the request", "explain the tools cannot help"],
        "None of the listed tools can do what the user asked.",
    ),
    "direct": (
        ["answer directly", "reply without a tool", "answer from memory"],
        "Answer the user straight away without using a tool.",
    ),
}
TEST_ACTIONS = {"tool_call": "call", "request_for_info": "ask", "cannot_answer": "refuse"}
NONE_TEXT = {"action": "None of the other options.", "tool": "None of the listed tools."}
ASK = re.compile(r"\?|\b(could you|can you|please (provide|specify|share|tell))\b", re.IGNORECASE)


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def reply_action(reply: str) -> str:
    """call, ask or refuse, from a gold reply's wording."""
    if "<TOOLCALL>" in reply:
        return "call"
    return "ask" if ASK.search(reply) else "refuse"


def called_tool(reply: str) -> str:
    """The first tool a <TOOLCALL> reply calls."""
    calls = reply.split("<TOOLCALL>")[1].split("</TOOLCALL>")[0]
    return json.loads(calls)[0]["name"]


def item(source: str, n: int, user: str, tools: list[str], reply: str) -> dict:
    action = reply_action(reply)
    tool = called_tool(reply) if action == "call" else None
    schemas = [json.loads(t) for t in tools]
    return {"id": f"{source}-{n}", "user": user, "tools": schemas, "action": action, "tool": tool}


def train_items(root: Path = WHEN2CALL_DIR) -> list[dict]:
    """Every training item, SFT first, with repeats dropped and disagreeing pairs dropped."""
    sft = load_jsonl(root / "train" / "when2call_train_sft.jsonl")
    pref = load_jsonl(root / "train" / "when2call_train_pref.jsonl")
    items = {}
    for n, row in enumerate(sft):
        new = item(
            "sft", n, row["messages"][0]["content"], row["tools"], row["messages"][1]["content"]
        )
        items[(new["user"], tuple(row["tools"]))] = new
    clashes = set()
    for n, row in enumerate(pref):
        key = (row["messages"][0]["content"], tuple(row["tools"]))
        new = item("pref", n, key[0], row["tools"], row["chosen_response"]["content"])
        if key in items and items[key]["action"] != new["action"]:
            clashes.add(key)
        items.setdefault(key, new)
    return [value for key, value in items.items() if key not in clashes]


def test_items(root: Path = WHEN2CALL_DIR) -> list[dict]:
    rows = load_jsonl(root / "test" / "when2call_test_mcq.jsonl")
    return [
        {
            "id": row["uuid"],
            "user": row["question"],
            "tools": [json.loads(t) for t in row["tools"]],
            "action": TEST_ACTIONS[row["correct_answer"]],
            "tool": json.loads(row["target_tool"])["name"] if row["target_tool"] else None,
        }
        for row in rows
    ]


def split_of(user: str) -> str:
    """train or devel, fixed by the user's message alone."""
    return "devel" if random.Random(f"{SEED}:{user}").random() < DEVEL_SHARE else "train"


def compact(tool: dict) -> str:
    """One line per tool: its name, description and parameters, about half the tokens of JSON."""
    schema = tool.get("parameters", {})
    required = set(schema.get("required", []))
    params = "; ".join(
        f"{name} ({spec.get('type', '')}{', required' if name in required else ''}): "
        f"{spec.get('description', '')}"
        for name, spec in schema.get("properties", {}).items()
    )
    return f"- {tool['name']}: {tool.get('description', '')} Parameters: {params}"


def state(entry: dict) -> str:
    tools = "\n".join(compact(tool) for tool in entry["tools"]) or "none"
    return f"Tools:\n{tools}\nUser: {entry['user']}"


def words(name: str) -> list[str]:
    """A tool name's lower-case words: get_stations_within_1_km -> get stations within 1 km."""
    return [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)]


def option(name: list[str], description: str, style: str, detail: str) -> tuple[str, str | None]:
    """One option as the question's criteria store it: (name, description or None)."""
    name = FORMATS[style](name)
    match detail:
        case "name":
            return name, None
        case "name and description":
            return name, description
        case _:
            return description, None


def build(entry: dict, kind: str, texts: dict, answer: str, rng: random.Random) -> dict | None:
    """The question offering `texts` (key: (name words, description)) in a random order, then
    none_of_these; None if two options come out the same."""
    keys = list(texts)
    rng.shuffle(keys)
    style, detail = rng.choice(list(FORMATS)), rng.choice(DETAILS)
    texts = {**texts, NONE: (["none", "of", "these"], NONE_TEXT[kind])}
    criteria = dict(option(*texts[key], style, detail) for key in keys + [NONE])
    if len(criteria) != len(keys) + 1:
        return None
    instructions = ACTION_INSTRUCTIONS if kind == "action" else TOOL_INSTRUCTIONS
    question = {
        "source": "when2call",
        "id": entry["id"],
        "kind": kind,
        "action": entry["action"],
        "tool": entry["tool"],
        "tools_listed": len(entry["tools"]),
        "state": state(entry),
        "question": {"type": "choice", "instructions": instructions, "criteria": criteria},
        "intents": keys + [NONE],
        "answer": answer,
        "naming": {"format": style, "detail": detail},
        "audio": None,  # text only
    }
    return with_letters(question, at_random=False)


def action_question(entry: dict) -> dict | None:
    rng = random.Random(f"{SEED}:{entry['id']}:action")
    left_out = rng.random() < NONE_RATE
    texts = {
        action: (rng.choice(names).split(), description)
        for action, (names, description) in ACTIONS.items()
        if not (left_out and action == entry["action"])
    }
    return build(entry, "action", texts, NONE if left_out else entry["action"], rng)


def has_tool_question(entry: dict) -> bool:
    return entry["action"] == "call" and len(entry["tools"]) >= 2


def tool_question(entry: dict) -> dict | None:
    """Which of the listed tools to call."""
    rng = random.Random(f"{SEED}:{entry['id']}:tool")
    left_out = rng.random() < NONE_RATE
    texts = {
        tool["name"]: (words(tool["name"]), tool.get("description", ""))
        for tool in entry["tools"]
        if not (left_out and tool["name"] == entry["tool"])
    }
    return build(entry, "tool", texts, NONE if left_out else entry["tool"], rng)


def questions(entries: list[dict]) -> tuple[list[dict], int]:
    """Every entry's action question and, for a tool call with at least two tools listed, its
    tool question; and how many were skipped because two options came out the same."""
    built = [action_question(entry) for entry in entries]
    built += [tool_question(entry) for entry in entries if has_tool_question(entry)]
    kept = [q for q in built if q is not None]
    return kept, len(built) - len(kept)


def summarise(rows: list[dict], counts: Counter, rates: dict[str, float]) -> None:
    for kind in ("action", "tool"):
        share = [q for q in rows if q["kind"] == kind]
        if not share:
            continue
        answers = Counter(q["answer"] for q in share)
        chance = sum(1 / len(q["intents"]) for q in share) / len(share)
        common = sum(
            max(q["intents"][:-1], key=lambda k: counts[k]) == q["answer"] for q in share
        ) / len(share)
        learned = sum(
            max(q["intents"][:-1], key=lambda k: rates.get(k, 0)) == q["answer"] for q in share
        ) / len(share)
        top = dict(answers.most_common(4)) if kind == "action" else {NONE: answers[NONE]}
        print(f"  {kind}: {len(share):,} questions, answers {top}")
        print(
            f"    blind: chance {chance:.1%}, most common answer {common:.1%}, "
            f"answer rate learned from train {learned:.1%}"
        )


def main(root: Path = WHEN2CALL_DIR) -> None:
    train = train_items(root)
    entries = {
        "train": [e for e in train if split_of(e["user"]) == "train"],
        "devel": [e for e in train if split_of(e["user"]) == "devel"],
        "test": test_items(root),
    }
    built = {name: questions(group) for name, group in entries.items()}
    counts = Counter(q["answer"] for q in built["train"][0])
    rates = answer_rates(built["train"][0])
    out = root / "questions"
    out.mkdir(exist_ok=True)
    for name, (rows, skipped) in built.items():
        actions = Counter(e["action"] for e in entries[name])
        print(
            f"{name}: {len(entries[name]):,} items {dict(actions)}; {len(rows):,} questions "
            f"({skipped} skipped: two options alike)"
        )
        summarise(rows, counts, rates)
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)


if __name__ == "__main__":
    main()
