"""Typed `choice` questions from Audio2Tool clips: what does the speaker want? (milestone 4)

Each clip gets one question. Its options are tools from the clip's own domain, because a harness
offers one device's tools, and across domains "lock the door" could be the car's or the house's.
The answer is the clip's main tool. Options are drawn as for SLURP (`data/choice.py`): 2-26 in
train and devel, 4-8 in test, `none_of_these` the answer 15% of the time. Each question names its
options in one format of `choice.FORMATS`, as the tool name, the registry's description, or both.

Every question has exactly one right option:
- near-duplicate tools are merged into one intent (MERGED), and a row that names another
  domain's tool gets its own domain's (IN_DOMAIN);
- a clip with several requests never offers its other tools, so only the main one is right;
- a self-corrected clip offers the tool the speaker corrected away from, as a distractor;
- a clip with a background speaker offers that speaker's tool, as a distractor.

Held out (see the decisions table in docs/plan.md, Held-out actions): lights, plugs, vacuums
and coffee machines, SLURP `iot`'s actions. A clip whose main tool is one of HELD_OUT goes to
heldout.jsonl, the second unseen-intent test. A clip that mentions one some other way (an extra
or background call, a correction, a device named in passing) is dropped, so training never hears
them. The rest are split by request text into train, devel and test, so a request's second voice
stays on the same side. Clips over MAX_SECONDS are dropped.

Run from the repo root with `python -m decision_omni.data.audio2tool.questions`; it writes
train, devel, test and heldout .jsonl to data/audio2tool/questions/.
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..choice import (
    DETAILS,
    FORMATS,
    INSTRUCTIONS,
    MAX_OPTIONS,
    NONE,
    NONE_RATE,
    SEED,
    answer_rates,
    option_intents,
    sample_intents,
    with_letters,
)
from .load import AUDIO2TOOL_DIR, load_clips, load_registry

MAX_SECONDS = 30
SPLITS = [("train", 0.8), ("devel", 0.9), ("test", 1.0)]  # split: upper end of its share
OPTION_RANGES = {
    "train": (2, MAX_OPTIONS),
    "devel": (2, MAX_OPTIONS),
    "test": (4, 8),
    "heldout": (4, 8),
}
MERGED = {  # tool: the tool it's merged into
    "controlLocks": "setLockState",
    "setChargingLimit": "setChargeLimit",
    "setClimate": "setZoneTemperature",
    "getChargeState": "getBatteryStatus",
    "streamCamera": "getCameraStream",
    "armSecuritySystem": "setSecurityMode",
    "getAirQuality_diag": "getAirQuality",
    "restartDevice": "rebootDevice",
    "getApplianceState": "getApplianceStatus",
    "activateRoutine": "activateScene",
    "getHRV": "getBiometricData",
    "adjustVolume": "setAudioVolume",
    # held out: Audio2Tool's own setLighting "controls the power, brightness, and color"
    "setLightState": "setLighting",
    "setGroupLightState": "setLighting",
    "setBrightness": "setLighting",
    "rampBrightness": "setLighting",
    "setColor": "setLighting",
    "setColorTemperature": "setLighting",
    "setAdaptiveLighting": "setLighting",
}
IN_DOMAIN = {  # (domain, tool from another domain): this domain's tool, for 656 mislabelled rows
    ("smart_home", "setLockState"): "setLockState_home",
    ("smart_home", "controlPlayback"): "controlPlayback_home",
    ("smart_car", "setVolume"): "setAudioVolume",
    ("smart_car", "getLockState"): "getLockStatus",
}
HELD_OUT = {
    # lights, at home and in the car
    "setLighting",
    "setLightState",
    "getLightState",
    "setBrightness",
    "rampBrightness",
    "setColor",
    "setColorTemperature",
    "setAdaptiveLighting",
    "setGroupLightState",
    "setAmbientLighting",
    "startLightShow",
    "flashLights",
    # plugs
    "setPowerState",
    # vacuums
    "startCleaning",
    "setDockState",
}
DEVICE_WORDS = re.compile(
    r"\b(lights?|lamps?|bulbs?|dim|dimmer|vacuum\w*|plugs?|outlets?|hue|coffee)\b"
)
NONE_TEXT = ("none of these", "The speaker wants none of the other options.")


def tool(call: str, domain: str) -> str:
    """A tool's name after merging, from its name or a call such as "setLighting(state='On')"."""
    name = call.split("(")[0].strip()
    name = MERGED.get(name, name)
    return IN_DOMAIN.get((domain, name), name)


def intent(row: dict) -> str:
    return tool(row["tool_name"], row["domain"])


def other_tools(row: dict) -> set[str]:
    """The tools the speaker asks for besides the main one."""
    calls = row.get("additional_tool_calls") or []
    return {tool(call, row["domain"]) for call in calls} - {intent(row)}


def lure_tools(row: dict) -> set[str]:
    """Tools the clip says but doesn't ask for: corrected away from, or the background speaker's.
    Each is offered as a distractor."""
    calls = [row.get("original_tool_call"), row.get("background_tool_name")]
    lures = {tool(call, row["domain"]) for call in calls if call}
    return lures - {intent(row)} - other_tools(row)


def mentioned_tools(row: dict) -> set[str]:
    """Every tool the clip's audio asks for, by either speaker, before or after a correction."""
    background = {
        tool(call, row["domain"]) for call in row.get("background_additional_tool_calls") or []
    }
    return {intent(row)} | other_tools(row) | lure_tools(row) | background


def split_of(text: str) -> str:
    """train, devel or test, fixed by the request text alone."""
    draw = random.Random(f"{SEED}:{text.strip().lower()}").random()
    return next(name for name, upper in SPLITS if draw < upper)


def group(row: dict) -> str:
    """Where a clip goes: a split, heldout, or why it's dropped."""
    if row["duration"] > MAX_SECONDS:
        return "dropped: too long"
    if intent(row) in HELD_OUT:
        return "heldout"
    if mentioned_tools(row) & HELD_OUT:
        return "dropped: asks for a held-out action"
    if DEVICE_WORDS.search(f"{row['query']} {row.get('background_query') or ''}".lower()):
        return "dropped: names a held-out device"
    return split_of(row["query"])


def domain_weights(rows: list[dict]) -> dict[str, Counter]:
    """For each domain, how often each tool is the answer."""
    weights = defaultdict(Counter)
    for row in rows:
        weights[row["domain"]][intent(row)] += 1
    return weights


def balanced(seen: dict[str, Counter], unseen: dict[str, Counter]) -> dict[str, dict]:
    """Distractor weights for the held-out questions: each domain's held-out tools scaled to the
    same total weight as its seen tools. Then about half the distractors are held out too, so
    "pick the tool training never answered" is a weak guess."""
    weights = {}
    for domain, counts in seen.items():
        extra = unseen.get(domain, Counter())
        scale = sum(counts.values()) / sum(extra.values()) if extra else 0
        weights[domain] = {**counts, **{name: n * scale for name, n in extra.items()}}
    return weights


def option_count(row: dict, low: int, high: int) -> int:
    return random.Random(f"{SEED}:{row['path']}:options").randint(low, high)


def option_tools(row: dict, weights: dict, n_options: int, rng: random.Random) -> list[str]:
    """The question's tools, without none_of_these: the answer unless it's left out, the lures,
    then distractors drawn by weight, fewer if the domain runs out."""
    answer = None if rng.random() < NONE_RATE else intent(row)
    lures = sorted(lure_tools(row) & set(weights))
    exclude = {intent(row)} | other_tools(row) | set(lures)
    pool = len([name for name in weights if name not in exclude])
    drawn = sample_intents(weights, min(MAX_OPTIONS - 1, pool), rng, exclude)
    n_distractors = max(n_options - 1 - (answer is not None), len(lures))
    tools = (lures + drawn)[:n_distractors] + ([answer] if answer else [])
    rng.shuffle(tools)
    return tools


def words(name: str) -> list[str]:
    """A tool name's lower-case words: setLockState_home -> set lock state."""
    name = name.split("_")[0]
    return [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)]


def option(name: str, description: str, style: str, detail: str) -> tuple[str, str | None]:
    """One option as the question's criteria store it: (name, description or None)."""
    name = FORMATS[style](words(name) if name != NONE_TEXT[0] else name.split())
    match detail:
        case "name":
            return name, None
        case "name and description":
            return name, description
        case _:
            return description, None


def tool_question(row: dict, weights: dict, n_options: int, registry: dict) -> dict:
    """The clip's question, with its options named and lettered A, B, C..."""
    rng = random.Random(f"{SEED}:{row['path']}")
    tools = option_tools(row, weights, n_options, rng)
    style, detail = rng.choice(list(FORMATS)), rng.choice(DETAILS)
    texts = [(name, registry[name]["description"]) for name in tools] + [NONE_TEXT]
    criteria = dict(option(name, description, style, detail) for name, description in texts)
    if len(criteria) != len(texts):
        raise ValueError(f"two options got the same text: {list(criteria)}")
    question = {
        "source": "audio2tool",
        "tier": row["tier"],
        "domain": row["domain"],
        "sentence": row["query"],
        "speaker": row["speaker_id"],
        "audio": row["path"],
        "audio_dir": str(AUDIO2TOOL_DIR / "public"),
        "intent": intent(row),
        "answer": intent(row) if intent(row) in tools else NONE,
        "question": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": criteria},
        "intents": tools + [NONE],
        "naming": {"format": style, "detail": detail},
    }
    return with_letters(question, at_random=False)


def blind_scores(questions: list[dict], counts: Counter, rates: dict) -> dict[str, float]:
    """Accuracy of guesses that never hear the audio, as for SLURP: well above chance means the
    option list gives the answer away. `counts` and `rates` are each tool's answer count and
    answer rate in train."""

    def best(q, key):
        return max(option_intents(q)[:-1], key=key, default=NONE)

    def unseen(q):
        """Expected accuracy of picking, at random, an option training never answered."""
        options = [name for name in option_intents(q)[:-1] if not rates.get(name)]
        if not options:
            return float(q["answer"] == NONE)
        return (q["answer"] in options) / len(options)

    guesses = {
        "most common tool": lambda q: best(q, counts.__getitem__),
        "answer rate per tool, learned from train": lambda q: best(q, lambda t: rates.get(t, 0)),
    }
    scores = {"chance": sum(1 / len(q["intents"]) for q in questions) / len(questions)}
    for name, guess in guesses.items():
        scores[name] = sum(guess(q) == q["answer"] for q in questions) / len(questions)
    scores["an option never answered in train"] = sum(map(unseen, questions)) / len(questions)
    return scores


def summarise(questions: list[dict], counts: Counter, rates: dict) -> None:
    n_options = Counter(len(q["intents"]) for q in questions)
    none = sum(q["answer"] == NONE for q in questions) / len(questions)
    print(f"  options per question: {min(n_options)}-{max(n_options)}; none_of_these {none:.1%}")
    print(f"  domains: {dict(Counter(q['domain'] for q in questions).most_common())}")
    print(f"  tiers: {dict(Counter(q['tier'] for q in questions).most_common())}")
    print(f"  tools answered: {len({q['intent'] for q in questions})}")
    scores = blind_scores(questions, counts, rates)
    print("  blind: " + ", ".join(f"{name} {score:.1%}" for name, score in scores.items()))


def main(root: Path = AUDIO2TOOL_DIR) -> None:
    registry = load_registry(root)
    groups = defaultdict(list)
    for row in load_clips(root):
        groups[group(row)].append(row)
    for name in sorted(groups):
        if name.startswith("dropped"):
            print(f"{name}: {len(groups[name]):,} clips")
    seen = domain_weights(groups["train"])
    every = balanced(seen, domain_weights(groups["heldout"]))
    questions = {
        name: [
            tool_question(
                row,
                (every if name == "heldout" else seen)[row["domain"]],
                option_count(row, *OPTION_RANGES[name]),
                registry,
            )
            for row in groups[name]
        ]
        for name in OPTION_RANGES
    }
    counts = Counter(q["intent"] for q in questions["train"])
    rates = answer_rates(questions["train"])
    out = root / "questions"
    out.mkdir(exist_ok=True)
    for name, rows in questions.items():
        print(f"{name}: {len(rows):,} questions")
        summarise(rows, counts, rates)
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)


if __name__ == "__main__":
    main()
