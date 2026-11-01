"""The same SLURP recordings asked with other groupings of their intents (milestone 3, run 3).

LoRA run 2 learned SLURP's 51 intents well enough to survive new names (92.6% on the renamed
test) but no better than the frozen head on the held-out `iot` intents. Every question it trained
on drew its options from the same 51 intents, so it can answer by deciding which intent it heard
and finding the option that describes it. Here the options are sometimes other groupings of the
same intents, so a fixed list of 51 can't answer them; the way to answer is to compare what was
said with what each option covers.

Groupings (agreed with the user):
- area: 15 areas from SLURP's 17 scenarios, merging two pairs a listener can't tell apart (`play`
  and `music`; `qa` and `general`, whose `general_quirky` is often a question);
- mixed levels: some areas offered whole ("anything about alarms") beside single intents from
  other areas, so the model has to read how much each option covers;
- kind of request (test only): 8 kinds that cut across areas (ask, create, delete, play, send or
  order, change a setting, chat, give an opinion). No run trains on it, so it tests a grouping
  neither run has seen.

For training, half the questions ask for the intent as run 2 did (`names.mixed`: 75% renamed),
a quarter ask for the area and a quarter use mixed levels. Each question keeps its option keys in
`intents` ("area:alarms", "kind:delete" or an intent) and its answer as one of them, so training
and scoring work unchanged. Run from the repo root with
`python -m decision_omni.data.slurp.regroup` after `decision_omni.data.slurp.questions`; it writes
train_regrouped.jsonl and devel_regrouped.jsonl to data/slurp/questions/.
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from ..choice import (
    DETAILS,
    FORMATS,
    NONE,
    NONE_RATE,
    SEED,
    option_intents,
    sample_intents,
    with_letters,
)
from .load import SLURP_DIR
from .names import mixed, option
from .questions import HELD_OUT_SCENARIO, scenario

SHARES = [("intent", 0.5), ("area", 0.75), ("mixed", 1.0)]  # kind: upper end of its share
AREA_OPTIONS = (2, 16)  # 15 areas and none_of_these
MIXED_OPTIONS = (3, 12)
KIND_OPTIONS = (4, 8)
KIND_TEST_PER_KIND = 100

# area: (SLURP scenarios, names, descriptions)
AREAS = {
    "area:alarms": (
        ["alarm"],
        ["alarms", "wake up alarms", "alarm clock"],
        ["Setting, checking or cancelling alarms.", "Anything to do with the alarm clock."],
    ),
    "area:calendar": (
        ["calendar"],
        ["calendar and reminders", "schedule", "appointments"],
        [
            "Adding, checking or removing events and reminders.",
            "The user's calendar: meetings, events and reminders.",
        ],
    ),
    "area:datetime": (
        ["datetime"],
        ["date and time", "clock and dates", "time questions"],
        [
            "Asking the date or the time, here or in another time zone.",
            "The current date, the time, or converting between time zones.",
        ],
    ),
    "area:media": (
        ["play", "music"],
        ["music and media", "playback", "audio entertainment"],
        [
            "Playing music, radio, podcasts, audiobooks or games, and anything about the music.",
            "Starting something to listen to or play, or talking about the music that's on.",
        ],
    ),
    "area:volume": (
        ["audio"],
        ["volume", "sound level", "speaker volume"],
        ["Turning the device's volume up, down or off.", "How loud the device plays."],
    ),
    "area:cooking": (
        ["cooking"],
        ["cooking", "recipes", "kitchen help"],
        ["Recipes and cooking questions.", "How to cook or prepare food."],
    ),
    "area:takeaway": (
        ["takeaway"],
        ["food orders", "takeaway", "food delivery"],
        [
            "Ordering takeaway or checking on a food order.",
            "Getting food delivered from a restaurant.",
        ],
    ),
    "area:email": (
        ["email"],
        ["email and contacts", "inbox", "mail and address book"],
        [
            "Reading or sending email, and managing contacts.",
            "The user's email and contact list.",
        ],
    ),
    "area:lists": (
        ["lists"],
        ["lists", "to do lists", "shopping lists"],
        [
            "Creating, reading or changing lists, such as shopping or to do lists.",
            "The user's lists and what's on them.",
        ],
    ),
    "area:news": (
        ["news"],
        ["news", "headlines", "current events"],
        ["The latest news and headlines.", "What's happening in the news."],
    ),
    "area:weather": (
        ["weather"],
        ["weather", "forecast", "weather report"],
        ["The weather now or in the forecast.", "Temperature, rain and other weather questions."],
    ),
    "area:transport": (
        ["transport"],
        ["travel and transport", "getting around", "trips and travel"],
        ["Trains, taxis, traffic and travel tickets.", "Getting from one place to another."],
    ),
    "area:recommendation": (
        ["recommendation"],
        ["recommendations", "suggestions", "things to do"],
        ["Suggestions for events, places or movies.", "Asking what to watch, visit or go to."],
    ),
    "area:social": (
        ["social"],
        ["social media", "social networks", "posts and updates"],
        ["Posting to or reading from social media.", "The user's social media accounts."],
    ),
    "area:qa": (
        ["qa", "general"],
        ["questions and chat", "general questions", "small talk and facts"],
        [
            "Factual questions, definitions, maths, stocks, currency, jokes and small talk.",
            "Questions about the world, or just chatting.",
        ],
    ),
}
GROUP_PREFIXES = ["anything about", "something to do with", "any request about"]

# kind: (SLURP intents, names, description); asked in test only
KINDS = {
    "kind:ask": (
        [
            *("alarm_query", "calendar_query", "cooking_query", "cooking_recipe"),
            *("datetime_query", "datetime_convert", "email_query", "email_querycontact"),
            *("lists_query", "music_query", "news_query", "social_query", "takeaway_query"),
            *("qa_stock", "qa_definition", "qa_factoid", "qa_maths", "qa_currency"),
            *("recommendation_events", "recommendation_locations", "recommendation_movies"),
            *("transport_query", "transport_traffic", "weather_query"),
        ],
        ["ask for information", "look something up"],
        "The speaker wants an answer or some information.",
    ),
    "kind:create": (
        ["alarm_set", "calendar_set", "lists_createoradd", "email_addcontact"],
        ["create or schedule something", "add something new"],
        "The speaker wants something set up: an alarm, an event, a list item or a contact.",
    ),
    "kind:delete": (
        ["alarm_remove", "calendar_remove", "lists_remove"],
        ["delete something", "remove something"],
        "The speaker wants something cancelled or removed.",
    ),
    "kind:play": (
        ["play_music", "play_podcasts", "play_audiobook", "play_radio", "play_game"],
        ["play something", "start playback"],
        "The speaker wants music, radio, a podcast, an audiobook or a game started.",
    ),
    "kind:send": (
        ["email_sendemail", "social_post", "takeaway_order", "transport_taxi", "transport_ticket"],
        ["send or order something", "book or send something"],
        "The speaker wants a message sent, a post made, or something ordered or booked.",
    ),
    "kind:setting": (
        [
            *("audio_volume_up", "audio_volume_down", "audio_volume_mute", "audio_volume_other"),
            "music_settings",
        ],
        ["change a setting", "adjust the device"],
        "The speaker wants the volume or the playback settings changed.",
    ),
    "kind:chat": (
        ["general_greet", "general_joke", "general_quirky"],
        ["chat", "small talk"],
        "The speaker is greeting, joking or just talking.",
    ),
    "kind:opinion": (
        ["music_likeness", "music_dislikeness"],
        ["give an opinion", "rate something"],
        "The speaker says whether they like something.",
    ),
}


def area_of(intent: str) -> str:
    return next(area for area, (scenarios, _, _) in AREAS.items() if scenario(intent) in scenarios)


def kind_of(intent: str) -> str:
    return next(kind for kind, (intents, _, _) in KINDS.items() if intent in intents)


def counts(rows: list[dict], key) -> Counter:
    """How often each area (or kind) is the answer, from the SLURP intents of `rows`."""
    return Counter(key(row["intent"]) for row in rows)


def text(key: str, style: str, detail: str, rng: random.Random) -> tuple[str, str | None]:
    """One option's (name, description or None): an area, an area offered whole, a kind, or an
    intent (named as in run 2)."""
    if key.startswith("group:"):
        _, names, descriptions = AREAS[key.removeprefix("group:")]
        name = f"{rng.choice(GROUP_PREFIXES)} {rng.choice(names)}"
        description = rng.choice(descriptions)
    elif key in AREAS:
        _, names, descriptions = AREAS[key]
        name, description = rng.choice(names), rng.choice(descriptions)
    elif key in KINDS:
        _, names, description = KINDS[key]
        name = rng.choice(names)
    else:
        return option(key, style, detail, held_out=False, rng=rng)
    name = FORMATS[style](name.split())
    match detail:
        case "name":
            return name, None
        case "name and description":
            return name, description
        case _:
            return description, None


def build(row: dict, keys: list[str], answer: str, kind: str, rng: random.Random) -> dict:
    """The question with these option keys, none_of_these added last, named and lettered."""
    style, detail = rng.choice(list(FORMATS)), rng.choice(DETAILS)
    keys = keys + [NONE]
    criteria = dict(text(key, style, detail, rng) for key in keys)
    if len(criteria) != len(keys):
        raise ValueError(f"two options got the same text: {list(criteria)}")
    question = {**row["question"], "criteria": criteria}
    regrouped = {**row, "question": question, "intents": keys, "answer": answer, "kind": kind}
    regrouped["naming"] = {"format": style, "detail": detail}
    return with_letters(regrouped, at_random=False)


def grouped_question(row: dict, weights: Counter, group_of, n_options: int, kind: str) -> dict:
    """The recording asked with areas (or kinds) as options: its own unless left out, then
    others drawn by how often each is the answer."""
    rng = random.Random(f"{SEED}:{row['audio']}:{kind}")
    own = group_of(row["intent"])
    answer = NONE if rng.random() < NONE_RATE else own
    k = min(n_options - 1 - (answer != NONE), len(weights) - 1)
    keys = sample_intents(weights, k, rng, exclude={own}) + ([own] if answer == own else [])
    rng.shuffle(keys)
    return build(row, keys, answer, kind, rng)


def mixed_question(row: dict, areas: Counter, intents: Counter, n_options: int) -> dict:
    """Some areas offered whole beside single intents from the other areas. The recording's own
    area is offered whole half the time, and then it's the answer; otherwise its intent is, unless
    it's left out. No single intent is offered beside its own area."""
    rng = random.Random(f"{SEED}:{row['audio']}:mixed")
    own = area_of(row["intent"])
    groups = sample_intents(areas, rng.randint(1, 3), rng, exclude={own})
    if rng.random() < 0.5:
        groups.append(own)
    if own in groups:
        answer = f"group:{own}"
    else:
        answer = NONE if rng.random() < NONE_RATE else row["intent"]
    covered = {intent for intent in intents if area_of(intent) in groups} | {row["intent"]}
    n_singles = max(n_options - 1 - len(groups) - (answer == row["intent"]), 0)
    singles = sample_intents(intents, min(n_singles, len(intents) - len(covered)), rng, covered)
    keys = [f"group:{area}" for area in groups] + singles
    keys += [row["intent"]] if answer == row["intent"] else []
    rng.shuffle(keys)
    return build(row, keys, answer, "mixed", rng)


def option_count(row: dict, low: int, high: int) -> int:
    return random.Random(f"{SEED}:{row['audio']}:regrouped options").randint(low, high)


def regrouped(row: dict, areas: Counter, intents: Counter) -> dict:
    """A train or devel question: the intent half the time (renamed as in run 2), the area a
    quarter, mixed levels a quarter."""
    draw = random.Random(f"{SEED}:{row['audio']}:regrouped").random()
    kind = next(name for name, upper in SHARES if draw < upper)
    if kind == "intent":
        return {**mixed(row), "kind": "intent"}
    if kind == "area":
        return grouped_question(row, areas, area_of, option_count(row, *AREA_OPTIONS), "area")
    return mixed_question(row, areas, intents, option_count(row, *MIXED_OPTIONS))


def kind_test(rows: list[dict], per_kind: int = KIND_TEST_PER_KIND) -> list[dict]:
    """Test recordings outside `iot`, the same number of each kind of request (seed 0), each
    asked for its kind with 4-8 options. Every kind is the answer equally often and drawn as a
    distractor equally often: "ask for information" is the answer for 41% of the recordings, so
    in their natural shares always picking it would score about that."""
    by_kind = defaultdict(list)
    for row in rows:
        if scenario(row["intent"]) != HELD_OUT_SCENARIO:
            by_kind[kind_of(row["intent"])].append(row)
    rng = random.Random(SEED)
    chosen = [
        row
        for kind in sorted(by_kind)
        for row in rng.sample(by_kind[kind], min(per_kind, len(by_kind[kind])))
    ]
    even = Counter(dict.fromkeys(KINDS, 1))
    return [
        grouped_question(row, even, kind_of, option_count(row, *KIND_OPTIONS), "kind of request")
        for row in chosen
    ]


def load_questions(name: str, root: Path = SLURP_DIR) -> list[dict]:
    with open(root / "questions" / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def main(root: Path = SLURP_DIR) -> None:
    train = load_questions("train", root)
    areas, intents = counts(train, area_of), Counter(row["intent"] for row in train)
    for split in ("train", "devel"):
        rows = [regrouped(row, areas, intents) for row in load_questions(split, root)]
        with open(root / "questions" / f"{split}_regrouped.jsonl", "w") as f:
            f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
        print(f"{split}: {len(rows):,} questions")
        for kind, n in Counter(q["kind"] for q in rows).most_common():
            share = [q for q in rows if q["kind"] == kind]
            none = sum(q["answer"] == NONE for q in share) / len(share)
            sizes = Counter(len(option_intents(q)) for q in share)
            print(
                f"  {kind}: {n:,} ({n / len(rows):.1%}), options {min(sizes)}-{max(sizes)}, "
                f"none_of_these {none:.1%}"
            )


if __name__ == "__main__":
    main()
