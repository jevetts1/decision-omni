"""Yes/no ("noul") questions from SLURP's labels (milestone 4): the intent, and which arguments
were said.

Intent: "Does the speaker want "create_alarm"?" about one option. Yes (YES_RATE of recordings)
asks about the recording's own intent; No asks about a distractor drawn as the choice questions
draw them, in proportion to how often each intent is the answer in real train recordings, so an
intent's name says little about the answer. The option is named as in run 2 (`names.option`):
one format, as a name, a description or both, from the training names in train and devel and
the held-out names in test, where `iot`'s intents have no others.

Argument: "Did the speaker say when?". SLURP labels the words that fill an argument (`date`,
`person`, `song_name`...: 55 entity types in the real recordings). GROUPS gathers the types a
listener would ask about the same way, each with two wordings. A group is asked about a
recording only when it is said in at least ASK_SHARE of its intent's real train recordings, so a
No is a missing argument ("set an alarm" with no time), not a question that makes no sense for
the request ("Did the speaker say which currency?" to "what's the weather"). The `general`
scenario (greetings, jokes, chat) gets no argument questions. Yes when the recording's sentence
has an entity of the group. Types in no group are LEFT_OUT, because SLURP labels them
inconsistently or they fit no single question; BLURS lists the groups a No could contradict when
one of them is in the sentence ("meet at lunch" has a `meal_type`, which says when), and those
groups aren't asked about that recording. Each recording draws one of its groups.

Both kinds are thinned to Yes and No equally often for each thing asked about (`noul.balanced`),
so the question text alone can't give the answer away.

HELD_OUT_SCENARIO (`iot`) stays out of train and devel, as answer and as distractor; test keeps
it. Two files ask about `iot` recordings only (the user's choice, 2026-11-01: keep both):
- iot_noul_intent.jsonl, strict: only `iot` intents are named (Yes the recording's own, No another
  `iot` intent), so "Yes when the option is new" gains nothing;
- iot_mixed_noul_intent.jsonl, realistic, as a harness would ask: No names a familiar intent about
  half the time. A familiar intent there is always a No, so the file is balanced overall, not per
  intent, and "Yes when the option is new" is its floor (about 75%).

Run from the repo root with `python -m decision_omni.data.slurp.noul` after
`decision_omni.data.slurp.questions`; it reads the choice rows and data/slurp/text/, and writes
<split>_noul_intent.jsonl, iot_noul_intent.jsonl and <split>_noul_argument.jsonl to
data/slurp/questions/.
"""

import random
from collections import Counter, defaultdict
from pathlib import Path

from ..choice import DETAILS, FORMATS, SEED, sample_intents
from ..noul import (
    YES_RATE,
    balanced,
    balanced_overall,
    blind_scores,
    familiar_and_unseen,
    intent_instructions,
    load_rows,
    noul_row,
    rule_accuracy,
    unbalanced_floor,
    unseen_rule,
    write_rows,
    yes_rates,
    yes_share,
)
from .load import SLURP_DIR, load_records
from .names import option
from .questions import HELD_OUT_SCENARIO, answer_weights, is_real, scenario
from .split import load_split

SPLITS = ("train", "devel", "test")
KEPT_FIELDS = ("slurp_id", "audio", "speaker", "unseen_speaker", "sentence", "intent")
ASK_SHARE = 0.10
NO_ARGUMENTS = {"general"}  # greetings, jokes and chat: "how are you today" says no "when"

GROUPS = {  # group: (SLURP entity types, wordings)
    "when": (
        ["date", "time", "timeofday", "general_frequency"],
        ["Did the speaker say when?", "Did the speaker give a time or date?"],
    ),
    "where": (
        ["place_name", "house_place"],
        ["Did the speaker say where?", "Did the speaker name a place?"],
    ),
    "who": (
        ["person", "relation"],
        ["Did the speaker say who?", "Did the speaker name a person?"],
    ),
    "what to play": (
        [
            "song_name",
            "artist_name",
            "playlist_name",
            "music_genre",
            "music_descriptor",
            "music_album",
            "radio_name",
            "podcast_name",
            "podcast_descriptor",
            "audiobook_name",
            "audiobook_author",
            "game_name",
            "game_type",
        ],
        [
            "Did the speaker name a song, artist, station, podcast, book or game?",
            "Did the speaker say which music, podcast, audiobook or game they mean?",
        ],
    ),
    "which app": (
        ["app_name", "transport_agency"],
        ["Did the speaker say which app or service?", "Did the speaker name an app or service?"],
    ),
    "which company": (
        ["business_name"],
        [
            "Did the speaker say which company?",
            "Did the speaker name a company, shop or restaurant?",
        ],
    ),
    "kind of place": (
        ["business_type"],
        [
            "Did the speaker say what kind of place?",
            "Did the speaker say what type of shop, restaurant or venue?",
        ],
    ),
    "what food": (
        ["food_type", "ingredient", "drink_type"],
        ["Did the speaker say what food?", "Did the speaker name a food or drink?"],
    ),
    "which list": (
        ["list_name"],
        ["Did the speaker say which list?", "Did the speaker name a list?"],
    ),
    "what event": (
        ["event_name"],
        ["Did the speaker say what the event is?", "Did the speaker name the event or meeting?"],
    ),
    "delivery or takeaway": (
        ["order_type"],
        [
            "Did the speaker say whether it's for delivery or takeaway?",
            "Did the speaker say delivery, takeaway or pickup?",
        ],
    ),
    "contact detail": (
        ["personal_info", "email_address"],
        [
            "Did the speaker say which contact detail, such as a phone number or email?",
            "Did the speaker mention a phone number, email address or other contact detail?",
        ],
    ),
    "how much": (
        ["change_amount"],
        ["Did the speaker say how much?", "Did the speaker give an amount or level?"],
    ),
    "which colour": (
        ["color_type"],
        ["Did the speaker say which colour?", "Did the speaker name a colour?"],
    ),
    "which word": (
        ["definition_word"],
        ["Did the speaker say which word?", "Did the speaker name the word they mean?"],
    ),
    "which currency": (
        ["currency_name"],
        ["Did the speaker say which currency?", "Did the speaker name a currency?"],
    ),
}
LEFT_OUT = {  # entity type in no group: why
    "news_topic": "often unlabelled: 'finance', 'automobiles', 'trending in tech'",
    "transport_type": "often unlabelled: 'train times for tomorrow', 'drive to the concert'",
    "device_type": "often unlabelled: 'switch off bedroom light', 'turn on plug'",
    "media_type": "mixes platforms (facebook), news sources (cnn) and kinds (audiobook, music)",
    "meal_type": "'lunch' is the event, the food or the time",
    "time_zone": "'eastern', 'london england': a place or a time",
    "coffee_type": "the coffee machine's own request: 'make a coffee' is unlabelled",
    "weather_descriptor": "'coat', 'sunny': no single question",
    "player_setting": "'resume', 'shuffle': the action, not an argument",
    "cooking_type": "'bake', 'boil': rare",
    "movie_name": "rare (16 in train)",
    "movie_type": "rare (10 in train)",
    "sport_type": "rare, and an event",
    "alarm_type": "rare (9 in train)",
    "joke_type": "'good', 'funny': no single question",
    "email_folder": "nearly always 'inbox'",
    "transport_name": "rare (9 in train)",
    "transport_descriptor": "rare (8 in train)",
    "query_detail": "synthetic recordings only",
}
BLURS = {  # entity type: groups a No could contradict when it is in the sentence
    "media_type": {"which app", "which company"},  # "post on facebook"
    "device_type": {"which app"},  # "gps"
    "business_name": {"where"},  # "directions to target"
    "meal_type": {"when", "what food"},  # "remind me at lunch", "order lunch"
    "time_zone": {"when", "where"},
    "coffee_type": {"what food"},
    "sport_type": {"what event"},  # "the red sox game"
    "alarm_type": {"what event"},  # "my wake up alarm"
    "movie_name": {"what to play"},
}
TYPE_GROUP = {kind: group for group, (kinds, _) in GROUPS.items() for kind in kinds}


def load_questions(name: str, root: Path = SLURP_DIR) -> list[dict]:
    """The choice question rows of one split: the recordings that get a question, with `iot`
    left out of train and devel and synthetic recordings out of train."""
    return load_rows(root / "questions" / f"{name}.jsonl")


def kept_fields(row: dict) -> dict:
    return {key: row[key] for key in KEPT_FIELDS if key in row}


def asked_intent(row: dict, weights: dict[str, int]) -> tuple[bool, str]:
    """Whether the question's answer is Yes, and the intent it asks about: the recording's own,
    or a distractor drawn in proportion to `weights`."""
    rng = random.Random(f"{SEED}:{row['audio']}:noul")
    if rng.random() < YES_RATE:
        return True, row["intent"]
    return False, sample_intents(weights, 1, rng, exclude={row["intent"]})[0]


def intent_question(row: dict, weights: dict[str, int], held_out_names: bool, file: str) -> dict:
    """The recording's "Does the speaker want ...?" question, its option named as run 2 names
    choice options: one format, and the name, the description or both."""
    answer, asked = asked_intent(row, weights)
    rng = random.Random(f"{SEED}:{row['audio']}:noul:names:{held_out_names}")
    style, detail = rng.choice(list(FORMATS)), rng.choice(DETAILS)
    name, description = option(asked, style, detail, held_out_names, rng)
    instructions = intent_instructions(name, description, rng)
    return noul_row(kept_fields(row), "slurp", "intent", file, instructions, answer, asked)


def intent_questions(rows: list[dict], weights: dict[str, int], file: str) -> list[dict]:
    """One question per recording, before balancing. Test and iot use the held-out names."""
    held_out_names = file not in ("train", "devel")
    return [intent_question(row, weights, held_out_names, file) for row in rows]


def entity_types(name: str, root: Path = SLURP_DIR) -> dict[int, list[str]]:
    """The entity types labelled in each sentence of a split, by `slurp_id`."""
    return {
        record["slurp_id"]: [entity["type"] for entity in record["entities"]]
        for record in load_records(name, root)
    }


def check_types(types: dict[int, list[str]]) -> None:
    """Refuse to run if an entity type is in no group and not knowingly left out."""
    unknown = {kind for kinds in types.values() for kind in kinds} - set(TYPE_GROUP) - set(LEFT_OUT)
    if unknown:
        raise ValueError(f"entity types in no group and not left out: {sorted(unknown)}")


def groups_said(kinds: list[str]) -> set[str]:
    return {TYPE_GROUP[kind] for kind in kinds if kind in TYPE_GROUP}


def blurred(kinds: list[str]) -> set[str]:
    return {group for kind in kinds for group in BLURS.get(kind, ())}


def askable_groups(train: list[dict], types: dict[int, list[str]]) -> dict[str, set[str]]:
    """For each intent, the groups said in at least ASK_SHARE of its real train recordings: the
    arguments that kind of request takes. `iot` included, for the test questions. Scenarios in
    NO_ARGUMENTS get none: they aren't requests, so nothing they leave out is missing."""
    recordings, said = Counter(), defaultdict(Counter)
    for row in train:
        if not is_real(row) or scenario(row["intent"]) in NO_ARGUMENTS:
            continue
        recordings[row["intent"]] += 1
        said[row["intent"]].update(groups_said(types[row["slurp_id"]]))
    return {
        intent: {group for group, n in said[intent].items() if n >= ASK_SHARE * total}
        for intent, total in recordings.items()
    }


def argument_question(
    row: dict, kinds: list[str], askable: dict[str, set[str]], file: str
) -> dict | None:
    """The recording's "Did the speaker say ...?" question about one of its intent's groups, or
    None if it has none to ask."""
    groups = sorted(askable.get(row["intent"], set()) - blurred(kinds))
    if not groups:
        return None
    rng = random.Random(f"{SEED}:{row['audio']}:noul:argument")
    group = rng.choice(groups)
    instructions = rng.choice(GROUPS[group][1])
    answer = group in groups_said(kinds)
    return noul_row(kept_fields(row), "slurp", "argument", file, instructions, answer, group)


def argument_questions(
    rows: list[dict], types: dict[int, list[str]], askable: dict[str, set[str]], file: str
) -> list[dict]:
    """One question per recording that has a group to ask about, before balancing."""
    questions = [argument_question(row, types[row["slurp_id"]], askable, file) for row in rows]
    return [q for q in questions if q is not None]


def summarise(name: str, questions: list[dict], raw: list[dict], recordings: int, train: list):
    """Counts and balance, the shortcut balancing removed (`raw` is before it), and the blind
    rules learned from `train`, on every file but train itself."""
    yes = sum(q["answer"] for q in questions)
    held_out = sum(scenario(q["intent"]) == HELD_OUT_SCENARIO for q in questions)
    print(
        f"{name}: {len(questions):,} questions from {recordings:,} recordings "
        f"({len(questions) / recordings:.1%}); Yes {yes:,}, No {len(questions) - yes:,}; "
        f"{HELD_OUT_SCENARIO} recordings {held_out:,}"
    )
    print(
        f"  before balancing: {len(raw):,} questions, Yes {yes_share(raw):.1%}; "
        f"Yes rate per asked, fitted to them, {unbalanced_floor(raw):.1%}"
    )
    if name != "train":
        scores = blind_scores(questions, train)
        print("  blind: " + ", ".join(f"{rule} {score:.1%}" for rule, score in scores.items()))


def summarise_arguments(questions: list[dict], raw: list[dict], train: list[dict]) -> None:
    """Questions per group, with the Yes rate before balancing, and what a rule that knows the
    intent (from the audio) but not the words reaches: the floor for an argument question."""
    asked = Counter(q["asked"] for q in questions)
    rates = yes_rates(raw)
    print(
        "  per group (Yes before balancing): "
        + ", ".join(f"{group} {n:,} ({rates[group]:.0%})" for group, n in asked.most_common())
    )

    def intent_and_group(row):
        return row["intent"], row["asked"]

    knows_intent = rule_accuracy(questions, yes_rates(train, intent_and_group), intent_and_group)
    print(f"  Yes rate per intent and group, from train (needs the intent): {knows_intent:.1%}")


def main(root: Path = SLURP_DIR) -> None:
    rows = {name: load_questions(name, root) for name in SPLITS}
    split_train = load_split("train", root)
    every = answer_weights(split_train)
    seen = answer_weights(split_train, HELD_OUT_SCENARIO)
    iot = {intent: n for intent, n in every.items() if scenario(intent) == HELD_OUT_SCENARIO}
    rows["iot"] = [row for row in rows["test"] if scenario(row["intent"]) == HELD_OUT_SCENARIO]
    weights = {"train": seen, "devel": seen, "test": every, "iot": iot}
    out = root / "questions"

    raw = {name: intent_questions(rows[name], weights[name], name) for name in weights}
    intents = {name: balanced(questions) for name, questions in raw.items()}
    print("Intent questions")
    for name, questions in intents.items():
        summarise(name, questions, raw[name], len(rows[name]), intents["train"])
        write_rows(out / f"{name}_noul_intent.jsonl", questions)
    mixed = intent_questions(rows["iot"], familiar_and_unseen(seen, iot), "iot_mixed")
    realistic = balanced_overall(mixed)
    summarise("iot_mixed", realistic, mixed, len(rows["iot"]), intents["train"])
    print(f"  floor, Yes when the intent is new: {unseen_rule(realistic, set(iot)):.1%}")
    write_rows(out / "iot_mixed_noul_intent.jsonl", realistic)

    types = {name: entity_types(name, root) for name in SPLITS}
    for split_types in types.values():
        check_types(split_types)
    askable = askable_groups(split_train, types["train"])
    print(
        f"\nArgument groups asked per intent (said in >= {ASK_SHARE:.0%} of its train recordings):"
    )
    for intent in sorted(every):
        print(f"  {intent}: {', '.join(sorted(askable.get(intent, ()))) or '-'}")
    raw = {name: argument_questions(rows[name], types[name], askable, name) for name in SPLITS}
    arguments = {name: balanced(questions) for name, questions in raw.items()}
    print("\nArgument questions")
    for name, questions in arguments.items():
        summarise(name, questions, raw[name], len(rows[name]), arguments["train"])
        summarise_arguments(questions, raw[name], arguments["train"])
        write_rows(out / f"{name}_noul_argument.jsonl", questions)


if __name__ == "__main__":
    main()
