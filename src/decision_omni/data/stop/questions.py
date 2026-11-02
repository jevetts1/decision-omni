"""Typed `choice` questions from STOP clips: what does the speaker want? (milestone 4)

STOP (Meta, 2022) is real speech of requests to an assistant in 8 domains, each with a TOP-style
parse. The answer is the outer intent (68 of them); nested inner intents are ignored. Options are
drawn as for SLURP (`data/choice.py`), from all 68 intents in proportion to how often each is the
answer in train: 2-26 in train and devel, 4-8 in test, `none_of_these` the answer 15% of the time,
lettered A, B, C... as the other mixed sources are. Each question names its options by the
intent's words in one format of `choice.FORMATS`, without descriptions; `UNSUPPORTED_<domain>`
becomes "other <domain> request".

Splits go by sentence (normalised text), since STOP repeats sentences across its splits: train is
STOP's train; devel is its eval without sentences heard in train; test is its test without
sentences in train or devel.

Train keeps at most CAP_PER_INTENT rows of each intent, and its distractors are drawn by those
capped counts; devel and test keep STOP's natural mix of intents, and their distractors are drawn
by train's natural counts, so in every split distractors follow the answers' own mix. STOP is lopsided (GET_WEATHER is 17% of train): uncapped, the frequent intents fill every
long option list and are right far more often than chance, so always picking the most frequent
option scored 20.7% on train against 11.5% chance (SLURP 14.7% against 11.4%). Capped at 725,
30,026 rows, it scores 13.2% against 11.5%. Both recordings of eval and test (_0 and _1) are kept. Held-out
actions (lights, plugs, vacuums, coffee machines) need nothing dropped: STOP has no device-control
intents, and its mentions of lights are Christmas lights, stop lights and light rail (agreed with
the user, 2026-11-01).

The manifests name eval and test folders `<domain>_eval_0`, but on disk they are `<domain>_eval`
(`audio_path`).

Run from the repo root with `python -m decision_omni.data.stop.questions`; it writes train, devel
and test .jsonl to data/stop/questions/.
"""

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..audio2tool.questions import blind_scores
from ..choice import (
    FORMATS,
    INSTRUCTIONS,
    MAX_OPTIONS,
    NONE,
    NONE_RATE,
    SEED,
    answer_rates,
    sample_intents,
    with_letters,
)

STOP_DIR = Path("data/stop/stop")
OUT_DIR = Path("data/stop/questions")
CAP_PER_INTENT = 725
OPTION_RANGES = {"train": (2, MAX_OPTIONS), "devel": (2, MAX_OPTIONS), "test": (4, 8)}
NONE_WORDS = ["none", "of", "these"]


def load_split(name: str) -> list[dict]:
    with open(STOP_DIR / "manifests" / f"{name}.tsv") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def audio_path(file_id: str) -> str:
    """The clip's path under STOP_DIR: eval_0/alarm_eval_0/x.wav is on disk as
    eval_0/alarm_eval/x.wav."""
    return re.sub(r"^(\w+_[01])/(\w+?_(?:eval|test))_[01]/", r"\1/\2/", file_id)


def intent(row: dict) -> str:
    """The outer intent of the parse: [IN:GET_WEATHER ...] -> GET_WEATHER."""
    return re.match(r"\[IN:(\w+)", row["seqlogical"]).group(1)


def splits() -> dict[str, list[dict]]:
    """Train, devel and test rows, no sentence in two of them."""
    train = load_split("train")
    heard = {row["normalized_utterance"] for row in train}
    devel = [row for row in load_split("eval") if row["normalized_utterance"] not in heard]
    heard |= {row["normalized_utterance"] for row in devel}
    test = [row for row in load_split("test") if row["normalized_utterance"] not in heard]
    return {"train": train, "devel": devel, "test": test}


def capped_per_intent(rows: list[dict], cap: int = CAP_PER_INTENT) -> list[dict]:
    """At most `cap` rows of each intent, drawn at random; rarer intents keep all theirs."""
    by_intent = defaultdict(list)
    for row in rows:
        by_intent[intent(row)].append(row)
    rng = random.Random(f"{SEED}:cap")
    return [
        row
        for name in sorted(by_intent)
        for row in rng.sample(by_intent[name], min(len(by_intent[name]), cap))
    ]


def words(name: str) -> list[str]:
    """An intent's lower-case words: CREATE_ALARM -> create alarm; UNSUPPORTED_WEATHER -> other
    weather request."""
    parts = name.lower().split("_")
    return ["other", *parts[1:], "request"] if parts[0] == "unsupported" else parts


def option_count(audio: str, low: int, high: int) -> int:
    return random.Random(f"{SEED}:{audio}:options").randint(low, high)


def option_intents_for(row: dict, weights: Counter, n_options: int, rng: random.Random) -> list:
    """The question's intents, without none_of_these: the answer unless it's left out, and
    distractors drawn by weight."""
    right = intent(row)
    answer = None if rng.random() < NONE_RATE else right
    n_distractors = n_options - 1 - (answer is not None)
    intents = sample_intents(weights, n_distractors, rng, exclude={right})
    intents += [answer] if answer else []
    rng.shuffle(intents)
    return intents


def question(row: dict, weights: Counter, n_options: int) -> dict:
    """The clip's question, its options named in one format and lettered A, B, C..."""
    audio = audio_path(row["file_id"])
    rng = random.Random(f"{SEED}:{audio}")
    intents = option_intents_for(row, weights, n_options, rng)
    style = rng.choice(list(FORMATS))
    names = [FORMATS[style](words(name)) for name in intents] + [FORMATS[style](NONE_WORDS)]
    if len(set(names)) != len(names):
        raise ValueError(f"two options got the same name: {names}")
    built = {
        "source": "stop",
        "domain": row["domain"],
        "sentence": row["utterance"],
        "gender": row["gender"],
        "native": row["native"],
        "audio": audio,
        "audio_dir": str(STOP_DIR),
        "intent": intent(row),
        "answer": intent(row) if intent(row) in intents else NONE,
        "question": {
            "type": "choice",
            "instructions": INSTRUCTIONS,
            "criteria": dict.fromkeys(names),
        },
        "intents": intents + [NONE],
        "naming": {"format": style, "detail": "name"},
    }
    return with_letters(built, at_random=False)


def summarise(questions: list[dict], counts: Counter, rates: dict) -> None:
    n_options = Counter(len(q["intents"]) for q in questions)
    none = sum(q["answer"] == NONE for q in questions) / len(questions)
    print(f"  options per question: {min(n_options)}-{max(n_options)}; none_of_these {none:.1%}")
    print(f"  domains: {dict(Counter(q['domain'] for q in questions).most_common())}")
    print(f"  intents answered: {len({q['intent'] for q in questions})}")
    scores = blind_scores(questions, counts, rates)
    print("  blind: " + ", ".join(f"{name} {score:.1%}" for name, score in scores.items()))


def main(out: Path = OUT_DIR) -> None:
    rows = splits()
    natural = Counter(intent(row) for row in rows["train"])
    rows["train"] = capped_per_intent(rows["train"])
    weights = {
        "train": Counter(intent(row) for row in rows["train"]),
        "devel": natural,
        "test": natural,
    }
    questions = {
        name: [
            question(
                row, weights[name], option_count(audio_path(row["file_id"]), *OPTION_RANGES[name])
            )
            for row in split
        ]
        for name, split in rows.items()
    }
    counts = Counter(q["intent"] for q in questions["train"])
    rates = answer_rates(questions["train"])
    out.mkdir(parents=True, exist_ok=True)
    for name, split in questions.items():
        print(f"{name}: {len(split):,} questions")
        summarise(split, counts, rates)
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in split)


if __name__ == "__main__":
    main()
