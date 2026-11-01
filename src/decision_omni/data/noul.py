"""What every source's yes/no ("noul") questions built from labels share (milestone 4).

A noul question from a label asks about one thing: an intent or tool ("Does the speaker want
"create_alarm"?") or an argument ("Did the speaker say when?"). Each row keeps what it asked about
in `asked` and its answer as True (Yes) or False (No).

The question text is the only thing besides the audio a model sees, so any pattern in which
things get asked with which answer is a shortcut (`docs/concepts.md`, Shortcuts and blind
baselines). `balanced` removes the simplest one: for each thing asked about, Yes and No turn up
equally often, so learning "this intent is usually Yes" gains nothing. `blind_scores`
checks it: rules that read only the question should stay near 50%.

Intent and tool questions name their option as choice questions do (`choice.FORMATS` and
`choice.DETAILS`), in one of INTENT_TEMPLATES. The option sits in quotes, so a name, a
description or both read the same way inside the question.
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from .choice import SEED

YES_RATE = 0.5
INTENT_TEMPLATES = (
    'Does the speaker want "{option}"?',
    'Is the speaker asking for "{option}"?',
    'Does "{option}" match what the speaker wants?',
)


def option_text(name: str, description: str | None) -> str:
    """One option as a string: its name, `name: description` as a choice question lists it, or
    a description alone (which `option` returns as the name). A closing full stop is dropped,
    because the question mark follows it."""
    text = f"{name}: {description}" if description else name
    return text.rstrip(".")


def intent_instructions(name: str, description: str | None, rng: random.Random) -> str:
    """The "Does the speaker want ...?" question about one option, in a template drawn by `rng`."""
    return rng.choice(INTENT_TEMPLATES).format(option=option_text(name, description))


def noul_row(
    fields: dict, source: str, kind: str, file: str, instructions: str, answer: bool, asked: str
) -> dict:
    """A question row in the format every milestone 4 set shares. `fields` are the source row's
    own (audio, sentence, intent...); `file` (train, test, iot...) keeps ids unique when one
    recording is asked in two files."""
    return {
        **fields,
        "source": source,
        "kind": kind,
        "id": f"{source}/{file}/{fields['audio']}/{kind}",
        "question": {"type": "noul", "instructions": instructions},
        "answer": answer,
        "asked": asked,
        "weight": 1.0,
    }


def balanced(rows: list[dict]) -> list[dict]:
    """The rows, keeping for each asked value as many of its commoner answer as it has of the
    rarer, so Yes and No are equally common for each. Without it, an intent that is the answer
    more often than it is drawn as a distractor (or an argument that's usually said) would be a
    Yes from its name alone. Which rows are kept is drawn at random, seeded by their ids; the
    order is unchanged."""
    sides = defaultdict(list)
    for row in rows:
        sides[row["asked"], row["answer"]].append(row["id"])
    kept = set()
    for (asked, answer), ids in sides.items():
        n = len(sides.get((asked, not answer), []))
        ids = sorted(ids, key=lambda id_: random.Random(f"{SEED}:{id_}:keep").random())
        kept.update(ids[:n])
    return [row for row in rows if row["id"] in kept]


def balanced_overall(rows: list[dict]) -> list[dict]:
    """The rows thinned so Yes and No are equally common overall, for the files that name
    familiar and unseen options together. There a familiar option is only ever a No (the
    recording's own intent is unseen), so `balanced` would drop every question naming one."""
    sides = {True: [], False: []}
    for row in rows:
        sides[row["answer"]].append(row["id"])
    n = min(len(ids) for ids in sides.values())
    kept = set()
    for ids in sides.values():
        kept.update(sorted(ids, key=lambda id_: random.Random(f"{SEED}:{id_}:keep").random())[:n])
    return [row for row in rows if row["id"] in kept]


def familiar_and_unseen(seen: dict[str, float], unseen: dict[str, float]) -> dict[str, float]:
    """Distractor weights with the unseen options scaled to the same total as the familiar ones,
    so about half the No questions name an option training has seen, as a harness would."""
    scale = sum(seen.values()) / sum(unseen.values())
    return {**seen, **{name: n * scale for name, n in unseen.items()}}


def unseen_rule(rows: list[dict], unseen: set[str]) -> float:
    """Accuracy of answering Yes exactly when the option is one training never saw: the
    shortcut a file that names familiar and unseen options together leaves open."""
    return sum((row["asked"] in unseen) == row["answer"] for row in rows) / len(rows)


def yes_share(rows: list[dict]) -> float:
    return sum(row["answer"] for row in rows) / len(rows)


def yes_rates(rows: list[dict], key=lambda row: row["asked"]) -> dict:
    """For each value of `key` (by default what was asked about), how often the answer is Yes."""
    asked, yes = Counter(), Counter()
    for row in rows:
        asked[key(row)] += 1
        yes[key(row)] += row["answer"]
    return {value: yes[value] / asked[value] for value in asked}


def rule_accuracy(rows: list[dict], rates: dict, key=lambda row: row["asked"]) -> float:
    """Accuracy of answering Yes when `rates` (learned elsewhere) says Yes is the commoner answer
    for the row's `key`. Values `rates` has never seen get Yes."""
    right = sum((rates.get(key(row), 1.0) >= 0.5) == row["answer"] for row in rows)
    return right / len(rows)


def instructions(row: dict) -> str:
    return row["question"]["instructions"]


def words_rule_accuracy(train: list[dict], rows: list[dict]) -> float:
    """Accuracy of a logistic regression on the question's words and word pairs, fitted to
    train. It reads the whole question (template, name format, description words), so it would
    find a cue that a rule on `asked` alone misses."""
    vectorizer = CountVectorizer(ngram_range=(1, 2))
    model = LogisticRegression(max_iter=1000)
    model.fit(vectorizer.fit_transform(map(instructions, train)), [r["answer"] for r in train])
    guesses = model.predict(vectorizer.transform(map(instructions, rows)))
    return sum(guess == row["answer"] for guess, row in zip(guesses, rows)) / len(rows)


def blind_scores(rows: list[dict], train: list[dict]) -> dict[str, float]:
    """Accuracy of rules that read only the question, learned from the train questions: what a
    model could learn without listening. Near 50% means the question gives nothing away. Run on
    files other than train, so each rule is scored on questions it wasn't fitted to."""
    return {
        "always Yes": yes_share(rows),
        "Yes rate per asked, from train": rule_accuracy(rows, yes_rates(train)),
        "Yes rate per question text, from train": rule_accuracy(
            rows, yes_rates(train, instructions), instructions
        ),
        "logistic regression on the question's words, from train": words_rule_accuracy(train, rows),
    }


def unbalanced_floor(rows: list[dict]) -> float:
    """Before `balanced`: the accuracy of the Yes rate per asked value, fitted to the rows
    themselves. The shortcut that balancing removes."""
    return rule_accuracy(rows, yes_rates(rows))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def load_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]
