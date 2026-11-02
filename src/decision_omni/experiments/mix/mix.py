"""The mixed training set for milestone 4: which questions, from which datasets, in what order.

Each dataset gives its own size up to CAP questions (examples-proportional mixing with a cap, as in
T5 and FLAN), so the largest ones (turn clips 72,930, NISQA 55,100) can't crowd out the others:
transfer to unseen tasks grows with the number of distinct tasks trained, not with more of one.
When2Call's tool calls are 14% of its action questions but 35% of its test, so they are drawn
up to WHEN2CALL_CALLS, repeating call items. Everything is shuffled together, so each update
mixes question types and datasets.

Each dataset draws from a generator of its own, seeded by its name, and the shuffle has another:
adding, removing or resizing one dataset leaves every other dataset's rows as they were, so two
runs that differ by one dataset train on the same rows of the rest (in a different order).

Devel checks use DEVEL_PER_DATASET questions drawn at random from each dataset's devel file.
A run records its rows (`save_mix`) and a resumed run reads them back (`load_mix`), so editing
this file never changes a run in progress. A run can also extend a recorded one with datasets it
didn't have (`extended_mix`): run 2 is run 1's rows plus STOP's.
"""

import json
import random
from pathlib import Path

DATA_DIR = Path("data")
CAP = 15_000  # questions per dataset at most
WHEN2CALL_CALLS = 0.35  # share of When2Call's action questions that are tool calls, as in test
DEVEL_PER_DATASET = 200
SEED = 0

# dataset: (train file, devel file), under data/
DATASETS = {
    "slurp_choice": ("slurp/questions/train_regrouped", "slurp/questions/devel_regrouped"),
    "audio2tool_choice": ("audio2tool/questions/train", "audio2tool/questions/devel"),
    "when2call": ("when2call/questions/train", "when2call/questions/devel"),
    "turn": ("smart_turn/questions/train", "smart_turn/questions/devel"),
    "slurp_intent_noul": (
        "slurp/questions/train_noul_intent",
        "slurp/questions/devel_noul_intent",
    ),
    "slurp_argument_noul": (
        "slurp/questions/train_noul_argument",
        "slurp/questions/devel_noul_argument",
    ),
    "audio2tool_noul": ("audio2tool/questions/train_noul", "audio2tool/questions/devel_noul"),
    "nisqa": ("nisqa/questions/train", "nisqa/questions/devel"),
    "speechocean762": ("speechocean762/questions/train", "speechocean762/questions/devel"),
    "crema_d": ("crema_d/questions/train", "crema_d/questions/devel"),
    "stop_choice": ("stop/questions/train", "stop/questions/devel"),
}


def load_rows(name: str) -> list[dict]:
    """A question file's rows, each tagged with its line number so a run can record its rows."""
    with open(DATA_DIR / f"{name}.jsonl") as f:
        return [json.loads(text) | {"line": line} for line, text in enumerate(f)]


def repeated(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n rows: each row equally often as far as n allows, the remainder drawn at random."""
    whole, rest = divmod(n, len(rows))
    return rows * whole + rng.sample(rows, rest)


def capped(rows: list[dict], cap: int, rng: random.Random) -> list[dict]:
    return rng.sample(rows, min(cap, len(rows)))


def when2call_rows(rows: list[dict], cap: int, rng: random.Random) -> list[dict]:
    """Every tool question, then action questions with calls at WHEN2CALL_CALLS; asking and
    refusing keep their natural ratio, drawn without repeats."""
    tools = [row for row in rows if row["kind"] == "tool"]
    actions = [row for row in rows if row["kind"] == "action"]
    calls = [row for row in actions if row["action"] == "call"]
    others = [row for row in actions if row["action"] != "call"]
    n_actions = min(cap, len(rows)) - len(tools)
    n_calls = round(n_actions * WHEN2CALL_CALLS)
    return tools + repeated(calls, n_calls, rng) + rng.sample(others, n_actions - n_calls)


def generator(seed: int, *names: str) -> random.Random:
    """A generator of its own for one draw: a string seed is hashed (SHA-512), so it gives the
    same numbers on every machine and in every run."""
    return random.Random(":".join([str(seed), *names]))


def train_share(dataset: str, seed: int = SEED) -> list[dict]:
    """One dataset's training rows for a run, tagged with the dataset."""
    rows, rng = load_rows(DATASETS[dataset][0]), generator(seed, dataset, "train")
    picked = when2call_rows(rows, CAP, rng) if dataset == "when2call" else capped(rows, CAP, rng)
    return [row | {"dataset": dataset} for row in picked]


def devel_share(dataset: str, seed: int = SEED) -> list[dict]:
    rows, rng = load_rows(DATASETS[dataset][1]), generator(seed, dataset, "devel")
    return [row | {"dataset": dataset} for row in capped(rows, DEVEL_PER_DATASET, rng)]


def training_mix(seed: int = SEED) -> list[dict]:
    """Every dataset's share, shuffled together."""
    mix = [row for dataset in DATASETS for row in train_share(dataset, seed)]
    generator(seed, "order").shuffle(mix)
    return mix


def devel_mix(seed: int = SEED) -> list[dict]:
    return [row for dataset in DATASETS for row in devel_share(dataset, seed)]


def interleaved(rows: list[dict], extra: list[dict], rng: random.Random) -> list[dict]:
    """`extra` rows put at random places among `rows`, which keep their own order."""
    total = len(rows) + len(extra)
    places = set(rng.sample(range(total), len(extra)))
    old, new = iter(rows), iter(extra)
    return [next(new) if i in places else next(old) for i in range(total)]


def extended_mix(base: Path, seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """A recorded run's rows plus every dataset it didn't have. The new rows go at random places
    among the old, which keep their order, so the two runs differ only by the new data (and the
    old rows' places on the learning-rate schedule stretch a little)."""
    train, devel = load_mix(base)
    new = [dataset for dataset in DATASETS if dataset not in {row["dataset"] for row in train}]
    extra = [row for dataset in new for row in train_share(dataset, seed)]
    generator(seed, "order", *new).shuffle(extra)
    train = interleaved(train, extra, generator(seed, "places", *new))
    return train, devel + [row for dataset in new for row in devel_share(dataset, seed)]


def save_mix(train_rows: list[dict], devel_rows: list[dict], path: Path) -> None:
    """A run's questions in order, as dataset and line number, so a resumed run reads exactly
    these rows whatever the mixing code has become since."""
    pairs = {
        "train": [[row["dataset"], row["line"]] for row in train_rows],
        "devel": [[row["dataset"], row["line"]] for row in devel_rows],
    }
    path.write_text(json.dumps(pairs))


def load_mix(path: Path) -> tuple[list[dict], list[dict]]:
    """The train and devel rows `save_mix` recorded, read back from the question files."""
    pairs = json.loads(path.read_text())
    files = {}

    def rows(split: str, index: int) -> list[dict]:
        out = []
        for dataset, line in pairs[split]:
            name = DATASETS[dataset][index]
            if name not in files:
                files[name] = load_rows(name)
            out.append(files[name][line] | {"dataset": dataset})
        return out

    return rows("train", 0), rows("devel", 1)
