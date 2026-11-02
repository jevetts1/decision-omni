"""Typed `score` questions from NISQA, on 0-9 (milestone 4).

Every NISQA clip has five ratings, each the average of its listeners' votes on 1-5: overall
quality (MOS) and four quality dimensions, noisiness, colouration, discontinuity and loudness. All
of it is used (the user's choice), so each clip gives five questions, one per rating.

Direction: on every rating 5 is the good end. The corpus readmes don't say so; the crowd test's
template does (Microsoft's P.808 toolkit, `src/P808Template/P808_multi.html`: 5 "Not noisy",
"Uncolored", "Continuous", "Optimal loudness", 1 "Noisy", "Colored", "Discontinuous", "Sub-optimal
loudness"), and the corpus agrees: clean anchors score 4.1-4.6 on all five, while a 12 dB noise
anchor scores 1.3 on noisiness, 20% time clipping 1.2-1.5 on discontinuity, a 500-2500 Hz
band-pass 1.65 on colouration and a -20 dB level 2.0 on loudness. So every question is worded so
that more of what it asks about is better ("How free of noise...?"), with level 0 the bad end.

Scores: a rating x on 1-5 becomes (x - 1) / 4 * 9 on 0-9, kept as a float; the training step
decides how to turn it into a target. Only levels 0 and 9 are described, as a harness would ask;
1-8 are left empty. Each question has three wordings, one chosen per clip from a seed.

Splits: train = TRAIN_SIM + TRAIN_LIVE, devel = VAL_SIM + VAL_LIVE, and each of the three public
test sets on its own. LIVETALK is the only set that ships each listener's ratings, so only its
rows have `raters`.

Range test: the public test sets never reach level 0 or 9 on the four dimensions, so a score head
that keeps its answers near the middle would still look good on them. Part of devel's clips become
a range test with about RANGE_TARGET clips at every level of every rating, filled rarest level
first; a level with fewer clips in devel gives all it has, so devel keeps none there. A clip moves
with all five of its questions.

Run from the repo root with `python -m decision_omni.data.nisqa.questions`; it writes train,
devel, range and one file per test set to data/nisqa/questions/.
"""

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..score import LEVELS, end_criteria, level_counts, missing_audio, project, rmse
from .load import NISQA_DIR, TEST_SETS, load_clips

SEED = 0
OUT_DIR = Path("data/nisqa/questions")
SCALE = (1.0, 5.0)  # every rating is an average of listeners' 1-5 votes
SPLITS = {
    "train": ["NISQA_TRAIN_SIM", "NISQA_TRAIN_LIVE"],
    "devel": ["NISQA_VAL_SIM", "NISQA_VAL_LIVE"],
    **{name: [name] for name in TEST_SETS},
}
RANGE_TARGET = 20  # range test clips per rating and level, where devel has that many
DIMENSIONS = ["noi", "col", "dis", "loud"]  # the CSV columns load_clips leaves out
LIVETALK_RATINGS = "NISQA_TEST_LIVETALK/NISQA_TEST_LIVETALK_listening_test_ratings.csv"
LIVETALK_COLUMNS = {"mos": "QOE", "noi": "NOI", "col": "COL", "dis": "DIS", "loud": "LOU"}


@dataclass(frozen=True)
class Rating:
    column: str  # in NISQA_corpus_file.csv; its spread is `<column>_std`
    wordings: list[str]
    worst: str  # level 0
    best: str  # level 9


KINDS = {
    "mos": Rating(
        "mos",
        [
            "How would you rate the overall quality of this speech?",
            "How good is the overall sound quality of this recording?",
            "Rate the overall quality of the speech in this clip.",
        ],
        "Bad",
        "Excellent",
    ),
    "noisiness": Rating(
        "noi",
        [
            "How free of noise is this speech?",
            "How clean is this recording of background noise, hiss and hum?",
            "Rate this speech for noise, from very noisy to not noisy at all.",
        ],
        "Very noisy: hiss, hum or background noise",
        "Not noisy: clean and clear",
    ),
    "colouration": Rating(
        "col",
        [
            "How natural and uncoloured does this speech sound?",
            "How free is this voice of colouration, such as sounding thin, muffled or distant?",
            "Rate this speech for colouration, from heavily coloured to natural.",
        ],
        "Coloured: thin, muffled or distant",
        "Uncoloured: natural and direct",
    ),
    "discontinuity": Rating(
        "dis",
        [
            "How continuous is this speech?",
            "How smoothly does this speech flow, without gaps, dropouts or choppy parts?",
            "Rate this speech for discontinuity, from choppy to smooth.",
        ],
        "Discontinuous: choppy, with gaps or dropouts",
        "Continuous: smooth and steady",
    ),
    "loudness": Rating(
        "loud",
        [
            "How close to ideal is the loudness of this speech?",
            "How comfortable is the volume of this speech to listen to?",
            "Rate the loudness of this speech, from far too quiet or loud to just right.",
        ],
        "Far from ideal loudness: too quiet, too loud or uneven",
        "Ideal loudness: easy to hear and steady",
    ),
}


def load_ratings(sets: list[str], root: Path = NISQA_DIR) -> list[dict]:
    """`load_clips` plus the four dimension ratings and their spreads, which it leaves out
    because milestone 2 only asked about overall quality."""
    with open(root / "NISQA_corpus_file.csv") as f:
        extra = {row["filepath_deg"]: row for row in csv.DictReader(f) if row["db"] in sets}
    columns = [column for dim in DIMENSIONS for column in (dim, f"{dim}_std")]
    return [
        clip | {column: float(extra[clip["audio"]][column]) for column in columns}
        for clip in load_clips(sets, root)
    ]


def livetalk_raters(root: Path = NISQA_DIR) -> dict[str, dict[str, list[float]]]:
    """LIVETALK's own listener ratings: audio path -> CSV column -> each listener's rating, in
    listener order. Their means are the CSV's ratings; no other set ships them."""
    path = root / LIVETALK_RATINGS
    if not path.exists():
        return {}
    with open(path) as f:
        rows = sorted(csv.DictReader(f, delimiter=";"), key=lambda row: int(row["PID"]))
    raters = defaultdict(lambda: defaultdict(list))
    for row in rows:
        audio = f"NISQA_TEST_LIVETALK/deg/{row['Condition']}.wav"
        for column, name in LIVETALK_COLUMNS.items():
            raters[audio][column].append(float(row[name]))
    return raters


def clip_levels(clip: dict) -> dict[str, int]:
    """Each rating's whole level on 0-9, halves rounded up, as `level_counts` counts them."""
    return {
        kind: math.floor(project(clip[rating.column], SCALE) + 0.5)
        for kind, rating in KINDS.items()
    }


def range_clips(clips: list[dict], target: int = RANGE_TARGET) -> set[str]:
    """Audio paths of the clips that give every rating about `target` clips at each level.
    Levels are filled rarest first, and a chosen clip counts toward all five of its ratings."""
    cells = defaultdict(list)
    for clip in clips:
        for kind, level in clip_levels(clip).items():
            cells[kind, level].append(clip["audio"])
    rng = random.Random(SEED)
    chosen = set()
    for cell in sorted(cells, key=lambda cell: (len(cells[cell]), cell)):
        have = sum(audio in chosen for audio in cells[cell])
        pool = sorted(audio for audio in cells[cell] if audio not in chosen)
        rng.shuffle(pool)
        chosen.update(pool[: max(0, target - have)])
    return chosen


def split_range(clips: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """The splits with devel divided into devel and the range test."""
    held = range_clips(clips["devel"])
    return {
        **clips,
        "devel": [clip for clip in clips["devel"] if clip["audio"] not in held],
        "range": [clip for clip in clips["devel"] if clip["audio"] in held],
    }


def question_row(clip: dict, kind: str, raters: dict | None, root: Path = NISQA_DIR) -> dict:
    """One clip asked about one rating; the wording is fixed by the clip and the kind."""
    rating = KINDS[kind]
    raw = clip[rating.column]
    rng = random.Random(f"{SEED}:{clip['audio']}:{kind}")
    return {
        "source": "nisqa",
        "kind": kind,
        "id": f"{clip['set']}/{Path(clip['audio']).stem}/{kind}",
        "set": clip["set"],
        "audio": clip["audio"],
        "audio_dir": str(root),
        "question": {
            "type": "score",
            "instructions": rng.choice(rating.wordings),
            "criteria": end_criteria(rating.worst, rating.best),
        },
        "score": project(raw, SCALE),
        "raw": raw,
        "scale": list(SCALE),
        "raters": raters[rating.column] if raters else None,
        "weight": 1.0,
        "votes": clip["votes"],
        "std": clip[f"{rating.column}_std"],
        "lang": clip["language"],
        "condition": clip["condition"],
    }


def questions(clips: list[dict], raters: dict, root: Path = NISQA_DIR) -> list[dict]:
    """Every clip asked about all five ratings."""
    return [
        question_row(clip, kind, raters.get(clip["audio"]), root)
        for clip in clips
        for kind in KINDS
    ]


def summarise(splits: dict[str, list[dict]]) -> None:
    """Per split and kind on 0-9: count, mean, spread, the blind baseline (RMSE of always
    guessing train's mean; on train it equals the spread) and how many scores round to each
    level."""
    guess = {
        kind: statistics.fmean(r["score"] for r in splits["train"] if r["kind"] == kind)
        for kind in KINDS
    }
    for name, rows in splits.items():
        print(f"{name}: {len(rows) // len(KINDS):,} clips, {len(rows):,} questions")
        levels = "".join(f"{level:>6}" for level in range(LEVELS))
        print(f"  {'kind':<15}{'n':>7}{'mean':>7}{'sd':>6}{'blind':>7}  levels:{levels}")
        for kind in KINDS:
            scores = [r["score"] for r in rows if r["kind"] == kind]
            if not scores:  # devel is empty when the range test takes all its clips
                continue
            counts = "".join(f"{count:>6}" for count in level_counts(scores))
            print(
                f"  {kind:<15}{len(scores):>7,}{statistics.fmean(scores):>7.2f}"
                f"{statistics.pstdev(scores):>6.2f}{rmse(scores, guess[kind]):>7.2f}"
                f"         {counts}"
            )


def main(root: Path = NISQA_DIR, out: Path = OUT_DIR) -> None:
    raters = livetalk_raters(root)
    clips = split_range({name: load_ratings(sets, root) for name, sets in SPLITS.items()})
    splits = {name: questions(split, raters, root) for name, split in clips.items()}
    ids = [row["id"] for rows in splits.values() for row in rows]
    assert len(ids) == len(set(ids)), "question ids must be unique"
    summarise(splits)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        missing = missing_audio(rows)
        with_raters = sum(row["raters"] is not None for row in rows)
        print(f"{name}: {len(missing)} audio files missing, {with_raters:,} rows with raters")
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


if __name__ == "__main__":
    main()
