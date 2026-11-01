"""Typed `score` questions from speechocean762, on 0-9 (milestone 4).

speechocean762 (Zhang et al., Interspeech 2021; CC BY 4.0) is 5,000 English sentences read aloud
by 250 Mandarin speakers, half of them children, each scored 0-10 by five experts. Three
sentence-level questions per recording: pronunciation accuracy, fluency and prosody.
Completeness is left out: 99.5% of sentences score 10, so it would teach one answer.

Labels: `scores.json`'s sentence scores are the median of the five experts (true for all 5,000
sentences on all three scores), so they are whole numbers. The label here is the mean of the five
from `scores-detail.json`, a float, which keeps the experts' disagreement in the label; the median
stays in the row to compare with published results. A mean x on 0-10 becomes x * 0.9 on 0-9,
unrounded.

Only levels 0 and 9 are described, shortened from the README's lowest and highest bands, as a
harness would ask; 1-8 are left empty. Each question has three wordings, one chosen per recording
from a seed. The sentence the speaker read is kept in the row but not in the question.

Splits: the official train and test (no speaker in both), with devel 10% of train's 125 speakers,
drawn with a seed from the children and the adults separately, so no speaker is in both train and
devel and devel keeps train's mix of ages.

Run from the repo root with `python -m decision_omni.data.speechocean762.questions`; it writes
train, devel and test .jsonl to data/speechocean762/questions/.
"""

import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

SEED = 0
SPEECHOCEAN_DIR = Path("data/speechocean762/speechocean762")
OUT_DIR = Path("data/speechocean762/questions")
SCALE = (0.0, 10.0)  # every expert score is 0-10
LEVELS = 10
DEVEL_SHARE = 0.1
CHILD_AGE = 18  # speakers are 6-15 or 19-43, so any cut-off between splits them the same way


@dataclass(frozen=True)
class Rating:
    key: str  # in scores.json and scores-detail.json
    wordings: list[str]
    worst: str  # level 0
    best: str  # level 9


KINDS = {
    "accuracy": Rating(
        "accuracy",
        [
            "How accurate is the speaker's English pronunciation?",
            "How well does the speaker pronounce the words of this sentence?",
            "Rate the pronunciation of this sentence, from very poor to excellent.",
        ],
        "Extremely poor pronunciation: only one or two words can be recognised",
        "Excellent pronunciation: accurate, with no obvious mistakes",
    ),
    "fluency": Rating(
        "fluency",
        [
            "How fluent is this speech?",
            "How smoothly does the speaker read the sentence, without pauses or stammering?",
            "Rate the fluency of this speech, from very broken to fully fluent.",
        ],
        "Very broken: lots of pauses, repetition and stammering",
        "Fluent: no noticeable pauses or stammering",
    ),
    "prosody": Rating(
        "prosodic",
        [
            "How natural are the intonation and rhythm of this speech?",
            "How native-like are the speaker's intonation, rhythm and speed?",
            "Rate the prosody of this speech, from poor to native-like.",
        ],
        "Poor intonation, many pauses and stammers; cannot finish the sentence",
        "Correct intonation at a steady speed, with rhythm, like a native speaker",
    ),
}


def project(value: float, scale: tuple[float, float]) -> float:
    """A label on [low, high] moved onto 0-9, unrounded, so every question has ten levels."""
    low, high = scale
    return (value - low) / (high - low) * (LEVELS - 1)


def end_criteria(worst: str, best: str) -> list[str]:
    """Ten levels with only the ends described, as a harness would write them."""
    return [worst] + [""] * (LEVELS - 2) + [best]


def read_table(path: Path) -> dict[str, str]:
    """A Kaldi data file: one `key value` line per entry, split at the first space or tab."""
    with open(path) as f:
        return dict(line.rstrip("\n").split(maxsplit=1) for line in f if line.strip())


def load_recordings(split: str, root: Path = SPEECHOCEAN_DIR) -> list[dict]:
    """One row per recording in an official split, from its Kaldi folder; `audio` is relative
    to `root`."""
    folder = root / split
    wavs, speakers = read_table(folder / "wav.scp"), read_table(folder / "utt2spk")
    texts, ages = read_table(folder / "text"), read_table(folder / "spk2age")
    return [
        {
            "utt": utt,
            "audio": wav,
            "speaker": speakers[utt],
            "age": int(ages[speakers[utt]]),
            "text": texts[utt],
        }
        for utt, wav in wavs.items()
    ]


def devel_speakers(recordings: list[dict], share: float = DEVEL_SHARE) -> set[str]:
    """A seeded draw of `share` of the children and `share` of the adults, so devel shares no
    speaker with train. Drawn per age group because children score higher and agree more
    (train accuracy 7.3 against 6.5 on 0-9, spread 0.8 against 1.7): an unstratified draw of 12
    speakers came out 3 children and 9 adults, making devel look harder than train or test."""
    rng = random.Random(SEED)
    chosen = set()
    for child in (True, False):
        group = sorted({r["speaker"] for r in recordings if (r["age"] < CHILD_AGE) == child})
        chosen |= set(rng.sample(group, round(len(group) * share)))
    return chosen


def load_scores(name: str, root: Path = SPEECHOCEAN_DIR) -> dict:
    with open(root / "resource" / name) as f:
        return json.load(f)


def question_row(
    recording: dict, kind: str, split: str, experts: dict, official: dict, root: Path
) -> dict:
    """One recording asked about one score; the label is the mean of the five experts."""
    rating = KINDS[kind]
    raters = experts[recording["utt"]][rating.key]
    raw = statistics.fmean(raters)
    rng = random.Random(f"{SEED}:{recording['utt']}:{kind}")
    return {
        "source": "speechocean762",
        "kind": kind,
        "id": f"{recording['utt']}/{kind}",
        "set": split,
        "audio": recording["audio"],
        "audio_dir": str(root),
        "question": {
            "type": "score",
            "instructions": rng.choice(rating.wordings),
            "criteria": end_criteria(rating.worst, rating.best),
        },
        "score": project(raw, SCALE),
        "raw": raw,
        "scale": list(SCALE),
        "raters": raters,
        "weight": 1.0,
        "median": official[recording["utt"]][rating.key],
        "std": statistics.stdev(raters),
        "speaker": recording["speaker"],
        "age": recording["age"],
        "text": recording["text"],
    }


def questions(
    recordings: list[dict], split: str, experts: dict, official: dict, root: Path
) -> list[dict]:
    """Every recording asked about all three scores."""
    return [
        question_row(recording, kind, split, experts, official, root)
        for recording in recordings
        for kind in KINDS
    ]


def split_recordings(root: Path = SPEECHOCEAN_DIR) -> dict[str, list[dict]]:
    """train, devel (held-out train speakers) and test recordings."""
    train = load_recordings("train", root)
    devel = devel_speakers(train)
    return {
        "train": [r for r in train if r["speaker"] not in devel],
        "devel": [r for r in train if r["speaker"] in devel],
        "test": load_recordings("test", root),
    }


def level_counts(scores: list[float]) -> list[int]:
    """How many scores round to each whole level, halves rounded up."""
    counts = [0] * LEVELS
    for score in scores:
        counts[math.floor(score + 0.5)] += 1
    return counts


def rmse(scores: list[float], guess: float) -> float:
    return math.sqrt(statistics.fmean((score - guess) ** 2 for score in scores))


def summarise(splits: dict[str, list[dict]]) -> None:
    """Per split and kind on 0-9: count, mean, spread, the blind baseline (RMSE of always
    guessing train's mean; on train it equals the spread) and how many scores round to each
    level."""
    guess = {
        kind: statistics.fmean(r["score"] for r in splits["train"] if r["kind"] == kind)
        for kind in KINDS
    }
    for name, rows in splits.items():
        speakers = {r["speaker"] for r in rows}
        children = len({r["speaker"] for r in rows if r["age"] < 18})
        print(
            f"{name}: {len(rows) // len(KINDS):,} recordings, {len(rows):,} questions, "
            f"{len(speakers)} speakers ({children} under 18)"
        )
        levels = "".join(f"{level:>6}" for level in range(LEVELS))
        print(f"  {'kind':<10}{'n':>7}{'mean':>7}{'sd':>6}{'blind':>7}  levels:{levels}")
        for kind in KINDS:
            scores = [r["score"] for r in rows if r["kind"] == kind]
            counts = "".join(f"{count:>6}" for count in level_counts(scores))
            print(
                f"  {kind:<10}{len(scores):>7,}{statistics.fmean(scores):>7.2f}"
                f"{statistics.pstdev(scores):>6.2f}{rmse(scores, guess[kind]):>7.2f}"
                f"         {counts}"
            )


def missing_audio(rows: list[dict]) -> list[str]:
    paths = {Path(row["audio_dir"]) / row["audio"] for row in rows}
    return sorted(str(path) for path in paths if not path.exists())


def main(root: Path = SPEECHOCEAN_DIR, out: Path = OUT_DIR) -> None:
    experts = load_scores("scores-detail.json", root)
    official = load_scores("scores.json", root)
    splits = {
        name: questions(recordings, name, experts, official, root)
        for name, recordings in split_recordings(root).items()
    }
    ids = [row["id"] for rows in splits.values() for row in rows]
    assert len(ids) == len(set(ids)), "question ids must be unique"
    summarise(splits)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        print(f"{name}: {len(missing_audio(rows))} audio files missing")
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


if __name__ == "__main__":
    main()
