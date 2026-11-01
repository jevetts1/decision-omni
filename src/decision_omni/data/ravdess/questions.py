"""Typed `score` questions on emotional intensity from RAVDESS, for testing only (milestone 4).

RAVDESS (Livingstone & Russo 2018, PLOS ONE; CC BY-NC-SA 4.0): 1,440 speech recordings by 24
actors, each saying "Kids are talking by the door." or "Dogs are sitting by the door." with one
of eight intended emotions, at an intended intensity of normal or strong (neutral only normal),
twice. The filename encodes all of it (Zenodo record 1188976): 03-01-06-02-01-01-12 is
audio-only, speech, fearful, strong, "Kids", first repetition, actor 12.

Label: the perceived intensity, from the paper's S1 Table ("Validity task measures for all
stimuli", pone.0196391.s004.xlsx in data/ravdess/). Its Speech sheet has one row per recording
and modality (audio-video, video-only, audio-only); each was rated by 10 raters on 1 ("very
weak") to 5 ("very strong"), told "Strength is how intense the emotion was". The audio-only rows
(filenames 03-..., the files on disk) and their mean, `Intensity(M)`, are used. Each rater's
rating is only in the S5 Table (raw responses, 3.0 MB, not downloaded), so `raters` is null.

The intended intensity in the filename is the actor's instruction, not what anyone heard, so it
is kept as `intended_level` and never used as the label.

Neutral is left out (96 clips): the authors say it "does not have a meaningful intensity"
rating, and its mean (3.17) equals calm's at normal intensity (3.16). CREMA-D's label puts a
voice with no emotion at 0, so these would ask the model for the opposite of what it learned.

Scores: (x - 1) / 4 * 9, unrounded, with CREMA-D's question and wordings
(`crema_d/questions.py`). Nothing here is trained on: every row is in `test`.

Run from the repo root with `python -m decision_omni.data.ravdess.questions`; it writes
data/ravdess/questions/test.jsonl.
"""

import json
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

from ..crema_d.questions import (
    group_means,
    intensity_question,
    level_counts,
    missing_audio,
    project,
    rmse,
)

RAVDESS_DIR = Path("data/ravdess")
AUDIO_DIR = RAVDESS_DIR / "audio"
RATINGS = RAVDESS_DIR / "pone.0196391.s004.xlsx"
SPEECH_SHEET = "xl/worksheets/sheet1.xml"  # the first sheet, Speech; the second is Song
OUT_DIR = RAVDESS_DIR / "questions"
CREMA_D_TRAIN = Path("data/crema_d/questions/train.jsonl")
SCALE = (1.0, 5.0)  # very weak to very strong
RATERS_PER_CLIP = 10  # the paper; every mean in the table is a multiple of 0.1
XLSX = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgusted",
    "08": "surprised",
}
INTENDED_LEVELS = {"01": "normal", "02": "strong"}
SENTENCES = {"01": "Kids are talking by the door.", "02": "Dogs are sitting by the door."}


def cell_value(cell: ET.Element, shared: list[str]) -> str | None:
    """A cell's text. Text cells (type "s") hold an index into the workbook's shared strings."""
    value = cell.find(f"{XLSX}v")
    if value is None:
        return None
    return shared[int(value.text)] if cell.get("t") == "s" else value.text


def read_speech_sheet(path: Path = RATINGS) -> list[dict]:
    """The S1 Table's Speech sheet, one dict per row keyed by the header in its second row (the
    first only groups the columns). Read with the standard library, since the project has no
    spreadsheet package: an .xlsx is a zip of XML files."""
    with zipfile.ZipFile(path) as book:
        strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
        sheet = ET.fromstring(book.read(SPEECH_SHEET))
    shared = ["".join(t.text or "" for t in item.iter(f"{XLSX}t")) for item in strings]
    rows = [
        {re.match("[A-Z]+", cell.get("r"))[0]: cell_value(cell, shared) for cell in row}
        for row in sheet.iter(f"{XLSX}row")
    ]
    header = rows[1]
    return [{header[col]: value for col, value in row.items()} for row in rows[2:]]


def parse_name(filename: str) -> dict:
    """What a filename says, for the fields every intensity row keeps."""
    _, _, emotion, level, sentence, _, actor = Path(filename).stem.split("-")
    return {
        "actor": int(actor),
        "emotion": EMOTIONS[emotion],
        "intended_level": INTENDED_LEVELS[level],
        "sentence": SENTENCES[sentence],
    }


def agrees_with_name(rating: dict) -> bool:
    """Whether the table's own emotion and intensity columns say what the filename does."""
    named = parse_name(rating["Filename"])
    return (
        named["intended_level"] == rating["Intensity"].lower()
        and named["emotion"][:4] == rating["Emotion"].lower()[:4]
    )


def audio_only(rows: list[dict]) -> list[dict]:
    """The audio-only speech ratings, one per file on disk."""
    return [row for row in rows if row["Modality"] == "AO" and row["Channel"] == "Speech"]


def question_row(rating: dict, audio_dir: Path = AUDIO_DIR) -> dict:
    """One rated recording as a score question, in the shared milestone 4 row format."""
    stem = Path(rating["Filename"]).stem
    named = parse_name(rating["Filename"])
    raw = float(rating["Intensity(M)"])
    clip_id = f"{stem}/intensity"
    return {
        "source": "ravdess",
        "kind": "intensity",
        "id": clip_id,
        "set": "test",
        "audio": f"Actor_{named['actor']:02d}/{rating['Filename']}",
        "audio_dir": str(audio_dir),
        "question": intensity_question(clip_id),
        "score": project(raw, SCALE),
        "raw": raw,
        "scale": list(SCALE),
        "raters": None,  # each rater's rating is only in the S5 Table
        "weight": 1.0,
        **named,
    }


def questions(ratings: list[dict], audio_dir: Path = AUDIO_DIR) -> list[dict]:
    """Every audio-only recording but the neutral ones, sorted by filename."""
    kept = [r for r in audio_only(ratings) if parse_name(r["Filename"])["emotion"] != "neutral"]
    return [question_row(rating, audio_dir) for rating in sorted(kept, key=lambda r: r["Filename"])]


def rating_noise(ratings: list[dict]) -> float:
    """The median standard error of a clip's mean rating (SD over √10), on 0-9: how far a
    label could move with another 10 raters."""
    low, high = SCALE
    errors = [float(r["Intensity(SD)"]) / RATERS_PER_CLIP**0.5 for r in ratings]
    return statistics.median(errors) / (high - low) * 9


def crema_d_train_mean() -> float | None:
    """CREMA-D train's mean score, the blind guess a model trained there would carry over."""
    if not CREMA_D_TRAIN.exists():
        return None
    with open(CREMA_D_TRAIN) as f:
        return statistics.fmean(json.loads(line)["score"] for line in f)


def summarise(rows: list[dict], ratings: list[dict]) -> None:
    """The score's spread and whole levels, rating noise, and blind baselines: always guessing
    CREMA-D train's mean or this set's own mean, and how much the intended level and emotion
    alone explain (their means are fitted on this set, so that one flatters them)."""
    scores = [row["score"] for row in rows]
    mean = statistics.fmean(scores)
    print(
        f"test: {len(rows):,} clips, {len({row['actor'] for row in rows})} actors, "
        f"{RATERS_PER_CLIP} raters per clip; score mean {mean:.2f}, sd "
        f"{statistics.pstdev(scores):.2f}, min {min(scores):.2f}, max {max(scores):.2f}"
    )
    print(f"  levels 0-9: {level_counts(scores)}")
    print(f"  emotions: {dict(Counter(row['emotion'] for row in rows))}")
    print(f"  rating noise (median SD / sqrt(10)) on 0-9: {rating_noise(ratings):.3f}")
    crema_d = crema_d_train_mean()
    if crema_d is not None:
        print(
            f"  blind: CREMA-D train mean {crema_d:.3f}, RMSE {rmse(scores, [crema_d] * len(scores)):.3f}"
        )
    print(f"  blind: own mean RMSE {rmse(scores, [mean] * len(scores)):.3f}")
    strong = [float(row["intended_level"] == "strong") for row in rows]
    print(
        f"  intended level (normal 0, strong 1): Pearson "
        f"{statistics.correlation(strong, scores):.3f}, Spearman "
        f"{statistics.correlation(strong, scores, method='ranked'):.3f}"
    )
    by_group = group_means(rows)
    instructed = [by_group[(row["emotion"], row["intended_level"])] for row in rows]
    print(
        f"  intended emotion and level (in-sample means): Pearson "
        f"{statistics.correlation(instructed, scores):.3f}, RMSE {rmse(scores, instructed):.3f}"
    )


def main(path: Path = RATINGS, out: Path = OUT_DIR) -> None:
    ratings = audio_only(read_speech_sheet(path))
    disagree = [r["Filename"] for r in ratings if not agrees_with_name(r)]
    print(f"{len(ratings):,} audio-only speech ratings; {len(disagree)} disagree with their names")
    rows = questions(ratings)
    print(f"{len(ratings) - len(rows)} neutral clips left out")
    kept = {row["audio"].split("/")[1] for row in rows}
    summarise(rows, [r for r in ratings if r["Filename"] in kept])
    print(f"test: {len(missing_audio(rows))} audio files missing")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "test.jsonl", "w") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


if __name__ == "__main__":
    main()
