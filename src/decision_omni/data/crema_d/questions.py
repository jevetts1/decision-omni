"""Typed `score` questions on emotional intensity from CREMA-D, on 0-9 (milestone 4).

CREMA-D (Cao et al. 2014, IEEE Transactions on Affective Computing; ODbL): 7,442 clips of 91
actors, each saying one of 12 sentences with one of six intended emotions. "It's eleven o'clock"
was also said at three intended levels (low, medium, high); every other sentence's level is
unspecified. Crowd raters judged each clip from the voice alone, about 9 per clip: they picked an
emotion or "No Emotion" (N, Neutral in the files), then set a slider from 0 to 100. After an
emotion the slider is its intensity; after No Emotion it is "the confidence level that there is
no perceivable emotion" (the paper). Only 12 sentences, so the words can't give the answer away.

Label: how intense an emotion the raters heard, averaged over raters, with each No Emotion
response counted as 0. A clip everyone heard as neutral scores 0; one that half heard as angry
at 80 and half as neutral scores 40. The file's own `meanEmoResp` averages the No Emotion
confidence in as if it were intensity, so a clip heard as clearly neutral scores high; it
correlates only 0.26 with this label. Read from the voice-only rows of `tabulatedVotes.csv`
(ids 1xxxxx; 2xxxxx are face-only and 3xxxxx audio-visual): each emotion's count of responses and
mean level give the label exactly. Each rater's own value is only in `finishedResponses.csv`
(22 MB, not downloaded), so `raters` is null. The per-rater rescaled levels (`*Norm`) correlate
0.99 with the raw ones and have gaps (NA), so the raw levels are used.

The intended level in the filename (LO, MD, HI, XX) is the actor's instruction, not what anyone
heard, so it is kept as `intended_level` and never used as the label.

Dropped: four clips whose ratings describe other audio than the WAV (the CREMA-D readme): the
MP3s raters heard of 1076_MTI_NEU_XX and 1064_TIE_SAD_XX were silent or empty,
1064_IEO_DIS_MD's was a one-minute compilation, and 1076_MTI_SAD_XX is silent in both.

Audio: the 16 kHz WAVs of the Hugging Face mirror (myleslinder/crema-d), which names one file
1040_ITH_SAD_X.wav.

Splits: by actor, so no voice is in two splits: the 91 actors shuffled with a seed and cut into
73 train, 9 devel and 9 test.

Scores: a label x on [low, high] becomes (x - low) / (high - low) * 9, kept as a float; here
x / 100 * 9. Only levels 0 and 9 are described, as a harness would ask; 1-8 are left empty. The
question has three wordings, one chosen per clip from a seed. RAVDESS (`ravdess/questions.py`)
asks the same question.

Run from the repo root with `python -m decision_omni.data.crema_d.questions`; it writes train,
devel and test .jsonl to data/crema_d/questions/.
"""

import csv
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

SEED = 0
CREMA_D_DIR = Path("data/crema_d")
AUDIO_DIR = CREMA_D_DIR / "audio" / "data" / "AudioWAV"
OUT_DIR = CREMA_D_DIR / "questions"
SCALE = (0.0, 100.0)  # the raters' slider
LEVELS = 10
SPLIT_SHARES = {"devel": 0.1, "test": 0.1}  # by actor; the rest is train

INSTRUCTIONS = [
    "How intense is the emotion in the speaker's voice?",
    "How strongly does the speaker's voice express an emotion?",
    "Rate the emotional intensity of the speaker's voice.",
]
LEAST = "Not intense at all: no emotion in the voice"
MOST = "Extremely intense: a very strong emotion"

EMOTIONS = {  # rater's letter in the votes file: name of its mean-level column
    "A": "Anger",
    "D": "Disgust",
    "F": "Fear",
    "H": "Happy",
    "S": "Sad",
}  # N, No Emotion, counts as intensity 0
INTENDED_EMOTIONS = {
    "ANG": "angry",
    "DIS": "disgusted",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}
INTENDED_LEVELS = {"LO": "low", "MD": "medium", "HI": "high", "XX": "unspecified"}
SENTENCES = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}
MISMATCHED = {"1076_MTI_NEU_XX", "1076_MTI_SAD_XX", "1064_TIE_SAD_XX", "1064_IEO_DIS_MD"}
AUDIO_NAMES = {"1040_ITH_SAD_XX": "1040_ITH_SAD_X.wav"}  # misnamed in the Hugging Face mirror


def project(value: float, scale: tuple[float, float]) -> float:
    """A label on [low, high] moved onto 0-9, unrounded, so every question has ten levels."""
    low, high = scale
    return (value - low) / (high - low) * (LEVELS - 1)


def criteria() -> list[str]:
    """Ten levels with only the ends described, as a harness would write them."""
    return [LEAST] + [""] * (LEVELS - 2) + [MOST]


def intensity_question(clip_id: str) -> dict:
    """The score question for one clip; its wording is fixed by the clip's id."""
    rng = random.Random(f"{SEED}:{clip_id}")
    return {"type": "score", "instructions": rng.choice(INSTRUCTIONS), "criteria": criteria()}


def parse_name(stem: str) -> dict:
    """What a filename says: 1001_IEO_HAP_LO is actor 1001 saying "It's eleven o'clock."
    meaning to sound happy at a low level."""
    actor, sentence, emotion, level = stem.split("_")
    return {
        "actor": int(actor),
        "emotion": INTENDED_EMOTIONS[emotion],
        "intended_level": INTENDED_LEVELS[level],
        "sentence": SENTENCES[sentence],
    }


def voice_votes(root: Path = CREMA_D_DIR) -> dict[str, dict]:
    """The voice-only row of `tabulatedVotes.csv` for every clip, by filename stem."""
    with open(root / "tabulatedVotes.csv") as f:
        return {row["fileName"]: row for row in csv.DictReader(f) if row[""].startswith("1")}


def intensity(votes: dict) -> float:
    """Mean intensity over all the clip's raters on 0-100, with No Emotion counted as 0. Each
    emotion's responses add their count times their mean level; an emotion nobody chose has
    mean -1 and count 0, so it adds nothing."""
    total = sum(
        int(votes[letter]) * float(votes[f"mean{name}Resp"])
        for letter, name in EMOTIONS.items()
        if int(votes[letter])
    )
    return total / int(votes["numResponses"])


def actor_splits(actors: list[int]) -> dict[int, str]:
    """Each actor's split: a seeded shuffle cut into devel, test and the rest train."""
    order = sorted(actors)
    random.Random(SEED).shuffle(order)
    splits = {}
    for name, share in SPLIT_SHARES.items():
        size = round(len(actors) * share)
        splits |= {actor: name for actor in order[:size]}
        order = order[size:]
    return splits | {actor: "train" for actor in order}


def question_row(stem: str, raw: float, split: str, audio_dir: Path = AUDIO_DIR) -> dict:
    """One clip as a score question, in the row format every milestone 4 score set shares."""
    clip_id = f"{stem}/intensity"
    return {
        "source": "crema_d",
        "kind": "intensity",
        "id": clip_id,
        "set": split,
        "audio": AUDIO_NAMES.get(stem, f"{stem}.wav"),
        "audio_dir": str(audio_dir),
        "question": intensity_question(clip_id),
        "score": project(raw, SCALE),
        "raw": raw,
        "scale": list(SCALE),
        "raters": None,  # each rater's value is only in finishedResponses.csv
        "weight": 1.0,
        **parse_name(stem),
    }


def questions(root: Path = CREMA_D_DIR, audio_dir: Path = AUDIO_DIR) -> dict[str, list[dict]]:
    """Every rated clip but the mismatched four, as rows grouped by split."""
    votes = {stem: row for stem, row in voice_votes(root).items() if stem not in MISMATCHED}
    splits = actor_splits(list({parse_name(stem)["actor"] for stem in votes}))
    grouped = {"train": [], "devel": [], "test": []}
    for stem in sorted(votes):
        split = splits[parse_name(stem)["actor"]]
        grouped[split].append(question_row(stem, intensity(votes[stem]), split, audio_dir))
    return grouped


def level_counts(scores: list[float]) -> list[int]:
    """How many scores round to each whole level, halves rounded up."""
    counts = [0] * LEVELS
    for score in scores:
        counts[math.floor(score + 0.5)] += 1
    return counts


def rmse(scores: list[float], guesses: list[float]) -> float:
    return math.sqrt(statistics.fmean((s - g) ** 2 for s, g in zip(scores, guesses)))


def group_means(rows: list[dict]) -> dict[tuple[str, str], float]:
    """Mean score for each intended emotion and level: what the actor's instruction alone
    predicts."""
    groups = {}
    for row in rows:
        groups.setdefault((row["emotion"], row["intended_level"]), []).append(row["score"])
    return {key: statistics.fmean(scores) for key, scores in groups.items()}


def intended_level_correlation(rows: list[dict]) -> tuple[int, float, float]:
    """How well the intended level (low 0, medium 1, high 2) tracks the perceived score, on the
    clips that have one: their count, Pearson and Spearman correlation."""
    order = {"low": 0, "medium": 1, "high": 2}
    leveled = [row for row in rows if row["intended_level"] in order]
    levels = [order[row["intended_level"]] for row in leveled]
    scores = [row["score"] for row in leveled]
    pearson = statistics.correlation(levels, scores)
    spearman = statistics.correlation(levels, scores, method="ranked")
    return len(leveled), pearson, spearman


def summarise(splits: dict[str, list[dict]], votes: dict[str, dict]) -> None:
    """Per split: clips, actors, raters per clip, the score's spread and its whole levels, and
    two blind baselines: always guessing train's mean, and guessing train's mean for the clip's
    intended emotion and level (the actor's instruction)."""
    mean = statistics.fmean(row["score"] for row in splits["train"])
    by_group = group_means(splits["train"])
    print(f"train mean score {mean:.3f}")
    for name, rows in splits.items():
        scores = [row["score"] for row in rows]
        raters = [int(votes[row["id"].split("/")[0]]["numResponses"]) for row in rows]
        instructed = [by_group[(row["emotion"], row["intended_level"])] for row in rows]
        print(
            f"{name}: {len(rows):,} clips, {len({row['actor'] for row in rows})} actors, "
            f"raters per clip median {statistics.median(raters)} (min {min(raters)}, max "
            f"{max(raters)}); score mean {statistics.fmean(scores):.2f}, sd "
            f"{statistics.pstdev(scores):.2f}; {sum(s == 0 for s in scores)} heard as neutral by "
            f"every rater (score 0)"
        )
        print(f"  levels 0-9: {level_counts(scores)}")
        print(f"  emotions: {dict(Counter(row['emotion'] for row in rows))}")
        print(
            f"  blind: train mean RMSE {rmse(scores, [mean] * len(scores)):.3f}; intended "
            f"emotion and level RMSE {rmse(scores, instructed):.3f}, Pearson "
            f"{statistics.correlation(instructed, scores):.3f}"
        )
        n, pearson, spearman = intended_level_correlation(rows)
        print(f"  intended level on its {n} clips: Pearson {pearson:.3f}, Spearman {spearman:.3f}")


def missing_audio(rows: list[dict]) -> list[str]:
    paths = {Path(row["audio_dir"]) / row["audio"] for row in rows}
    return sorted(str(path) for path in paths if not path.exists())


def main(root: Path = CREMA_D_DIR, out: Path = OUT_DIR) -> None:
    votes = voice_votes(root)
    print(
        f"{len(votes):,} clips rated from the voice; {len(MISMATCHED)} dropped: {sorted(MISMATCHED)}"
    )
    splits = questions(root)
    actors = [{row["actor"] for row in rows} for rows in splits.values()]
    assert sum(map(len, actors)) == len(set().union(*actors)), "an actor is in two splits"
    summarise(splits, votes)
    n, pearson, spearman = intended_level_correlation([r for rows in splits.values() for r in rows])
    print(
        f"all splits, intended level on its {n} clips: Pearson {pearson:.3f}, Spearman {spearman:.3f}"
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        print(f"{name}: {len(missing_audio(rows))} audio files missing")
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


if __name__ == "__main__":
    main()
