"""Yes/no ("noul") turn questions for the mixed LoRA (milestone 4): has the speaker finished?

Each clip is asked twice, in opposite directions: "Has the speaker finished their turn?" (Yes when
finished) and "Is the speaker still going?" (Yes when not). Asked only the first way, Yes would
always mean finished, and a lean towards Yes or No would pass for reading the label; asked both
ways, every clip is a Yes once and a No once. Each direction has three wordings, and each clip
draws one per direction from a fixed seed, so no single sentence becomes the cue.

Training uses the clips with the fewest shortcuts:
- the cut-off pairs (cut_train): each finished liva_1 or midcentury_1 recording, whole and cut
  once at a pause or inside speech, so speaker, start, loudness and trailing silence match
  across the labels;
- human_5's natural clips, the only training source for trailing off ("and...", "um...").
Natural liva_1 and midcentury_1 clips stay out: a probe on their first 2 s alone predicts the
label (AUC 0.82 and 1.00).

Devel is about 10% of those, drawn per recording for the cut-off pairs, so a recording's whole and
cut clips stay on one side, and per clip for human_5, which has no speaker field. The build
refuses to run if a training recording or clip also turns up in devel or a test file.

Cut clips shorter than every whole clip of their source are dropped (`without_unmatched_cuts`):
no whole clip shares their length, so no weighting can balance them.

Length still predicts the label (cut clips are shorter; human_5's unfinished clips are longer),
so training and devel rows carry `length_weights` (tools/weights.py), which multiply each
question's loss. They are computed within each clip source (liva_1, midcentury_1, human_5) and
rescaled so each source's rows average 1, which keeps each source's share of the loss equal to
its share of the rows. Within each source, not across cut_train as a whole: midcentury_1's
recordings are much shorter than liva_1's, and one set of length bands over both left
midcentury_1 69% finished by weight, a cue of its own.

Tests, each its own file, all weight 1: cut_test, test_human_5, test_sample (1,000 natural clips,
only to compare with Smart Turn), and the user's takes: own_trimmed (210 takes, each cut 0.3 s
after the last word) and own_paused (the 22 "pause inside" takes, trimmed and cut at the pause).

Run from the repo root with `python -m decision_omni.data.smart_turn.questions`; it writes
data/smart_turn/questions/.
"""

import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ...tools.weights import length_weights
from ..own.prompts import OWN_DIR
from .sample import SEED, SMART_TURN_DIR

OUT_DIR = SMART_TURN_DIR / "questions"
DEVEL_SHARE = 0.1
WORDINGS = {  # polarity -> wordings. Yes means finished for "finished", unfinished for the other
    "finished": [
        "Has the speaker finished their turn?",
        "Is the speaker done talking?",
        "Has the speaker said everything they meant to say?",
    ],
    "still going": [
        "Is the speaker still going?",
        "Is there more coming from the speaker?",
        "Is the speaker about to say more?",
    ],
}
TRAINING = [(SMART_TURN_DIR, "cut_train"), (SMART_TURN_DIR, "train_human_5")]
TESTS = {  # output file -> (folder, manifest name)
    "cut_test": (SMART_TURN_DIR, "cut_test"),
    "test_human_5": (SMART_TURN_DIR, "test_human_5"),
    "test_sample": (SMART_TURN_DIR, "test_sample"),
    "own_trimmed": (OWN_DIR, "trimmed"),
    "own_paused": (OWN_DIR, "paused"),
}


def load_clips(root: Path, name: str) -> list[dict]:
    """A manifest's clips, each tagged with its set and the folder its audio is in."""
    with open(root / f"{name}.jsonl") as f:
        return [{**json.loads(line), "set": name, "audio_dir": str(root / name)} for line in f]


def split_key(clip: dict) -> str:
    """What must stay on one side of the split: a cut-off pair's recording, otherwise the clip."""
    return clip.get("recording", clip["id"])


def split_of(clip: dict) -> str:
    """train or devel, fixed by the clip's split key alone, so reruns and reorderings agree."""
    return "devel" if random.Random(f"{SEED}:{split_key(clip)}").random() < DEVEL_SHARE else "train"


def identifiers(clips: list[dict]) -> set[str]:
    """Every clip ID and recording ID: a natural clip's ID is the recording ID of its cuts."""
    return {clip["id"] for clip in clips} | {c["recording"] for c in clips if "recording" in c}


def check_no_overlap(clips: list[dict], others: dict[str, list[dict]]) -> None:
    """Refuse to build if a training recording or clip also turns up in another set."""
    ours = identifiers(clips)
    for name, other in others.items():
        shared = ours & identifiers(other)
        print(f"  {name}: {len(shared)} recordings or clips shared with training")
        if shared:
            raise ValueError(f"{len(shared)} training recordings or clips are also in {name}")


def without_unmatched_cuts(clips: list[dict]) -> list[dict]:
    """The clips minus cut clips shorter than every whole clip of their source. No whole clip
    shares their length band, so weighting can't balance it, and length stays a cue there
    (midcentury_1's cuts under about 1.4 s kept its weighted length AUC at 0.59)."""
    shortest = defaultdict(lambda: float("inf"))
    for clip in clips:
        if clip.get("cut") == "none":
            shortest[clip["source"]] = min(shortest[clip["source"]], clip["seconds"])
    return [
        clip
        for clip in clips
        if clip.get("cut") in (None, "none") or clip["seconds"] >= shortest[clip["source"]]
    ]


def source_weights(clips: list[dict]) -> np.ndarray:
    """length_weights within each clip source, rescaled so each source's clips average 1."""
    sources = np.array([clip["source"] for clip in clips])
    seconds = np.array([clip["seconds"] for clip in clips])
    finished = np.array([clip["finished"] for clip in clips], dtype=int)
    weights = np.ones(len(clips))
    for source in sorted(set(sources)):
        mine = sources == source
        weighted = length_weights(seconds[mine], finished[mine])
        weights[mine] = weighted / weighted.mean()
    return weights


def wording(clip: dict, polarity: str) -> str:
    """One of the polarity's wordings, drawn from the clip and polarity alone."""
    rng = random.Random(f"{SEED}:{clip['set']}:{clip['id']}:{polarity}")
    return rng.choice(WORDINGS[polarity])


def question_row(clip: dict, polarity: str, weight: float) -> dict:
    """The clip asked one way round, in the row format every milestone 4 set shares."""
    return {
        "source": "smart_turn",
        "kind": "turn",
        "id": f"{clip['set']}/{clip['id']}/{polarity.replace(' ', '_')}",
        "set": clip["set"],
        "audio": clip["audio"],
        "audio_dir": clip["audio_dir"],
        "question": {"type": "noul", "instructions": wording(clip, polarity)},
        "answer": clip["finished"] == (polarity == "finished"),
        "finished": clip["finished"],
        "polarity": polarity,
        "seconds": clip["seconds"],
        "cut": clip.get("cut"),
        "weight": round(float(weight), 4),
    }


def questions(clips: list[dict], weights: np.ndarray | None = None) -> list[dict]:
    """Both questions for every clip, next to each other; weight 1 without `weights`."""
    weights = np.ones(len(clips)) if weights is None else weights
    return [
        question_row(clip, polarity, weight)
        for clip, weight in zip(clips, weights)
        for polarity in WORDINGS
    ]


def missing_audio(rows: list[dict]) -> list[str]:
    """Audio files the rows point to that don't exist."""
    paths = {Path(row["audio_dir"]) / row["audio"] for row in rows}
    return sorted(str(path) for path in paths if not path.exists())


def cue_auc(clips: list[dict], key: str, weights: np.ndarray) -> tuple[float, float]:
    """AUC of one clip feature alone for "finished", unweighted and weighted."""
    finished = [clip["finished"] for clip in clips]
    values = [clip[key] for clip in clips]
    return roc_auc_score(finished, values), roc_auc_score(finished, values, sample_weight=weights)


def blind_baselines(clips: list[dict], weights: np.ndarray) -> None:
    """Per training source and clip source: finished share by weight, and how well length and
    trailing silence alone predict "finished" (AUC, 0.5 = no information) before and after
    weighting."""
    groups = defaultdict(list)
    for i, clip in enumerate(clips):
        groups[clip["set"]].append(i)
        groups[f"  {clip['source']}"].append(i)
    print(f"    {'group':<18}{'clips':>7}{'finished by weight':>20}{'length':>16}{'silence':>16}")
    for name, indices in groups.items():
        mine, w = [clips[i] for i in indices], weights[indices]
        share = sum(wi for wi, clip in zip(w, mine) if clip["finished"]) / w.sum()
        cells = "".join(
            f"{'{:.3f} -> {:.3f}'.format(*cue_auc(mine, key, w)):>16}"
            for key in ("seconds", "trailing_silence")
        )
        print(f"    {name:<18}{len(mine):>7,}{share:>20.1%}{cells}")


def summarise(rows: list[dict]) -> None:
    """Clips per set and cut kind, Yes share overall and per wording, and the weights.

    Every clip is asked both ways, so Yes is 50% of the questions by construction; the share of
    finished clips is the label balance.
    """
    clips = [row for row in rows if row["polarity"] == "finished"]  # one row per clip
    weights = [row["weight"] for row in rows]
    yes = sum(row["answer"] for row in rows) / len(rows)
    finished = sum(row["finished"] for row in clips) / len(clips)
    print(
        f"    {len(clips):,} clips ({finished:.1%} finished), {len(rows):,} questions, Yes {yes:.1%}"
    )
    print(f"    clips per set {dict(Counter(row['set'] for row in clips))}")
    print(f"    clips per cut {dict(Counter(row['cut'] for row in clips))}")
    print(
        f"    weight min {min(weights):.3f}, median {statistics.median(weights):.3f}, "
        f"max {max(weights):.3f}, mean {statistics.fmean(weights):.3f}"
    )
    for polarity, wordings in WORDINGS.items():
        for text in wordings:
            asked = [row for row in rows if row["question"]["instructions"] == text]
            total = sum(row["weight"] for row in asked)
            yes = sum(row["weight"] for row in asked if row["answer"])
            print(
                f"      {polarity:<12}{text:<52}{len(asked):>7,}  Yes by weight {yes / total:.1%}"
            )


def write(name: str, rows: list[dict]) -> None:
    """Check every row's audio exists, print the summary, and write <name>.jsonl."""
    missing = missing_audio(rows)
    if missing:
        raise FileNotFoundError(f"{len(missing)} audio files missing, such as {missing[0]}")
    print(f"  {name}:")
    summarise(rows)
    with open(OUT_DIR / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)


def main() -> None:
    every = [clip for root, name in TRAINING for clip in load_clips(root, name)]
    pool = without_unmatched_cuts(every)
    print(f"dropped {len(every) - len(pool)} cut clips shorter than any whole clip of their source")
    splits = {
        split: [clip for clip in pool if split_of(clip) == split] for split in ("train", "devel")
    }
    tests = {name: load_clips(root, manifest) for name, (root, manifest) in TESTS.items()}
    print("overlap with training:")
    check_no_overlap(splits["train"], {"devel": splits["devel"]})
    check_no_overlap(pool, tests)

    OUT_DIR.mkdir(exist_ok=True)
    print("training and devel, weighted within each clip source:")
    for split, clips in splits.items():
        weights = source_weights(clips)
        print(f"  {split} blind baselines, AUC unweighted -> weighted:")
        blind_baselines(clips, weights)
        write(split, questions(clips, weights))
    print("tests, weight 1:")
    for name, clips in tests.items():
        write(name, questions(clips))


if __name__ == "__main__":
    main()
