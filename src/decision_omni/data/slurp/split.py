"""SLURP split into train, devel and test recordings, with leakage removed and then checked.

SLURP's official split is by sentence, and it stays the main test. On top of it:
- train drops sentences whose ID or text is also in devel or test, and so does train_synthetic,
  which then joins train;
- 10% of the test speakers in each speaker group (gender and first language) are held out of
  train, so the held-out voices match the overall mix. Their devel and test recordings are marked
  `unseen_speaker`: the closest measure of how the model does on a new voice;
- intents are rebuilt as `scenario_action`, since some records hold only the action.

Run from the repo root with `python -m decision_omni.data.slurp.split`; it writes one JSONL file
per split to data/slurp/split/. Audio paths are relative to data/slurp/audio/.
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .load import SLURP_DIR, load_metadata, load_records

SEED = 0
HELD_OUT_SPEAKER_FRACTION = 0.1


def intent(record: dict) -> str:
    return f"{record['scenario']}_{record['action']}"


def recordings(record: dict, metadata: dict[int, dict], synthetic: bool = False) -> list[dict]:
    """One row per audio file of a sentence."""
    speakers = metadata.get(record["slurp_id"], {}).get("recordings", {})
    folder = "slurp_synth" if synthetic else "slurp_real"
    return [
        {
            "slurp_id": record["slurp_id"],
            "audio": f"{folder}/{recording['file']}",
            "speaker": None if synthetic else speakers[recording["file"]]["usrid"],
            "sentence": record["sentence"],
            "intent": intent(record),
        }
        for recording in record["recordings"]
    ]


def speaker_group(speaker: str) -> str:
    """A SLURP speaker ID starts with gender and first language: FE, FO, ME, MO or UNK."""
    return speaker.split("-")[0]


def held_out_speakers(rows: list[dict], fraction: float = HELD_OUT_SPEAKER_FRACTION) -> set[str]:
    """`fraction` of the speakers in each group, sampled separately (stratified sampling)."""
    groups = defaultdict(list)
    for speaker in sorted({row["speaker"] for row in rows}):
        groups[speaker_group(speaker)].append(speaker)
    rng = random.Random(SEED)
    return {
        speaker
        for group in sorted(groups)
        for speaker in rng.sample(groups[group], round(fraction * len(groups[group])))
    }


def check_no_leakage(split: dict[str, list[dict]], unseen: set[str]) -> None:
    """Raise if a sentence ID, sentence or held-out speaker is in train and in devel or test."""
    for name in ("devel", "test"):
        for key in ("slurp_id", "sentence"):
            shared = {row[key] for row in split["train"]} & {row[key] for row in split[name]}
            if shared:
                raise ValueError(
                    f"{len(shared)} {key} values in train and {name}: {sorted(shared)[:3]}"
                )
    leaked = unseen & {row["speaker"] for row in split["train"]}
    if leaked:
        raise ValueError(f"held-out speakers in train: {sorted(leaked)}")


def build_split(root: Path = SLURP_DIR) -> dict[str, list[dict]]:
    metadata = load_metadata(root)
    records = {name: load_records(name, root) for name in ("train", "devel", "test")}
    synthetic = load_records("train_synthetic", root)
    evaluation = records["devel"] + records["test"]
    evaluation_ids = {record["slurp_id"] for record in evaluation}
    evaluation_sentences = {record["sentence"] for record in evaluation}

    def clean(record: dict) -> bool:
        return (
            record["slurp_id"] not in evaluation_ids
            and record["sentence"] not in evaluation_sentences
        )

    devel = [row for record in records["devel"] for row in recordings(record, metadata)]
    test = [row for record in records["test"] for row in recordings(record, metadata)]
    unseen = held_out_speakers(test)
    for row in devel + test:
        row["unseen_speaker"] = row["speaker"] in unseen
    train = [
        row
        for record in records["train"]
        if clean(record)
        for row in recordings(record, metadata)
        if row["speaker"] not in unseen
    ]
    train += [
        row for record in synthetic if clean(record) for row in recordings(record, metadata, True)
    ]
    split = {"train": train, "devel": devel, "test": test}
    check_no_leakage(split, unseen)
    return split


def save_split(split: dict[str, list[dict]], root: Path = SLURP_DIR) -> None:
    out = root / "split"
    out.mkdir(exist_ok=True)
    for name, rows in split.items():
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def load_split(name: str, root: Path = SLURP_DIR) -> list[dict]:
    """One saved split: "train", "devel" or "test"."""
    with open(root / "split" / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def summarise(split: dict[str, list[dict]]) -> None:
    for name, rows in split.items():
        real = [row for row in rows if row["speaker"] is not None]
        unseen = [row for row in real if row.get("unseen_speaker")]
        print(
            f"{name:6} {len(rows):7,} recordings ({len(real):,} real, {len(rows) - len(real):,} "
            f"synthetic)  {len({row['slurp_id'] for row in rows}):6,} sentences  "
            f"{len({row['speaker'] for row in real}):4} speakers  {len(unseen):6,} unseen-speaker"
        )
    held_out = Counter(row["speaker"] for row in split["test"] if row["unseen_speaker"])
    print(f"held-out speakers ({len(held_out)}): {dict(sorted(held_out.items()))}")
    for name, speakers in [
        ("test", {row["speaker"] for row in split["test"]}),
        ("held out", held_out),
    ]:
        groups = Counter(speaker_group(speaker) for speaker in speakers)
        print(
            f"{name:8} speakers by group: " + "  ".join(f"{g} {groups[g]}" for g in sorted(groups))
        )


if __name__ == "__main__":
    split = build_split()
    summarise(split)
    save_split(split)
