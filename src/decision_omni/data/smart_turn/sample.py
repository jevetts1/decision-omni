"""A fixed sample of Smart Turn v3.2 clips: test clips for the "finished?" baseline, train clips
for the linear readout.

Keeps the real (not synthetic) English clips, then draws the same fraction from each source and
label (stratified sampling), so the sample has the same mix as its split. Each clip is written
out unchanged as FLAC, so it can be played with `afplay`, and the manifest records its source,
label, length and trailing silence.

It also prints blind baselines: how well clip length alone, and trailing silence alone, separate
finished from unfinished clips. If either does well, the model could score by hearing silence
rather than tone of voice.

Run from the repo root with `python -m decision_omni.data.smart_turn.sample`; it writes 1,000
test clips to data/smart_turn/test_sample/ and the manifest to data/smart_turn/test_sample.jsonl.
`python -m decision_omni.data.smart_turn.sample train 10000` writes train_sample/ and
train_sample.jsonl the same way, and `python -m decision_omni.data.smart_turn.sample train all
human_5` writes every clip from one source to train_human_5/ and train_human_5.jsonl.
"""

import io
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from ...model.metrics import auc

SMART_TURN_DIR = Path("data/smart_turn")
LABEL_COLUMNS = ["id", "language", "synthetic", "dataset", "endpoint_bool"]
SAMPLE_SIZE = 1000
SEED = 0
SILENCE_DB = 40  # this much quieter than the loudest part of the clip counts as silence
FRAME, HOP = 400, 160  # 25 ms frames every 10 ms at 16 kHz, like the model's spectrogram


def load_labels(split: str = "test", root: Path = SMART_TURN_DIR) -> list[dict]:
    """Every clip's label columns, without the audio, plus the shard it is in."""
    return [
        {**row, "shard": shard.name}
        for shard in sorted((root / split).glob("*.parquet"))
        for row in pq.read_table(shard, columns=LABEL_COLUMNS).to_pylist()
    ]


def real_english(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["language"] == "eng" and not row["synthetic"]]


def stratified_sample(rows: list[dict], n: int = SAMPLE_SIZE) -> list[dict]:
    """The same fraction of each (source, label) group, drawn with a fixed seed."""
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["id"]):
        groups[row["dataset"], row["endpoint_bool"]].append(row)
    rng = random.Random(SEED)
    fraction = n / len(rows)
    return [
        row
        for group in sorted(groups)
        for row in rng.sample(groups[group], round(fraction * len(groups[group])))
    ]


def clip_bytes(sample: list[dict], split: str = "test", root: Path = SMART_TURN_DIR) -> dict:
    """The FLAC bytes of each sampled clip, by ID, reading one shard at a time."""
    wanted = defaultdict(set)
    for row in sample:
        wanted[row["shard"]].add(row["id"])
    found = {}
    for shard, ids in sorted(wanted.items()):
        for row in pq.read_table(root / split / shard, columns=["id", "audio"]).to_pylist():
            if row["id"] in ids:
                found[row["id"]] = row["audio"]["bytes"]
    return found


def trailing_silence(waveform: np.ndarray, sampling_rate: int) -> float:
    """Seconds after the last sound within SILENCE_DB of the clip's loudest part."""
    _, (_, end) = librosa.effects.trim(
        waveform, top_db=SILENCE_DB, frame_length=FRAME, hop_length=HOP
    )
    return (len(waveform) - end) / sampling_rate


def describe(row: dict, flac: bytes) -> dict:
    waveform, sampling_rate = sf.read(io.BytesIO(flac), dtype="float32")
    return {
        "id": row["id"],
        "audio": f"{row['id']}.flac",
        "source": row["dataset"],
        "finished": row["endpoint_bool"],
        "seconds": round(len(waveform) / sampling_rate, 3),
        "trailing_silence": round(trailing_silence(waveform, sampling_rate), 3),
    }


def summarise(manifest: list[dict]) -> None:
    groups = defaultdict(list)
    for row in manifest:
        groups[row["source"], row["finished"]].append(row)
    print(f"  {'source':<24}{'finished':<10}{'clips':>6}{'median s':>10}{'median silence s':>18}")
    for (source, finished), rows in sorted(groups.items()):
        seconds = statistics.median(row["seconds"] for row in rows)
        silence = statistics.median(row["trailing_silence"] for row in rows)
        print(f"  {source:<24}{finished!s:<10}{len(rows):>6}{seconds:>10.2f}{silence:>18.2f}")
    print("  blind baselines, AUC (0.5 = no information):")
    for source in [None] + sorted({row["source"] for row in manifest}):
        rows = [row for row in manifest if source in (None, row["source"])]
        print(
            f"    {source or 'all':<24}length {auc(rows, 'seconds', 'finished'):.2f}"
            f"   trailing silence {auc(rows, 'trailing_silence', 'finished'):.2f}"
        )


def main(
    split: str = "test",
    n: int | None = SAMPLE_SIZE,
    source: str | None = None,
    root: Path = SMART_TURN_DIR,
) -> None:
    """A stratified sample of n clips, or with n None every clip; optionally from one source."""
    labels = real_english(load_labels(split, root))
    if source:
        labels = [row for row in labels if row["dataset"] == source]
    sample = stratified_sample(labels, n) if n else sorted(labels, key=lambda row: row["id"])
    flacs = clip_bytes(sample, split, root)
    name = f"{split}_{source or 'sample'}"
    out = root / name
    out.mkdir(exist_ok=True)
    manifest = []
    for row in sample:
        (out / f"{row['id']}.flac").write_bytes(flacs[row["id"]])
        manifest.append(describe(row, flacs[row["id"]]))
    with open(root / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in manifest)
    print(
        f"{len(labels):,} real English {split} clips{' from ' + source if source else ''}; kept {len(manifest):,}"
    )
    summarise(manifest)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    n = sys.argv[2] if len(sys.argv) > 2 else SAMPLE_SIZE
    source = sys.argv[3] if len(sys.argv) > 3 else None
    main(split, None if n == "all" else int(n), source)
