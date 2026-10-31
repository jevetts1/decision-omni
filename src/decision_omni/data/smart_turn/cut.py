"""Unfinished clips made by cutting finished recordings short (milestone 2, the user's proposal).

Every recording gives a pair: the whole turn (finished) and a cut-off copy (unfinished). Speaker,
recording, loudness and start are then the same for both labels, so only the ending can tell
them apart. A recording with a pause inside the turn (at least MIN_PAUSE more than PAUSE_DB below
its loudest part) is cut at one of its pauses: the decision a harness faces when someone pauses
mid-thought. A recording without one is cut at a random point inside speech: the stream cut while
someone is talking, which the loudness of the last 100 ms alone gives away.

Within a pair both clips keep the same pause after their last word: a random 0 to MAX_TRAILING
seconds, capped by what the recording has after its last word and by the length of the pause
at the cut. A cut inside speech ends in speech, so its finished partner keeps no pause.

A cut clip is always shorter than its whole version, so length predicts the label; the summary
measures how much, next to the other blind baselines.

Run from the repo root with `python -m decision_omni.data.smart_turn.cut pilot`: 1,000
recordings from the train sample (after `decision_omni.data.smart_turn.sample train 10000`),
written to data/smart_turn/cut_pilot/ and cut_pilot.jsonl. With `train` or `test` instead it cuts
every real English finished recording from SOURCES in that split, read straight from the parquet
shards, into cut_train or cut_test.
"""

import io
import itertools
import json
import random
import sys
from collections import defaultdict

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import soundfile as sf

from ...model.metrics import auc
from .sample import FRAME, HOP, SEED, SMART_TURN_DIR, trailing_silence

SOURCES = ["liva_1", "midcentury_1"]
PILOT_SIZE = 1000
PAUSE_DB = 30  # this far below the loudest part counts as a pause (40 dB finds pauses in 18%)
MIN_PAUSE = 0.2  # seconds of quiet inside a turn that count as a pause
MAX_TRAILING = 0.3  # longest pause kept after the last word
MIN_KEPT = 1.0  # seconds a cut clip keeps at least
MIN_REMOVED = 0.5  # seconds of the turn a cut removes at least
EDGE = 0.05  # a cut inside speech stays this far from the edges of the stretch of speech


def speech_regions(waveform: np.ndarray) -> np.ndarray:
    """[start, end) sample ranges of speech: within PAUSE_DB of the loudest part."""
    return librosa.effects.split(waveform, top_db=PAUSE_DB, frame_length=FRAME, hop_length=HOP)


def pause_cuts(regions: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """(end of speech, start of the next speech) for each pause of at least MIN_PAUSE."""
    return [
        (int(end), int(start))
        for (_, end), (start, _) in itertools.pairwise(regions)
        if start - end >= MIN_PAUSE * sr
    ]


def speech_cut(regions: np.ndarray, sr: int, rng: random.Random, allowed) -> int | None:
    """A random sample inside speech, at least EDGE from the edges of its stretch."""
    edge = int(EDGE * sr)
    spans = [(start + edge, end - edge) for start, end in regions if end - start > 2 * edge]
    points = [p for a, b in spans for p in range(a, b, sr // 100) if allowed(p)]  # every 10 ms
    return rng.choice(points) if points else None


def choose_cut(waveform: np.ndarray, sr: int, rng: random.Random) -> dict | None:
    """Where the finished and the cut clip end, and what kind of cut; None if too short."""
    regions = speech_regions(waveform)
    last_end = int(regions[-1][1])
    after_last = len(waveform) - last_end

    def allowed(end: int) -> bool:
        return end >= MIN_KEPT * sr and last_end - end >= MIN_REMOVED * sr

    pauses = [(end, start) for end, start in pause_cuts(regions, sr) if allowed(end)]
    if pauses:
        end, next_start = rng.choice(pauses)
        pause = min(int(rng.uniform(0, MAX_TRAILING) * sr), after_last, next_start - end)
        return {"kind": "pause", "full_end": last_end + pause, "cut_end": end + pause}
    point = speech_cut(regions, sr, rng, allowed)
    if point is None:
        return None
    return {"kind": "speech", "full_end": last_end, "cut_end": point}


def end_level(waveform: np.ndarray, sr: int, seconds: float = 0.1) -> float:
    """Loudness of the last 100 ms in dB (0 dB = full scale)."""
    tail = waveform[-int(seconds * sr) :]
    return float(20 * np.log10(np.sqrt(np.mean(tail**2)) + 1e-9))


def describe(clip_id: str, recording: dict, waveform: np.ndarray, sr: int, kind: str) -> dict:
    return {
        "id": clip_id,
        "audio": f"{clip_id}.flac",
        "source": recording["source"],
        "finished": kind == "none",
        "recording": recording["id"],
        "cut": kind,
        "seconds": round(len(waveform) / sr, 3),
        "trailing_silence": round(trailing_silence(waveform, sr), 3),
        "level": round(float(20 * np.log10(np.sqrt(np.mean(waveform**2)) + 1e-9)), 1),
        "end_level": round(end_level(waveform, sr), 1),
    }


def pilot_recordings(n: int = PILOT_SIZE):
    """n finished clips from the train sample, the same fraction from each source in SOURCES.

    Yields each clip's manifest row, its 16-bit samples and the sampling rate.
    """
    with open(SMART_TURN_DIR / "train_sample.jsonl") as f:
        clips = [json.loads(line) for line in f]
    pools = defaultdict(list)
    for clip in clips:
        if clip["finished"] and clip["source"] in SOURCES:
            pools[clip["source"]].append(clip)
    total = sum(len(pool) for pool in pools.values())
    rng = random.Random(SEED)
    for source in SOURCES:
        for clip in rng.sample(pools[source], round(n * len(pools[source]) / total)):
            samples, sr = sf.read(SMART_TURN_DIR / "train_sample" / clip["audio"], dtype="int16")
            yield clip, samples, sr


def split_recordings(split: str):
    """Every real English finished clip from SOURCES in a split, one parquet shard at a time."""
    columns = ["id", "language", "synthetic", "dataset", "endpoint_bool", "audio"]
    for shard in sorted((SMART_TURN_DIR / split).glob("*.parquet")):
        table = pq.read_table(shard, columns=columns)
        keep = pc.and_(
            pc.and_(pc.equal(table["language"], "eng"), pc.invert(table["synthetic"])),
            pc.and_(table["endpoint_bool"], pc.is_in(table["dataset"], pa.array(SOURCES))),
        )
        for row in table.filter(keep).to_pylist():
            samples, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
            yield {"id": row["id"], "source": row["dataset"]}, samples, sr


def summarise(manifest: list[dict]) -> None:
    """Blind baselines: how well each simple feature alone separates the labels (AUC)."""
    features = ["seconds", "trailing_silence", "level", "end_level"]
    print(f"  {'group':<34}{'pairs':>6}" + "".join(f"{f:>18}" for f in features))
    groups = {"all": manifest}
    groups |= {source: [r for r in manifest if r["source"] == source] for source in SOURCES}
    for kind in ["pause", "speech"]:
        recordings = {r["recording"] for r in manifest if r["cut"] == kind}
        groups[f"cut at a {kind}"] = [r for r in manifest if r["recording"] in recordings]
    for name, rows in groups.items():
        cells = "".join(f"{auc(rows, f, 'finished'):>18.2f}" for f in features)
        print(f"  {name:<34}{len(rows) // 2:>6}{cells}")


def build(name: str, recordings) -> None:
    """Cut each recording, write both clips to data/smart_turn/<name>/ and the manifest."""
    rng = random.Random(SEED)
    out = SMART_TURN_DIR / name
    out.mkdir(exist_ok=True)
    manifest, skipped = [], 0
    for i, (recording, samples, sr) in enumerate(recordings, 1):
        if i % 2000 == 0:
            print(f"  {name}: {i} recordings", flush=True)
        cut = choose_cut(samples.astype(np.float32) / 32768, sr, rng)
        if cut is None:
            skipped += 1
            continue
        for suffix, end, kind in [
            ("full", cut["full_end"], "none"),
            ("cut", cut["cut_end"], cut["kind"]),
        ]:
            clip_id = f"{recording['id']}-{suffix}"
            sf.write(out / f"{clip_id}.flac", samples[:end], sr, subtype="PCM_16")
            manifest.append(describe(clip_id, recording, samples[:end] / 32768, sr, kind))
    with open(SMART_TURN_DIR / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in manifest)
    kinds = defaultdict(int)
    for row in manifest:
        kinds[row["cut"]] += 1
    print(f"{len(manifest) // 2} pairs ({dict(kinds)}); skipped {skipped} recordings too short")
    summarise(manifest)


if __name__ == "__main__":
    which = sys.argv[1]
    build(f"cut_{which}", pilot_recordings() if which == "pilot" else split_recordings(which))
