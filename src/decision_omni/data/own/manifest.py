"""The manifest for our own recordings, with blind baselines that check them for shortcuts.

For each take: its label and way of saying it, and, measured at 16 kHz as the model hears it,
its length, the silence before the first word and after the last word, its loudness and the
loudness of its last 100 ms. Then how well each of those alone separates finished from
unfinished takes (AUC, 0.5 = no information), and the medians for each way of saying it.

It also writes trimmed copies, each take cut KEPT_PAUSE after its last word, so trailing
silence can't tell the labels apart (on the unfinished items the speaker tends to wait longer
before stopping) and the endings look like the cut-off training clips, which keep up to 0.3 s.

And it pairs each "pause inside" take, trimmed, with a copy cut at its pause (KEPT_PAUSE after
the speech before the longest pause inside the take): a pause in the middle of a command in the
speaker's own voice, the case a harness meets when someone pauses mid-command.

Run from the repo root with `python -m decision_omni.data.own.manifest` after recording; it
writes data/own/recordings.jsonl, data/own/trimmed/ with data/own/trimmed.jsonl, and
data/own/paused/ with data/own/paused.jsonl.
"""

import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from ...model.metrics import auc
from ..smart_turn.cut import end_level
from ..smart_turn.sample import FRAME, HOP
from .prompts import OWN_DIR
from .record import RECORDINGS, TAKES

SAMPLING_RATE = 16_000
FEATURES = ["seconds", "leading_silence", "trailing_silence", "level", "end_level"]
KEPT_PAUSE = 0.3  # seconds kept after the last word in the trimmed copies
MIN_SPEECH = 0.15  # a sound longer than this is speech, not the space-bar click
MIN_PAUSE = 0.15  # a gap inside a take this long can be the acted pause
MIN_AFTER = 0.6  # seconds of speech that must follow the acted pause
SILENCE_DB = 20  # the room noise sits only 27-31 dB below the loudest speech in these takes


def silences(waveform: np.ndarray) -> tuple[float, float]:
    """Seconds before the first and after the last sound within SILENCE_DB of the loudest part.

    20 dB, not Smart Turn's 40 or the cut-off clips' 30: on the laptop microphone the room
    noise between words is only 27-31 dB below the loudest speech, so at 30 dB or more the
    pauses count as sound. Every take starts with the click of the space bar in its first
    100 ms, which counts as sound, so leading silence is mostly 0.
    """
    _, (start, end) = librosa.effects.trim(
        waveform, top_db=SILENCE_DB, frame_length=FRAME, hop_length=HOP
    )
    return start / SAMPLING_RATE, (len(waveform) - end) / SAMPLING_RATE


def trim(item: dict, folder: Path) -> None:
    """Write the take cut KEPT_PAUSE after its last word, at the recording's own rate."""
    samples, rate = sf.read(RECORDINGS / f"{item['id']}.flac", dtype="int16")
    waveform = librosa.resample(samples / 32768, orig_sr=rate, target_sr=SAMPLING_RATE)
    _, trailing = silences(waveform)
    speech_end = len(samples) / rate - trailing
    end = int(min(speech_end + KEPT_PAUSE, len(samples) / rate) * rate)
    sf.write(folder / f"{item['id']}.flac", samples[:end], rate, subtype="PCM_16")


def pause_end(waveform: np.ndarray) -> int | None:
    """Sample (16 kHz) KEPT_PAUSE after the speech before the longest pause inside the take.

    Only pauses after the first stretch of speech (a sound longer than MIN_SPEECH) count, so the
    gap between the space-bar click and the first word is never taken for the pause. A pause
    must last at least MIN_PAUSE and be followed by at least MIN_AFTER of speech, so a gap
    before the last word isn't taken for the pause the speaker acted out.
    """
    regions = librosa.effects.split(waveform, top_db=SILENCE_DB, frame_length=FRAME, hop_length=HOP)
    first = next(
        (i for i, (start, end) in enumerate(regions) if end - start > MIN_SPEECH * SAMPLING_RATE),
        None,
    )
    if first is None:
        return None
    last_end = regions[-1][1]
    gaps = [
        (start - end, end)
        for (_, end), (start, _) in itertools.pairwise(regions[first:])
        if start - end >= MIN_PAUSE * SAMPLING_RATE
        and last_end - start >= MIN_AFTER * SAMPLING_RATE
    ]
    if not gaps:
        return None
    gap, end = max(gaps)
    return int(end + min(gap, KEPT_PAUSE * SAMPLING_RATE))


def write_paused(item: dict, folder: Path) -> list[dict] | None:
    """The trimmed take (finished) and a copy cut at its pause (unfinished), with their rows."""
    samples, rate = sf.read(OWN_DIR / "trimmed" / f"{item['id']}.flac", dtype="int16")
    end = pause_end(librosa.resample(samples / 32768, orig_sr=rate, target_sr=SAMPLING_RATE))
    if end is None:
        return None
    rows = []
    for suffix, clip, finished in [
        ("full", samples, True),
        ("cut", samples[: end * rate // SAMPLING_RATE], False),
    ]:
        clip_id = f"{item['id']}-{suffix}"
        sf.write(folder / f"{clip_id}.flac", clip, rate, subtype="PCM_16")
        row = describe({**item, "id": clip_id, "finished": finished}, folder)
        rows.append({**row, "recording": item["id"], "cut": "none" if finished else "pause"})
    return rows


def describe(item: dict, folder: Path = RECORDINGS) -> dict:
    waveform, _ = librosa.load(folder / f"{item['id']}.flac", sr=SAMPLING_RATE)
    leading, trailing = silences(waveform)
    return {
        "id": item["id"],
        "audio": f"{item['id']}.flac",
        "source": "own",
        "finished": item["finished"],
        "way": item["way"],
        "text": item["text"],
        "seconds": round(len(waveform) / SAMPLING_RATE, 3),
        "leading_silence": round(leading, 3),
        "trailing_silence": round(trailing, 3),
        "level": round(float(20 * np.log10(np.sqrt(np.mean(waveform**2)) + 1e-9)), 1),
        "end_level": round(end_level(waveform, SAMPLING_RATE), 1),
    }


def summarise(manifest: list[dict]) -> None:
    print("blind baselines, AUC (0.5 = no information):")
    print("  " + "".join(f"{f:>18}" for f in FEATURES))
    print("  " + "".join(f"{auc(manifest, f, 'finished'):>18.2f}" for f in FEATURES))
    print("medians by way of saying it:")
    print(f"  {'way':<26}" + "".join(f"{f:>18}" for f in FEATURES))
    ways = defaultdict(list)
    for row in manifest:
        ways["FINISHED " if row["finished"] else "UNFINISHED ", row["way"]].append(row)
    for (label, way), rows in sorted(ways.items()):
        cells = "".join(f"{statistics.median(r[f] for r in rows):>18.2f}" for f in FEATURES)
        print(f"  {label + way:<26}{cells}")


def main() -> None:
    prompts = [json.loads(line) for line in (OWN_DIR / "prompts.jsonl").read_text().splitlines()]
    takes = json.loads(TAKES.read_text())
    recorded = [p for p in prompts if p["id"] in takes and "skipped" not in takes[p["id"]]]
    trimmed = OWN_DIR / "trimmed"
    trimmed.mkdir(exist_ok=True)
    for item in recorded:
        trim(item, trimmed)
    for name, folder in [("recordings", RECORDINGS), ("trimmed", trimmed)]:
        manifest = [describe(item, folder) for item in recorded]
        with open(OWN_DIR / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in manifest)
        print(f"\n{name}: {len(manifest)} takes")
        summarise(manifest)
    paused = OWN_DIR / "paused"
    paused.mkdir(exist_ok=True)
    pairs = [write_paused(item, paused) for item in recorded if item["way"] == "pause inside"]
    manifest = [row for pair in pairs if pair for row in pair]
    with open(OWN_DIR / "paused.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in manifest)
    print(f"\npaused: {len(manifest) // 2} takes cut at their pause")
    summarise(manifest)


if __name__ == "__main__":
    main()
