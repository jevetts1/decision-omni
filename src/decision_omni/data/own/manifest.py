"""The manifest for our own recordings, with blind baselines that check them for shortcuts.

For each take: its label and way of saying it, and, measured at 16 kHz as the model hears it,
its length, the silence before the first word and after the last word, its loudness and the
loudness of its last 100 ms. Then how well each of those alone separates finished from
unfinished takes (AUC, 0.5 = no information), and the medians for each way of saying it.

It also writes trimmed copies, each take cut KEPT_PAUSE after its last word, so trailing
silence can't tell the labels apart (on the unfinished items the speaker tends to wait longer
before stopping) and the endings look like the cut-off training clips, which keep up to 0.3 s.

Run from the repo root with `python -m decision_omni.data.own.manifest` after recording; it
writes data/own/recordings.jsonl, and data/own/trimmed/ with data/own/trimmed.jsonl.
"""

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


if __name__ == "__main__":
    main()
