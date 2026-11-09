"""Turns switched by hand: press the hotkey to start talking and again to stop (milestone 5).

The mic is open only during a turn. While the main loop waits for the second press, the driver
keeps putting blocks in the microphone's queue; once the mic is closed, the queue holds the whole
turn. Streaming will replace the second press with the model's own "finished?".

The desktop is read as the turn starts, while the mic records: what is on screen when the user
starts speaking is what they refer to, and the read (about 0.5 s) then delays nothing. The raw
snapshot is saved, not the prompt text, so `data/desktop/state.py` can change and be rerun.

Run from the repo root, in a terminal with Accessibility permission (window titles and the
hotkey) and permission to control Safari (its tabs). The default hotkey is a tap of right Shift
on its own; any other hotkey in pynput's format works (see `hotkey.py`):

    python -m decision_omni.harness.turns [--hotkey "<ctrl>+<cmd>+m"]

Each turn is saved to data/harness/turns/ as a WAV and a JSON, both named by the turn's start
time. Ctrl+C in the terminal stops it; a turn in progress is not saved.
"""

import argparse
import json
import queue
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from ..data.desktop.capture import snapshot_desktop
from .audio import SAMPLE_RATE, Microphone, join_blocks
from .hotkey import DEFAULT_HOTKEY, can_read_keys, listen_for

TURNS_DIR = Path("data/harness/turns")


@dataclass
class Turn:
    started: datetime  # clock time of the first press
    seconds_between_presses: float
    audio: np.ndarray  # [samples] float32 at 16 kHz
    snapshot: dict | None  # raw, from `snapshot_desktop`; None if reading the desktop failed


def take_snapshot() -> dict | None:
    """The raw desktop snapshot, or None if reading it failed, so the turn is still saved."""
    try:
        return snapshot_desktop()
    except RuntimeError as error:
        print(f"  desktop snapshot failed: {error}")
        return None


def record_turn(presses: queue.Queue) -> Turn:
    """Wait for a press, then record until the next one, reading the desktop as the turn starts."""
    start = presses.get()
    started = datetime.now()
    with Microphone() as mic:
        print("  listening...")
        snapshot = take_snapshot()  # a stop press during it waits in the queue with its time
        stop = presses.get()
    return Turn(started, stop - start, join_blocks(mic.blocks), snapshot)


def save_turn(turn: Turn, folder: Path = TURNS_DIR) -> Path:
    """Write the audio as a 16 kHz WAV and the rest as a JSON beside it; returns the JSON's path."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{turn.started:%Y%m%d-%H%M%S}"
    sf.write(folder / f"{stem}.wav", turn.audio, SAMPLE_RATE)
    record = {
        "started": turn.started.isoformat(timespec="seconds"),
        "seconds_between_presses": round(turn.seconds_between_presses, 3),
        "audio": f"{stem}.wav",
        "snapshot": turn.snapshot,
    }
    path = folder / f"{stem}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    return path


def main(hotkey: str = DEFAULT_HOTKEY) -> None:
    if not can_read_keys():
        print(
            "This terminal can't read keys from other apps, so the hotkey won't work outside it.\n"
            "Allow it in System Settings > Privacy & Security > Accessibility, then restart it."
        )
    presses: queue.Queue[float] = queue.Queue()
    listen_for(hotkey, presses)
    print(f"Press {hotkey} to start a turn and again to stop it. Ctrl+C quits.")
    try:
        while True:
            turn = record_turn(presses)
            path = save_turn(turn)
            front = turn.snapshot["focused_app"] if turn.snapshot else "no snapshot"
            print(
                f"  {turn.seconds_between_presses:.2f} s between presses,"
                f" {len(turn.audio) / SAMPLE_RATE:.2f} s of audio, front app: {front},"
                f" saved {path.with_suffix('')}.wav and .json"
            )
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hotkey", default=DEFAULT_HOTKEY, help='e.g. "<f6>" or "<ctrl>+<cmd>+m"')
    main(parser.parse_args().hotkey)
