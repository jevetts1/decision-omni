"""Turns switched by hand: press the hotkey to start talking and again to stop (milestone 5).

The mic is open only during a turn. While the main loop waits for the second press, the driver
keeps putting blocks in the microphone's queue; once the mic is closed, the queue holds the whole
turn. Streaming will replace the second press with the model's own "finished?".

Run from the repo root. The default hotkey is a tap of right Shift on its own; any other hotkey
in pynput's format works (see `hotkey.py`):

    python -m decision_omni.harness.turns [--hotkey "<ctrl>+<cmd>+m"]

Each turn is saved to data/harness/turns/, named by the time it's saved. Ctrl+C in the terminal
stops it; a turn in progress is not saved.
"""

import argparse
import queue
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import SAMPLE_RATE, Microphone, join_blocks
from .hotkey import DEFAULT_HOTKEY, can_read_keys, listen_for

TURNS_DIR = Path("data/harness/turns")


def record_turn(presses: queue.Queue) -> tuple[np.ndarray, float]:
    """Wait for a press, record until the next one; the audio and the seconds between presses."""
    start = presses.get()
    with Microphone() as mic:
        print("  listening...")
        stop = presses.get()
    return join_blocks(mic.blocks), stop - start


def save_turn(audio: np.ndarray, folder: Path = TURNS_DIR) -> Path:
    """Write the turn as a 16 kHz WAV named by the time it's saved."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S}.wav"
    sf.write(path, audio, SAMPLE_RATE)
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
            audio, between = record_turn(presses)
            path = save_turn(audio)
            print(
                f"  {between:.2f} s between presses, {len(audio) / SAMPLE_RATE:.2f} s of audio,"
                f" saved {path}"
            )
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hotkey", default=DEFAULT_HOTKEY, help='e.g. "<f6>" or "<ctrl>+<cmd>+m"')
    main(parser.parse_args().hotkey)
