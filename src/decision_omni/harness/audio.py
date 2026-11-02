"""Live microphone audio for the harness: 32 ms blocks through a queue, and the last few seconds
kept in a rolling buffer (milestone 5).

The audio driver calls `Microphone._callback` on its own thread every 32 ms. The callback only
copies the block into a queue, so the driver is never kept waiting; the main loop takes blocks off
the queue and does the work (voice detection, Smart Turn, the model). If the callback did that
work itself, the driver's buffer would overflow and audio would be lost.

SAMPLE_RATE and BLOCK are fixed by the models that read the audio, so they aren't settings.
Tunable values, such as how much audio the buffer keeps, come in as arguments, so one settings
object can supply them later (milestone 5, Settings GUI).

Run from the repo root with `python -m decision_omni.harness.audio` to record 10 seconds, print
the level each second and any driver warnings, and save the audio to data/harness/mic_check.wav.
"""

import math
import queue
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16_000  # Silero VAD, Smart Turn and Qwen all take 16 kHz mono
BLOCK = 512  # samples per block, 32 ms: the size Silero VAD takes at 16 kHz
CHECK_FILE = Path("data/harness/mic_check.wav")


class Microphone:
    """The default input device at 16 kHz mono, one 32 ms block at a time.

    Use as `with Microphone() as mic:` and call `mic.read()` for each block. macOS converts from
    the device's own rate (48 kHz on a MacBook) to 16 kHz.
    """

    def __init__(self, device: int | str | None = None):
        self.blocks: queue.Queue[np.ndarray] = queue.Queue()
        self.problems: list[str] = []  # the driver's warnings, such as "input overflow"
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK,
            channels=1,
            dtype="float32",
            device=device,
            callback=self._callback,
        )

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """Runs on the driver's thread: copy the block and return at once."""
        if status:
            self.problems.append(str(status))
        # The driver reuses `indata` once this returns, so the queue gets a copy.
        self.blocks.put(indata[:, 0].copy())

    def read(self) -> np.ndarray:
        """The next block, [512] float32 in -1 to 1; waits until the driver has delivered it."""
        return self.blocks.get()

    def __enter__(self) -> "Microphone":
        self.stream.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stream.stop()
        self.stream.close()


class RollingBuffer:
    """The most recent `seconds` of audio; older blocks drop off the front."""

    def __init__(self, seconds: float):
        self.blocks: deque[np.ndarray] = deque(maxlen=math.ceil(seconds * SAMPLE_RATE / BLOCK))

    def append(self, block: np.ndarray) -> None:
        self.blocks.append(block)

    def last(self, seconds: float) -> np.ndarray:
        """The newest `seconds` of audio held, rounded up to whole blocks; all of it if less."""
        n = min(math.ceil(seconds * SAMPLE_RATE / BLOCK), len(self.blocks))
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(list(self.blocks)[-n:])


def level_db(audio: np.ndarray) -> float:
    """Loudness in dB below full scale: 0 is the loudest the mic records, quieter is negative."""
    rms = float(np.sqrt(np.mean(np.square(audio))))
    return 20 * math.log10(max(rms, 1e-10))


def mic_check(seconds: float = 10.0, out: Path = CHECK_FILE) -> None:
    """Record `seconds` from the mic, print the level each second, and save the audio."""
    per_second = SAMPLE_RATE // BLOCK  # 31 blocks, 0.992 s
    n_blocks = round(seconds * SAMPLE_RATE / BLOCK)
    buffer = RollingBuffer(seconds)
    print(f"recording {seconds:.0f} s: talk for a few seconds, then stay quiet")
    with Microphone() as mic:
        start = time.monotonic()
        for i in range(1, n_blocks + 1):
            buffer.append(mic.read())
            if i % per_second == 0:
                db = level_db(buffer.last(per_second * BLOCK / SAMPLE_RATE))
                bar = "#" * max(0, round((db + 80) / 2))  # one # per 2 dB above -80
                print(f"  {i * BLOCK / SAMPLE_RATE:5.1f} s  {db:6.1f} dB  {bar}")
        elapsed = time.monotonic() - start
    audio = buffer.last(seconds)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, audio, SAMPLE_RATE)
    print(f"{n_blocks} blocks, {len(audio) / SAMPLE_RATE:.2f} s of audio in {elapsed:.2f} s")
    print(f"driver warnings: {', '.join(mic.problems) or 'none'}")
    print(f"saved {out}")


if __name__ == "__main__":
    mic_check()
