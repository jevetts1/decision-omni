"""A terminal recorder for our own "finished?" benchmark: one item at a time, made to be quick.

Shows each item from data/own/prompts.jsonl with its label and how to say it. Space starts
recording and space again stops and saves the take to data/own/recordings/<id>.flac, at the
microphone's own sampling rate; a new take replaces the old one.

    space  record / stop and save     r  restart the take       p  play the take back
    enter  next item                  b  previous item          s  skip
    q      quit (progress is kept)    arrow keys also move between items

After the last word, stay quiet for about a second before stopping, finished or not: that pause
is the moment a harness decides. Progress is kept in data/own/takes.json, so starting again
picks up at the first item without a take.

Run from the repo root with `python -m decision_omni.data.own.record` after
`decision_omni.data.own.prompts`. macOS asks for microphone permission the first time; if every
take shows as very quiet, allow the terminal in System Settings > Privacy & Security > Microphone.
"""

import curses
import json
import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from .prompts import OWN_DIR

RECORDINGS = OWN_DIR / "recordings"
TAKES = OWN_DIR / "takes.json"
QUIET_DB = -45  # a take whose loudest moment is below this probably didn't hear you
CLIP_DB = -0.5  # a take this close to full scale probably clipped


def dbfs(samples: np.ndarray) -> float:
    """Peak level of 16-bit samples in dB below full scale (0 dB is the loudest possible)."""
    peak = np.abs(samples.astype(np.int32)).max() if len(samples) else 0
    return float(20 * np.log10(max(peak, 1) / 32768))


def meter(db: float, width: int = 30) -> str:
    """A level bar from -60 dB (empty) to 0 dB (full)."""
    filled = round(width * min(max((db + 60) / 60, 0), 1))
    return "#" * filled + "." * (width - filled)


def first_open(prompts: list[dict], takes: dict) -> int:
    """The first item with neither a take nor a skip, or the last item if all are done."""
    return next((i for i, item in enumerate(prompts) if item["id"] not in takes), len(prompts) - 1)


def save_take(item: dict, audio: np.ndarray, rate: int, takes: dict, folder: Path = RECORDINGS):
    """Write the take over any earlier one and note it in `takes`; returns a warning or ''."""
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(folder / f"{item['id']}.flac", audio, rate, subtype="PCM_16")
    peak = dbfs(audio)
    count = takes.get(item["id"], {}).get("takes", 0) + 1
    takes[item["id"]] = {
        "seconds": round(len(audio) / rate, 2),
        "peak_db": round(peak, 1),
        "takes": count,
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
    }
    if peak < QUIET_DB:
        return "very quiet: is the microphone allowed for this terminal?"
    if peak > CLIP_DB:
        return "clipped: move back from the microphone a little and redo"
    return ""


class Recorder:
    """Microphone input gathered in chunks while recording, with the latest chunk's level."""

    def __init__(self):
        self.rate = int(sd.query_devices(kind="input")["default_samplerate"])
        self.device = sd.query_devices(kind="input")["name"]
        self.stream = None
        self.chunks = []
        self.level = -120.0

    def _collect(self, data, frames, time_info, status):
        self.chunks.append(data[:, 0].copy())
        self.level = dbfs(data[:, 0])

    def start(self) -> None:
        sd.stop()
        self.chunks = []
        self.stream = sd.InputStream(
            samplerate=self.rate, channels=1, dtype="int16", callback=self._collect
        )
        self.stream.start()

    def stop(self) -> np.ndarray:
        self.stream.stop()
        self.stream.close()
        self.stream = None
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.int16)

    @property
    def recording(self) -> bool:
        return self.stream is not None

    @property
    def seconds(self) -> float:
        return sum(len(chunk) for chunk in self.chunks) / self.rate


def load_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def draw(screen, prompts: list[dict], i: int, takes: dict, recorder: Recorder, note: str) -> None:
    screen.erase()
    width = max(screen.getmaxyx()[1] - 4, 20)
    item = prompts[i]
    done = sum(1 for p in prompts if p["id"] in takes and "skipped" not in takes[p["id"]])
    screen.addstr(
        0, 2, f"item {i + 1} of {len(prompts)}   recorded {done}   mic: {recorder.device}"
    )
    label, colour = ("FINISHED", 1) if item["finished"] else ("NOT FINISHED", 2)
    screen.addstr(2, 2, label, curses.color_pair(colour) | curses.A_BOLD)
    screen.addstr(2, 2 + len(label), f"   say it as {item['how']}")
    row = 4
    for line in textwrap.wrap(item["text"], width - 4):
        screen.addstr(row, 6, line, curses.A_BOLD)
        row += 1
    screen.addstr(row + 1, 2, "Stay quiet for about a second after the last word, then stop.")
    take = takes.get(item["id"], {})
    if recorder.recording:
        status = f"RECORDING  {recorder.seconds:4.1f} s  [{meter(recorder.level)}]"
        screen.addstr(row + 3, 2, status, curses.color_pair(3) | curses.A_BOLD)
    elif "skipped" in take:
        screen.addstr(row + 3, 2, "skipped")
    elif take:
        screen.addstr(row + 3, 2, f"saved: {take['seconds']} s, take {take['takes']}")
    else:
        screen.addstr(row + 3, 2, "not recorded yet")
    if note:
        screen.addstr(row + 4, 2, note, curses.color_pair(2))
    keys = "space record/stop   r restart   p play   enter next   b back   s skip   q quit"
    screen.addstr(row + 6, 2, keys[: width + 2], curses.A_DIM)
    screen.refresh()


def run(screen) -> None:
    curses.curs_set(0)
    curses.use_default_colors()
    for pair, colour in [(1, curses.COLOR_GREEN), (2, curses.COLOR_YELLOW), (3, curses.COLOR_RED)]:
        curses.init_pair(pair, colour, -1)
    screen.timeout(100)  # redraw ten times a second, for the timer and level while recording
    prompts = [json.loads(line) for line in (OWN_DIR / "prompts.jsonl").read_text().splitlines()]
    takes = load_json(TAKES, {})
    recorder = Recorder()
    i, note = first_open(prompts, takes), ""

    def keep(warning: str = "") -> None:
        nonlocal note
        TAKES.write_text(json.dumps(takes, indent=1))
        note = warning

    while True:
        draw(screen, prompts, i, takes, recorder, note)
        key = screen.getch()
        if key == -1:
            continue
        item = prompts[i]
        if recorder.recording:
            if key == ord(" "):
                keep(save_take(item, recorder.stop(), recorder.rate, takes))
            elif key == ord("r"):
                recorder.stop()
                recorder.start()
            elif key == ord("q"):
                recorder.stop()
                return
            continue
        if key in (ord(" "), ord("r")):
            note = ""
            recorder.start()
        elif key == ord("p") and (RECORDINGS / f"{item['id']}.flac").exists():
            audio, rate = sf.read(RECORDINGS / f"{item['id']}.flac", dtype="int16")
            sd.play(audio, rate)
        elif key in (10, 13, curses.KEY_ENTER, curses.KEY_RIGHT, ord("n")):
            sd.stop()
            i, note = min(i + 1, len(prompts) - 1), ""
        elif key in (ord("b"), curses.KEY_LEFT):
            sd.stop()
            i, note = max(i - 1, 0), ""
        elif key == ord("s"):
            takes.setdefault(item["id"], {})["skipped"] = True
            keep()
            i = min(i + 1, len(prompts) - 1)
        elif key == ord("q"):
            return


def main() -> None:
    curses.wrapper(run)


if __name__ == "__main__":
    main()
