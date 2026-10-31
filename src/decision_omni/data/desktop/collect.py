"""Every few minutes, save a raw desktop snapshot and a screenshot of each display to data/desktop.

Run from the repo root with `python -m decision_omni.data.desktop.collect`, in a Ghostty
tab (Ghostty holds the Accessibility and Screen Recording permissions); stop it with Ctrl-C.
Nothing is saved while the screen is locked, since the screenshot would show the lock screen, or
when the snapshot matches the last saved one, so idle time doesn't fill the folder.
"""

import json
import time
from datetime import datetime
from pathlib import Path

from decision_omni.data.desktop.capture import screen_locked, snapshot_desktop, take_screenshots

OUT = Path("data/desktop")
INTERVAL_SECONDS = 5 * 60


def save(snapshot: dict, taken_at: datetime) -> list[str]:
    stem = taken_at.strftime("%Y-%m-%dT%H-%M-%S")
    screenshots = take_screenshots(OUT, stem)
    record = {
        "taken_at": taken_at.isoformat(timespec="seconds"),
        "screenshots": screenshots,
        "snapshot": snapshot,
    }
    (OUT / f"{stem}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    return screenshots


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    previous = None
    while True:
        taken_at = datetime.now()
        try:
            if screen_locked():
                print(f"{taken_at:%H:%M} screen locked, skipped")
            elif (snapshot := snapshot_desktop()) == previous:
                print(f"{taken_at:%H:%M} unchanged, skipped")
            else:
                screenshots = save(snapshot, taken_at)
                previous = snapshot
                print(f"{taken_at:%H:%M} saved with {len(screenshots)} screenshots")
        except RuntimeError as error:  # one failed snapshot shouldn't stop days of collecting
            print(f"{taken_at:%H:%M} failed: {error}")
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
