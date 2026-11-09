"""Label recorded turns with the action the user meant, for the harness development set
(milestone 5).

Plays each turn in data/harness/turns/ that has no label yet, shows the app that was in front,
and asks for the action by number, then, for app actions, the app: by number from the list the
model would be offered, or by typing a name when the app isn't in that list. The label is written
into the turn's JSON:

    "label": {"action": "app_open", "target": "Spotify", "labelled": "2026-11-09T12:00:00"}

"none" is the action for a turn that asks for something no action does. Turns can be labelled
while `turns.py` is still recording in another tab.

Run from the repo root with `python -m decision_omni.harness.label_turns`.
"""

import json
from datetime import datetime
from pathlib import Path

import sounddevice as sd
import soundfile as sf

from .actions import ACTIONS, USUAL_APPS, Action, app_targets
from .turns import TURNS_DIR

NONE = "none"


def unlabelled(folder: Path = TURNS_DIR) -> list[Path]:
    """The JSON files of turns with no label, oldest first."""
    paths = sorted(folder.glob("*.json"))
    return [path for path in paths if "label" not in json.loads(path.read_text())]


def pick(answer: str, options: list[str]) -> str | None:
    """The option a 1-based number names, or None if `answer` isn't one."""
    if answer.isdigit() and 1 <= int(answer) <= len(options):
        return options[int(answer) - 1]
    return None


def save_label(path: Path, action: str, target: str | None) -> None:
    record = json.loads(path.read_text())
    labelled = datetime.now().isoformat(timespec="seconds")
    record["label"] = {"action": action, "target": target, "labelled": labelled}
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False))


def play(path: Path, record: dict) -> None:
    audio, rate = sf.read(path.parent / record["audio"], dtype="float32")
    sd.play(audio, rate)
    sd.wait()


def ask_action() -> str:
    """The action's name, NONE, or "r" (replay), "s" (skip) or "q" (quit)."""
    names = [action.name for action in ACTIONS]
    while True:
        answer = input("action number, 0 none, r replay, s skip, q quit: ").strip()
        if answer in {"r", "s", "q"}:
            return answer
        if answer == "0":
            return NONE
        if name := pick(answer, names):
            return name


def ask_target(action: Action, snapshot: dict | None, usual_apps: list[str]) -> str:
    """The app, by its number in the list the model would be offered, or typed by name."""
    apps = app_targets(action.target, snapshot or {"apps": []}, usual_apps)
    for i, app in enumerate(apps, 1):
        print(f"  {i:2d} {app}")
    while True:
        answer = input("app number, or type its name: ").strip()
        if answer:
            return pick(answer, apps) or answer


def label_turn(path: Path, usual_apps: list[str]) -> bool:
    """Play one turn and label it; False if the user quits."""
    record = json.loads(path.read_text())
    snapshot = record["snapshot"]
    front = snapshot["focused_app"] if snapshot else "no snapshot"
    print(f"\n{path.stem}  front app: {front}")
    while True:
        play(path, record)
        answer = ask_action()
        if answer != "r":
            break
    if answer == "q":
        return False
    if answer == "s":
        return True
    action = next((a for a in ACTIONS if a.name == answer), None)
    target = ask_target(action, snapshot, usual_apps) if action and action.target else None
    save_label(path, answer, target)
    print(f"  saved: {answer}" + (f" {target}" if target else ""))
    return True


def main(usual_apps: list[str] = USUAL_APPS) -> None:
    paths = unlabelled()
    print(f"{len(paths)} turns to label. Actions:")
    for i, action in enumerate(ACTIONS, 1):
        print(f"  {i:2d} {action.name}: {action.description}")
    for path in paths:
        if not label_turn(path, usual_apps):
            break


if __name__ == "__main__":
    main()
