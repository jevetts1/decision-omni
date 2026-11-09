"""Desktop actions the harness can run (milestone 5). Each has a name and a one-line description
for the prompt, what it acts on, whether it can be undone, and the code that runs it.

An action is reversible when one more command puts everything back and nothing is lost: opening,
switching, volume, brightness, pausing, going back. Quitting isn't, and neither is reloading a
page, since unsaved work or what was typed into a page can be lost. The harness confirms those
before running them.

Actions use macOS's own tools: `open`, `screencapture`, and AppleScript through `osascript`. Key
presses go through System Events, which needs the terminal to have Accessibility permission;
controlling Spotify, Music or Safari needs permission to control that app, which macOS asks for
the first time. A failed action raises RuntimeError with a message the harness can show.

Not here yet: actions on a tab or window, and actions that need free text ("search arxiv for X",
"a timer for N minutes"), which wait for the free-text question type.

Run from the repo root to try every action in turn, with a few seconds to switch to the app an
action works on: `python -m decision_omni.harness.actions [--app Calculator] [--delay 3]`.
"""

import argparse
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# Apps offered for opening even when they aren't running, named as the desktop snapshot names
# them ("Code", not "Visual Studio Code"). A setting: the harness passes it in.
USUAL_APPS = [
    "Safari",
    "Ghostty",
    "Code",
    "Spotify",
    "Music",
    "Finder",
    "Preview",
    "Firefox",
    "System Settings",
    "Weather",
    "Calculator",
]
BROWSERS = {"Safari", "Firefox"}
SCREENSHOTS = Path.home() / "Desktop"  # where macOS saves its own
PLAYERS = ["Spotify", "Music"]  # music commands go to the first of these that's running
TARGETS = {None, "app", "running app"}


@dataclass(frozen=True)
class Action:
    name: str
    description: str  # one line, as the prompt shows it
    target: str | None  # None; "app": running or usual apps; "running app": running apps only
    reversible: bool
    run: Callable[..., None]  # run() with no target, run(app) with one


def command(*args: str) -> str:
    """Run a command and return its output; RuntimeError with its error message if it fails."""
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"{args[0]} failed")
    return result.stdout.strip()


def applescript(script: str) -> str:
    return command("osascript", "-e", script)


def keystroke_script(key: str, modifiers: tuple[str, ...]) -> str:
    """The AppleScript that presses `key` with `modifiers`, such as ("command",) for Command."""
    using = f" using {{{', '.join(m + ' down' for m in modifiers)}}}" if modifiers else ""
    return f'tell application "System Events" to keystroke "{key}"{using}'


def press(key: str, *modifiers: str) -> None:
    """Press a key in the app in front, such as press("[", "command") for Command-[."""
    applescript(keystroke_script(key, modifiers))


def press_code(code: int) -> None:
    """Press a key with no character, such as brightness up (144), by its key code."""
    applescript(f'tell application "System Events" to key code {code}')


def front_app() -> str:
    return applescript(
        'tell application "System Events" to get displayed name of '
        "first application process whose frontmost is true"
    )


def in_browser(key: str) -> None:
    """Press Command and `key` in the app in front, if it's a browser."""
    app = front_app()
    if app not in BROWSERS:
        raise RuntimeError(f"the app in front is {app}, not a browser")
    press(key, "command")


def change_volume(step: int) -> None:
    """Move the output volume (0–100) by `step`; macOS keeps it within 0–100."""
    applescript(f"set volume output volume ((output volume of (get volume settings)) + {step})")


def music(order: str) -> None:
    """Send "pause", "play" or "next track" to the first music player that's running; never
    starts one."""
    for player in PLAYERS:
        if applescript(f'application "{player}" is running') == "true":
            applescript(f'tell application "{player}" to {order}')
            return
    raise RuntimeError(f"none of {', '.join(PLAYERS)} is running")


def take_screenshot(folder: Path = SCREENSHOTS) -> None:
    """Save the main display as a PNG, named as macOS names its own screenshots."""
    name = f"Screenshot {datetime.now():%Y-%m-%d at %H.%M.%S}.png"
    command("screencapture", "-x", str(folder / name))  # -x: no camera sound


def new_window(app: str) -> None:
    """Bring `app` to the front and press Command-N in it."""
    applescript(f'tell application "{app}" to activate')
    time.sleep(0.3)  # keys pressed before the app is in front would go to the previous app
    press("n", "command")


def hide_all_apps() -> None:
    """Hide every app's windows except Finder's, which macOS doesn't let a script hide."""
    applescript(
        'tell application "System Events" to set visible of every application process '
        'whose visible is true and name is not "Finder" to false'
    )


def app_id(name: str) -> str:
    """The app's bundle id, such as com.microsoft.VSCode for "Code"; RuntimeError if no app has
    that name. Reading it doesn't start the app."""
    return applescript(f'id of application "{name}"')


def open_app(name: str) -> None:
    """Open an app, or bring it to the front if it's running."""
    command("open", "-b", app_id(name))


def quit_app(name: str) -> None:
    applescript(f'tell application id "{app_id(name)}" to quit')


ACTIONS = [
    Action("volume_up", "turn the volume up", None, True, lambda: change_volume(10)),
    Action("volume_down", "turn the volume down", None, True, lambda: change_volume(-10)),
    Action("brightness_up", "make the screen brighter", None, True, lambda: press_code(144)),
    Action("brightness_down", "make the screen dimmer", None, True, lambda: press_code(145)),
    Action("music_pause", "pause the music", None, True, lambda: music("pause")),
    Action("music_play", "play or resume the music", None, True, lambda: music("play")),
    Action("music_skip", "skip to the next song", None, True, lambda: music("next track")),
    Action("browser_back", "go back a page in the browser", None, True, lambda: in_browser("[")),
    Action(
        "browser_reload", "reload the page in the browser", None, False, lambda: in_browser("r")
    ),
    Action("screenshot_take", "take a screenshot", None, True, take_screenshot),
    Action(
        "safari_new_window", "open a new Safari window", None, True, lambda: new_window("Safari")
    ),
    Action("terminal_new", "open a new terminal window", None, True, lambda: new_window("Ghostty")),
    Action("apps_hide_all", "hide every app's windows", None, True, hide_all_apps),
    Action(
        "downloads_show",
        "show the Downloads folder",
        None,
        True,
        lambda: command("open", str(Path.home() / "Downloads")),
    ),
    Action("app_open", "open an app or switch to it", "app", True, open_app),
    Action("app_quit", "quit an app", "running app", False, quit_app),
]


def app_targets(target: str, snapshot: dict, usual_apps: list[str]) -> list[str]:
    """The apps an action can act on: the running apps in the snapshot, then, for "app", the
    usual apps that aren't running."""
    running = [app["name"] for app in snapshot["apps"]]
    if target == "running app":
        return running
    return running + [app for app in usual_apps if app not in running]


def try_all(app: str, delay: float) -> None:
    """Run each action after Enter and a countdown; actions with a target act on `app`."""
    for action in ACTIONS:
        on = f" on {app}" if action.target else ""
        undo = "reversible" if action.reversible else "not reversible"
        answer = input(
            f"\n{action.name}{on}: {action.description} ({undo}). Enter, s skip, q quit: "
        )
        if answer == "q":
            return
        if answer == "s":
            continue
        print(f"  running in {delay:.0f} s: switch to the app it works on")
        time.sleep(delay)
        try:
            action.run(app) if action.target else action.run()
            print("  done")
        except RuntimeError as error:
            print(f"  failed: {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Try every harness action in turn.")
    parser.add_argument("--app", default="Calculator", help="the app for app_open and app_quit")
    parser.add_argument("--delay", type=float, default=3.0, help="seconds before each action")
    args = parser.parse_args()
    try_all(args.app, args.delay)
