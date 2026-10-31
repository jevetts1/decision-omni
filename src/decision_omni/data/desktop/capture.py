"""Reading the Mac's desktop: a raw snapshot of the apps, their windows and Safari's tabs, a
screenshot of each display, and whether the screen is locked.

Read with JavaScript for Automation (JXA), run by `osascript`. Window titles need the terminal
to have Accessibility permission. Reading Safari's tabs needs permission to control Safari,
which macOS asks for the first time.
"""

import json
import subprocess
from pathlib import Path

MAX_DISPLAYS = 4

APPS_SCRIPT = """
const events = Application("System Events");
const processes = events.applicationProcesses.whose({backgroundOnly: false})();
JSON.stringify(processes.map(p => ({
  name: p.displayedName(),
  focused: p.frontmost(),
  windows: p.windows.name(),
})));
"""

SAFARI_SCRIPT = """
const safari = Application("Safari");
JSON.stringify(!safari.running() ? [] : safari.windows().map(w => {
  const titles = w.tabs.name();
  const urls = w.tabs.url();
  const current = w.currentTab.index();
  return titles.map((title, i) => ({title, url: urls[i], current: i + 1 === current}));
}));
"""


LOCK_SCRIPT = """
ObjC.import("CoreGraphics");
const session = ObjC.deepUnwrap(ObjC.castRefToObject($.CGSessionCopyCurrentDictionary()));
JSON.stringify(session.CGSSessionScreenIsLocked === true);
"""


def run_jxa(script: str):
    """Run a JXA script and parse the JSON it prints."""
    result = subprocess.run(
        ["osascript", "-l", "JavaScript", "-e", script],
        capture_output=True,
        text=True,
        check=False,  # a failure raises below, with osascript's own message
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())
    return json.loads(result.stdout)


def screen_locked() -> bool:
    """macOS adds `CGSSessionScreenIsLocked` to the login session's details only while locked."""
    return run_jxa(LOCK_SCRIPT)


def snapshot_desktop() -> dict:
    apps = run_jxa(APPS_SCRIPT)
    return {
        "focused_app": next((app["name"] for app in apps if app["focused"]), None),
        "apps": [{"name": app["name"], "windows": app["windows"]} for app in apps],
        "safari_windows": run_jxa(SAFARI_SCRIPT),  # one list of tabs per window
    }


def take_screenshots(directory: Path, stem: str) -> list[str]:
    """Save one PNG per display, main display first, and return their file names.

    `screencapture` writes one file per display and leaves spare names unused. It needs the
    terminal to have Screen Recording permission.
    """
    paths = [directory / f"{stem}-display{i}.png" for i in range(1, MAX_DISPLAYS + 1)]
    result = subprocess.run(
        ["screencapture", "-x", *map(str, paths)],  # -x: no camera sound
        capture_output=True,
        text=True,
        check=False,
    )
    written = [path.name for path in paths if path.exists()]
    if not written:
        raise RuntimeError(result.stderr.strip() or "screencapture wrote no images")
    return written
