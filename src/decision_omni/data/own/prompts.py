"""The script for recording our own "finished?" benchmark: desktop commands, each said in several ways.

Every command has a first part and a continuation ("Open Spotify" / "and play my focus
playlist"), and is said in each of the ways in WAYS: some finished, some stopped partway, each
with how to say it. The finished ways include a pause inside the command, so a pause doesn't
always mean the end; the unfinished ways include one that is a complete sentence said as if more
is coming, so the words don't always give it away. The "pause inside" recordings can also be cut
at their pause later, giving unfinished clips whose continuation was real.

The items are shuffled with a fixed seed, so labels and ways are spread through the session:
recorded in blocks, a change in mic position or voice over the session would line up with the
label and become a shortcut.

Run from the repo root with `python -m decision_omni.data.own.prompts`; it writes
data/own/prompts.jsonl. Record them with `python -m decision_omni.data.own.record`.
"""

import json
import random
from pathlib import Path

OWN_DIR = Path("data/own")
SEED = 0

COMMANDS = [
    ("Open Spotify", "and play my focus playlist"),
    ("Pause the music", "for a few minutes"),
    ("Skip this song", "and the next one too"),
    ("Switch to Safari", "and go to the GitHub tab"),
    ("Open a new Safari window", "with arxiv in it"),
    ("Search arxiv for turn detection", "from the last year"),
    ("Go back a page", "in Safari"),
    ("Reload this page", "and scroll to the top"),
    ("Close this tab", "and the one next to it"),
    ("Open YouTube", "and search for lo-fi beats"),
    ("Open the Anthropic docs", "on prompt caching"),
    ("Close all the Firefox tabs", "except this one"),
    ("Open a new terminal", "in the decision omni folder"),
    ("Switch to Ghostty", "and clear the screen"),
    ("Open VS Code", "with the decision omni project"),
    ("Open the plan", "in VS Code"),
    ("Show me my downloads", "sorted by date"),
    ("Open Finder", "in the documents folder"),
    ("Open the PDF in Preview", "and zoom in a bit"),
    ("Take a screenshot", "of the whole screen"),
    ("Move this window to the other screen", "and make it full screen"),
    ("Minimise everything", "except VS Code"),
    ("Turn the volume down", "a little bit"),
    ("Turn on do not disturb", "until tomorrow morning"),
    ("Open System Settings", "and go to Sound"),
    ("Make the screen brighter", "by a couple of steps"),
    ("Open my GitHub notifications", "for this repo"),
    ("Close Preview", "and the Finder windows"),
    ("Start a timer", "for twenty five minutes"),
    ("Show me the weather", "for this afternoon"),
]

# (name, finished, how to say it, text from the first part and continuation)
WAYS = [
    (
        "statement",
        True,
        "a complete command, voice falling at the end",
        lambda first, rest: f"{first}.",
    ),
    (
        "long",
        True,
        "a complete command, voice falling at the end",
        lambda first, rest: f"{first} {rest}.",
    ),
    (
        "question",
        True,
        "a question, voice rising at the end",
        lambda first, rest: f"Can you {first[0].lower()}{first[1:]}?",
    ),
    (
        "pause inside",
        True,
        "pause for about a second at the dots, then finish, voice falling",
        lambda first, rest: f"{first} ... {rest}.",
    ),
    (
        "trailing and",
        False,
        "stop after 'and' as if you're about to say more",
        lambda first, rest: f"{first} and ...",
    ),
    (
        "hesitation",
        False,
        "stop after 'um' as if you're still deciding",
        lambda first, rest: f"{' '.join(first.split()[:2])}, um ...",
    ),
    (
        "more coming",
        False,
        "a complete sentence, but voice stays up as if listing more",
        lambda first, rest: f"{first}, ...",
    ),
]


def items(commands=COMMANDS, ways=WAYS) -> list[dict]:
    """Every command said every way, shuffled with a fixed seed."""
    rows = [
        {
            "id": f"{c:02d}-{name.replace(' ', '_')}",
            "text": text(first, rest),
            "finished": finished,
            "way": name,
            "how": how,
        }
        for c, (first, rest) in enumerate(commands)
        for name, finished, how, text in ways
    ]
    random.Random(SEED).shuffle(rows)
    return rows


def main() -> None:
    rows = items()
    OWN_DIR.mkdir(parents=True, exist_ok=True)
    with open(OWN_DIR / "prompts.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    finished = sum(row["finished"] for row in rows)
    print(f"{len(rows)} items: {finished} finished, {len(rows) - finished} unfinished")
    for row in rows[:8]:
        label = "FINISHED" if row["finished"] else "NOT FINISHED"
        print(f"  {label:<13}{row['text']:<60}({row['how']})")


if __name__ == "__main__":
    main()
