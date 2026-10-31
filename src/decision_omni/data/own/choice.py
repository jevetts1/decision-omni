"""Choice questions from the user's own takes: which desktop action does the speaker want?

The first test on what the model is for: the user's voice and desktop commands, none of them in
SLURP. Each of the 30 commands in `prompts.COMMANDS` is one action, named like SLURP's intents
(`spotify_open`, `tab_close`). Every take said in a finished way gets one question, built as
SLURP's test questions are (`slurp.questions.intent_question`: 4-8 options, none_of_these last and
the answer 15% of the time, letters A, B, C), with distractors drawn evenly from the other 29
actions. Every action is the answer equally often, so chance is the blind floor. The takes said in
unfinished ways are left out: some stop before the action is said ("Open the, um").

A harder version asks every take with 26 options (25 of the 30 actions and none_of_these), so
near-duplicates such as `safari_switch` and `safari_new_window` nearly always appear together; it
goes to choice_26.jsonl.

No desktop state goes in the prompt yet, so this tests the voice and the unseen actions alone.
Commands such as "Close this tab" depend on the screen, which a later version adds.

Run from the repo root with `python -m decision_omni.data.own.choice` after
`decision_omni.data.own.manifest`; it writes data/own/choice.jsonl, with audio from the trimmed
takes.
"""

import json
from collections import Counter

from ..slurp.questions import (
    MAX_OPTIONS,
    NONE,
    OPTION_RANGES,
    intent_question,
    option_count,
    scenario,
    with_letters,
)
from .prompts import COMMANDS, OWN_DIR

ACTIONS = [  # one per prompts.COMMANDS entry, in order
    "spotify_open",
    "music_pause",
    "music_skip",
    "safari_switch",
    "safari_new_window",
    "arxiv_search",
    "browser_back",
    "browser_reload",
    "tab_close",
    "youtube_open",
    "docs_open",
    "firefox_close_tabs",
    "terminal_new",
    "ghostty_switch",
    "vscode_open",
    "plan_open",
    "downloads_show",
    "finder_open",
    "preview_open_pdf",
    "screenshot_take",
    "window_move_display",
    "windows_minimise_all",
    "volume_down",
    "do_not_disturb_on",
    "settings_open",
    "brightness_up",
    "github_notifications_open",
    "preview_close",
    "timer_start",
    "weather_show",
]
WAYS = ("statement", "long", "question", "pause inside")  # the finished ways
AUDIO_DIR = OWN_DIR / "trimmed"
OUT = OWN_DIR / "choice.jsonl"
OUT_26 = OWN_DIR / "choice_26.jsonl"  # every take with MAX_OPTIONS options


def take_rows(takes: list[dict]) -> list[dict]:
    """The finished takes, each with its action, in the shape of a SLURP split row."""
    return [
        {
            "audio": take["audio"],
            "audio_dir": str(AUDIO_DIR),
            "sentence": take["text"],
            "intent": ACTIONS[int(take["id"].split("-")[0])],
            "way": take["way"],
            "speaker": "user",
            "unseen_speaker": True,
        }
        for take in takes
        if take["way"] in WAYS
    ]


def questions(takes: list[dict], n_options: int | None = None) -> list[dict]:
    """One question per finished take: 4-8 options as in SLURP's test, or `n_options` each."""
    weights = {action: 1 for action in ACTIONS}  # every action equally likely as an option
    low, high = OPTION_RANGES["test"]
    return [
        with_letters(
            intent_question(row, weights, n_options or option_count(row, low, high)),
            at_random=False,
        )
        for row in take_rows(takes)
    ]


def main() -> None:
    assert len(ACTIONS) == len(COMMANDS)
    with open(OWN_DIR / "trimmed.jsonl") as f:
        takes = [json.loads(line) for line in f]
    rows = questions(takes)
    with open(OUT, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    with open(OUT_26, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in questions(takes, MAX_OPTIONS))
    chance = sum(1 / len(q["question"]["criteria"]) for q in rows) / len(rows)
    none = sum(q["answer"] == NONE for q in rows) / len(rows)
    same_app = sum(
        sum(scenario(o) == scenario(q["intent"]) for o in q["question"]["criteria"]) > 1
        for q in rows
    )
    print(f"{len(rows)} questions, {none:.0%} answered none_of_these, chance {chance:.1%}")
    print(f"questions with another action of the same app or kind as an option: {same_app}")
    print(f"answers per action: {sorted(Counter(q['intent'] for q in rows).values())[::10]} ...")
    for q in rows[:3]:
        print(f'  "{q["sentence"]}" -> {q["answer"]}: {list(q["question"]["criteria"])}')


if __name__ == "__main__":
    main()
