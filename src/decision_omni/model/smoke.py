"""Run one request per clip in data/smoke and print the answers with timings.

Run from the repo root with `python -m decision_omni.model.smoke`.
"""

import json
import time
from pathlib import Path

from decision_omni.model.decision_model import DecisionModel

QUESTIONS = {
    "finished": {
        "type": "noul",
        "instructions": "Has the speaker finished their command?",
    },
    "intent": {
        "type": "choice",
        "instructions": "What does the speaker want the computer to do?",
        "criteria": {
            "open_app": "Open an application",
            "close_window": "Close the current window",
            "search_web": "Search the web",
            "none": "Nothing, this is not a command",
        },
    },
    "progress": {
        "type": "score",
        "instructions": "How much of the command has the speaker said?",
        "criteria": [
            "Nothing actionable yet",
            "An action but no target",
            "An action and part of a target",
            "An action and a full target, with nothing trailing",
        ],
    },
}
STATE = {"focused_app": "Finder", "dock": ["Slack", "Spotify", "Safari"]}


def main() -> None:
    start = time.perf_counter()
    model = DecisionModel.load("models/Qwen2.5-Omni-3B")
    print(f"loaded on {model.device} in {time.perf_counter() - start:.1f}s")

    for clip in sorted(Path("data/smoke").glob("*.wav")):
        start = time.perf_counter()
        response = model.decide({"state": STATE, "audio": str(clip), "questions": QUESTIONS})
        elapsed = time.perf_counter() - start
        print(f"\n{clip.name} ({elapsed * 1000:.0f} ms for {len(QUESTIONS)} questions)")
        print(json.dumps(response["answers"], indent=2))


if __name__ == "__main__":
    main()
