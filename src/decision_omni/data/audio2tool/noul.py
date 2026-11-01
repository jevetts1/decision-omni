"""Yes/no ("noul") questions from Audio2Tool's labels (milestone 4): does the speaker want this
tool?

Built from the choice questions (`questions.py`), so the same clips sit in the same splits and
the held-out actions stay out of training. Each clip gets one question about one tool of its own
domain, named as the choice options are (`questions.option`: one format, as the tool name, the
registry's description, or both). Yes (YES_RATE of clips) asks about the clip's tool. No asks
about:
- the tool the speaker corrected away from, or the background speaker's, when the clip has one,
  as the choice questions always offer it;
- otherwise a tool drawn in proportion to how often each is the answer in train, never one of
  the clip's other requests, which the speaker does want.

The held-out file asks only about held-out tools: Yes its own, No another held-out tool of its
domain, drawn in proportion to how often each is the answer there (training never answers one).
Every question there names a tool training never saw, so "Yes when the tool is new" gains
nothing. Train, devel and test never name a held-out tool.

As for SLURP, each file is thinned to Yes and No equally often for each tool asked about
(`noul.balanced`). Two clips appear twice in Audio2Tool's own files (same audio, same row);
each is asked once.

Run from the repo root with `python -m decision_omni.data.audio2tool.noul` after
`decision_omni.data.audio2tool.questions`; it writes <split>_noul.jsonl for train, devel, test and
heldout to data/audio2tool/questions/.
"""

import random
from collections import Counter, defaultdict
from pathlib import Path

from ..choice import DETAILS, FORMATS, SEED, sample_intents
from ..noul import (
    YES_RATE,
    balanced,
    blind_scores,
    intent_instructions,
    load_rows,
    noul_row,
    unbalanced_floor,
    write_rows,
    yes_share,
)
from .load import AUDIO2TOOL_DIR, load_clips, load_registry
from .questions import HELD_OUT, lure_tools, option, other_tools

SPLITS = ("train", "devel", "test", "heldout")
KEPT_FIELDS = ("source", "tier", "domain", "sentence", "speaker", "audio", "audio_dir", "intent")


def load_questions(name: str, root: Path = AUDIO2TOOL_DIR) -> list[dict]:
    """The choice question rows of one split, one per clip: two clips are in Audio2Tool twice."""
    rows = {}
    for row in load_rows(root / "questions" / f"{name}.jsonl"):
        rows.setdefault(row["audio"], row)
    return list(rows.values())


def clips_by_audio(root: Path = AUDIO2TOOL_DIR) -> dict[str, dict]:
    """Audio2Tool's own rows by audio path, for the clip's other requests and lures, which the
    choice rows don't keep."""
    return {clip["path"]: clip for clip in load_clips(root)}


def domain_weights(rows: list[dict]) -> dict[str, Counter]:
    """For each domain, how often each tool is the answer."""
    weights = defaultdict(Counter)
    for row in rows:
        weights[row["domain"]][row["intent"]] += 1
    return weights


def asked_tool(row: dict, clip: dict, weights: dict[str, int]) -> tuple[bool, str]:
    """Whether the answer is Yes, and the tool asked about: the clip's own, a lure, or one drawn
    from `weights` that the speaker didn't ask for."""
    rng = random.Random(f"{SEED}:{row['audio']}:noul")
    if rng.random() < YES_RATE:
        return True, row["intent"]
    lures = sorted(lure_tools(clip) & set(weights))
    if lures:
        return False, rng.choice(lures)
    exclude = {row["intent"]} | other_tools(clip)
    return False, sample_intents(weights, 1, rng, exclude)[0]


def tool_question(row: dict, clip: dict, weights: dict, registry: dict, file: str) -> dict:
    """The clip's "Does the speaker want ...?" question, its tool named as a choice option."""
    answer, asked = asked_tool(row, clip, weights)
    rng = random.Random(f"{SEED}:{row['audio']}:noul:names")
    style, detail = rng.choice(list(FORMATS)), rng.choice(DETAILS)
    name, description = option(asked, registry[asked]["description"], style, detail)
    instructions = intent_instructions(name, description, rng)
    fields = {key: row[key] for key in KEPT_FIELDS}
    return noul_row(fields, "audio2tool", "intent", file, instructions, answer, asked)


def tool_questions(rows, clips, weights, registry, file: str) -> list[dict]:
    """One question per clip, before balancing."""
    return [
        tool_question(row, clips[row["audio"]], weights[row["domain"]], registry, file)
        for row in rows
    ]


def summarise(name: str, questions: list[dict], raw: list[dict], clips: dict, train: list):
    """Counts and balance, the shortcut balancing removed (`raw` is before it), and the blind
    rules learned from `train`, on every file but train itself."""
    yes = sum(q["answer"] for q in questions)
    held_out = sum(q["asked"] in HELD_OUT for q in questions)
    lures = sum(q["asked"] in lure_tools(clips[q["audio"]]) for q in questions)
    print(
        f"{name}: {len(questions):,} questions from {len(raw):,} clips "
        f"({len(questions) / len(raw):.1%}); Yes {yes:,}, No {len(questions) - yes:,}; "
        f"asking about a held-out tool {held_out:,}; No asking about a lure {lures:,}"
    )
    print(
        f"  before balancing: Yes {yes_share(raw):.1%}; "
        f"Yes rate per asked, fitted to them, {unbalanced_floor(raw):.1%}"
    )
    print(f"  domains: {dict(Counter(q['domain'] for q in questions).most_common())}")
    print(f"  tiers: {dict(Counter(q['tier'] for q in questions).most_common())}")
    print(f"  tools asked about: {len({q['asked'] for q in questions})}")
    if name != "train":
        scores = blind_scores(questions, train)
        print("  blind: " + ", ".join(f"{rule} {score:.1%}" for rule, score in scores.items()))


def main(root: Path = AUDIO2TOOL_DIR) -> None:
    registry = load_registry(root)
    clips = clips_by_audio(root)
    rows = {name: load_questions(name, root) for name in SPLITS}
    seen = domain_weights(rows["train"])
    unseen = domain_weights(rows["heldout"])
    raw = {
        name: tool_questions(
            rows[name], clips, unseen if name == "heldout" else seen, registry, name
        )
        for name in SPLITS
    }
    questions = {name: balanced(raw[name]) for name in SPLITS}
    for name in SPLITS:
        summarise(name, questions[name], raw[name], clips, questions["train"])
        write_rows(root / "questions" / f"{name}_noul.jsonl", questions[name])


if __name__ == "__main__":
    main()
