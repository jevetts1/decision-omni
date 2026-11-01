"""What every source's score questions share (milestone 4).

Every score is projected onto 0-9, unrounded, so every question has ten levels and every digit
code gets trained; only levels 0 and 9 are described in words, as a harness would ask (decisions
table, Score levels). The source modules (`nisqa`, `speechocean762`, `crema_d`, `ravdess`) build
their questions from these.
"""

import math
import statistics
from collections.abc import Sequence
from pathlib import Path

LEVELS = 10


def project(value: float, scale: tuple[float, float]) -> float:
    """A label on [low, high] moved onto 0-9, unrounded, so every question has ten levels."""
    low, high = scale
    return (value - low) / (high - low) * (LEVELS - 1)


def end_criteria(worst: str, best: str) -> list[str]:
    """Ten levels with only the ends described, as a harness would write them."""
    return [worst] + [""] * (LEVELS - 2) + [best]


def level_counts(scores: list[float]) -> list[int]:
    """How many scores round to each whole level, halves rounded up."""
    counts = [0] * LEVELS
    for score in scores:
        counts[math.floor(score + 0.5)] += 1
    return counts


def rmse(scores: list[float], guess: float | Sequence[float]) -> float:
    """Root mean squared error against one guess for every score, or one guess per score."""
    guesses = guess if isinstance(guess, Sequence) else [guess] * len(scores)
    return math.sqrt(statistics.fmean((s - g) ** 2 for s, g in zip(scores, guesses)))


def missing_audio(rows: list[dict]) -> list[str]:
    """Rows whose audio file isn't on disk."""
    paths = {Path(row["audio_dir"]) / row["audio"] for row in rows}
    return sorted(str(path) for path in paths if not path.exists())
