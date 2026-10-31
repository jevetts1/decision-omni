import random

import numpy as np

from decision_omni.data.smart_turn.cut import (
    MIN_KEPT,
    MIN_REMOVED,
    choose_cut,
    pause_cuts,
    speech_regions,
)

SR = 16000


def turn(*parts: tuple[str, float]) -> np.ndarray:
    """A fake turn: ("tone", seconds) for speech, ("quiet", seconds) for a pause."""
    pieces = []
    for kind, seconds in parts:
        t = np.arange(int(seconds * SR)) / SR
        pieces.append(0.5 * np.sin(2 * np.pi * 220 * t) if kind == "tone" else np.zeros_like(t))
    return np.concatenate(pieces).astype(np.float32)


def test_pause_cuts_find_the_pause_between_two_stretches_of_speech():
    regions = speech_regions(turn(("tone", 1.5), ("quiet", 0.4), ("tone", 1.0)))
    ((end, start),) = pause_cuts(regions, SR)
    assert abs(end / SR - 1.5) < 0.05 and abs(start / SR - 1.9) < 0.05


def test_cuts_keep_and_remove_enough_and_match_the_trailing_pause():
    paused = turn(("tone", 1.5), ("quiet", 0.4), ("tone", 1.0), ("quiet", 0.3))
    unbroken = turn(("tone", 2.5), ("quiet", 0.3))
    for waveform, kind in [(paused, "pause"), (unbroken, "speech")]:
        regions = speech_regions(waveform)
        last_end = regions[-1][1]
        for seed in range(20):
            cut = choose_cut(waveform, SR, random.Random(seed))
            assert cut["kind"] == kind
            assert cut["cut_end"] >= MIN_KEPT * SR
            assert last_end - cut["cut_end"] >= MIN_REMOVED * SR - SR // 100
            if kind == "pause":
                assert cut["full_end"] - last_end == cut["cut_end"] - regions[0][1]
            else:
                assert cut["full_end"] == last_end


def test_too_short_turns_are_skipped():
    assert choose_cut(turn(("tone", 1.2)), SR, random.Random(0)) is None
