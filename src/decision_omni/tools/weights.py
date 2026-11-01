"""Clip weights that stop a blind cue from predicting the label.

Shared by the "finished?" probes (`experiments/turn/`) and the turn questions for the mixed LoRA
(`data/smart_turn/questions.py`), so data code doesn't import from experiments.
"""

import numpy as np


def length_weights(seconds: np.ndarray, y: np.ndarray, bins: int = 10, cap: float = 10):
    """Clip weights that give both labels the same total weight within each length band.

    In the cut-off pairs a cut clip is always shorter than its whole version, and in human_5
    the unfinished clips are longer, so clip length alone predicts the label. Weighted this way,
    both labels have the same length distribution and length carries almost nothing.

    The bands hold equal numbers of clips. A clip's weight is (clips in its band / 2) / (clips
    with its label in its band), capped so a few clips can't dominate.
    """
    edges = np.quantile(seconds, np.linspace(0, 1, bins + 1))
    band = np.clip(np.searchsorted(edges, seconds, side="right") - 1, 0, bins - 1)
    weights = np.ones(len(y))
    for b in range(bins):
        in_band = band == b
        for label in (0, 1):
            mask = in_band & (y == label)
            if mask.any():
                weights[mask] = in_band.sum() / 2 / mask.sum()
    return np.minimum(weights, cap)
