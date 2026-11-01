import numpy as np
import pytest

from decision_omni.tools.weights import length_weights


def test_length_weights_balance_labels_within_each_band():
    seconds = np.array([1.0, 1.1, 1.2, 1.3, 5.0, 5.1, 5.2, 5.3])
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    w = length_weights(seconds, y, bins=2)
    for band in (slice(0, 4), slice(4, 8)):
        assert w[band][y[band] == 0].sum() == pytest.approx(w[band][y[band] == 1].sum())


def test_length_weights_cap_the_rare_label():
    seconds = np.arange(22, dtype=float)
    y = np.array([1] + [0] * 21)
    w = length_weights(seconds, y, bins=1, cap=5)
    assert w[0] == 5 and w[1:] == pytest.approx(22 / 2 / 21)
