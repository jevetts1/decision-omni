import math
import statistics

import pytest

from decision_omni.tools.metrics import auc, brier, calibration_error, pearson, rmse


def test_brier_ends():
    assert brier({"a": 1.0, "b": 0.0}, "a") == 0
    assert brier({"a": 0.0, "b": 1.0}, "a") == 2
    assert brier({"a": 0.5, "b": 0.5}, "a") == pytest.approx(0.5)


def test_calibration_error():
    honest = [{"top_probability": 0.75, "correct": c} for c in (True, True, True, False)]
    overconfident = [{"top_probability": 0.95, "correct": c} for c in (True, False)]
    assert calibration_error(honest) == pytest.approx(0)
    assert calibration_error(overconfident) == pytest.approx(0.45)


def test_auc_ends():
    def rows(positive, negative):
        return [{"label": True, "x": x} for x in positive] + [
            {"label": False, "x": x} for x in negative
        ]

    assert auc(rows([3, 4], [1, 2]), "x", "label") == 1
    assert auc(rows([1, 2], [3, 4]), "x", "label") == 0
    assert auc(rows([1, 1], [1, 1]), "x", "label") == 0.5


def test_pearson_ignores_offset_and_scale():
    rows = [{"x": x, "y": y} for x, y in [(1, 2.0), (2, 2.5), (3, 4.5), (4, 4.0)]]
    shifted = [{"x": 10 * row["x"] - 3, "y": row["y"]} for row in rows]
    assert pearson(rows, "x", "y") == pytest.approx(
        statistics.correlation([1, 2, 3, 4], [2.0, 2.5, 4.5, 4.0])
    )
    assert pearson(shifted, "x", "y") == pytest.approx(pearson(rows, "x", "y"))


def test_rmse():
    assert rmse([{"x": 1, "y": 1}, {"x": 2, "y": 2}], "x", "y") == 0
    assert rmse([{"x": 1, "y": 2}, {"x": 4, "y": 2}], "x", "y") == pytest.approx(math.sqrt(2.5))


def test_paired_bootstrap_sees_a_consistent_gain_and_no_gain():
    import numpy as np

    from decision_omni.tools.metrics import paired_bootstrap

    a = np.array([1.0] * 70 + [0.0] * 30)
    b = a.copy()
    b[70:85] = 1.0  # B gets 15 more right and none fewer
    diff, low, _ = paired_bootstrap(lambda i: b[i].mean() - a[i].mean(), 100)
    assert diff == pytest.approx(0.15) and low > 0
    assert paired_bootstrap(lambda i: a[i].mean() - a[i].mean(), 100) == (0.0, 0.0, 0.0)


def test_cluster_bootstrap_counts_copies_once():
    import numpy as np

    from decision_omni.tools.metrics import paired_bootstrap

    rng = np.random.default_rng(1)
    a = rng.integers(0, 2, 50).astype(float)
    b = rng.integers(0, 2, 50).astype(float)
    a, b = np.repeat(a, 2), np.repeat(b, 2)  # every item twice, like a take on two microphones
    clusters = np.repeat(np.arange(50), 2)
    difference = lambda i: b[i].mean() - a[i].mean()
    _, low, high = paired_bootstrap(difference, 100)
    _, low_c, high_c = paired_bootstrap(difference, 100, clusters=clusters)
    assert high_c - low_c > 1.2 * (high - low)


RESULTS = [  # top option, its probability, the answer
    {"top": "A", "top_probability": 0.95, "answer": "A"},  # right
    {"top": "B", "top_probability": 0.90, "answer": "C"},  # wrong action
    {"top": "A", "top_probability": 0.80, "answer": "A"},  # right
    {"top": "none", "top_probability": 0.70, "answer": "A"},  # missed: doesn't act
    {"top": "B", "top_probability": 0.60, "answer": "none"},  # acts on nothing: wrong
]


def test_selective_curve_threshold_and_right_actions():
    from decision_omni.tools.metrics import (
        right_at_cap,
        selective,
        selective_curve,
        threshold_for,
    )

    p, wrong, right = selective_curve(RESULTS, "none")
    assert p.tolist() == [0.95, 0.90, 0.80, 0.60]
    assert wrong.tolist() == [0.0, 0.2, 0.2, 0.4]  # out of all 5 questions
    assert right.tolist() == [0.25, 0.25, 0.5, 0.5]  # out of the 4 with a real answer
    assert threshold_for(RESULTS, 0.0, "none") == 0.95
    assert threshold_for(RESULTS, 0.2, "none") == 0.80
    assert threshold_for(RESULTS[1:], 0.0, "none") == math.inf  # the surest action is wrong
    assert selective(RESULTS, 0.80, "none") == {"wrong_actions": 0.2, "right_actions": 0.5}
    assert right_at_cap(RESULTS, 0.2, "none") == 0.5
    assert right_at_cap(RESULTS, 0.0, "none") == 0.25
