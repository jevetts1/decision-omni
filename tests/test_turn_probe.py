import numpy as np
import pytest

from decision_omni.experiments.turn.probe import (
    cross_entropy,
    fit_probe,
    head_start,
    length_weights,
    sklearn_probe,
    split_fit_validation,
)
from decision_omni.tools.vectors import standardiser


def test_split_keeps_each_group_share_and_is_disjoint():
    clips = [
        {"source": s, "finished": f}
        for s, f, n in [("a", True, 60), ("a", False, 30), ("b", True, 10)]
        for _ in range(n)
    ]
    fit, validation = split_fit_validation(clips, n_validation=20)
    assert set(fit).isdisjoint(validation) and len(fit) + len(validation) == len(clips)
    groups = [(clips[i]["source"], clips[i]["finished"]) for i in validation]
    assert [groups.count(g) for g in [("a", True), ("a", False), ("b", True)]] == [12, 6, 2]
    assert np.array_equal(validation, split_fit_validation(clips, n_validation=20)[1])


def test_standardiser_leaves_constant_features_alone():
    mean, std = standardiser(np.array([[1.0, 5.0], [3.0, 5.0]]))
    assert mean.tolist() == [2.0, 5.0] and std.tolist() == [1.0, 1.0]


def test_head_start_gives_the_head_logit_on_standardised_inputs():
    rng = np.random.default_rng(0)
    h, d = rng.normal(3, 2, (5, 4)), rng.normal(size=4)
    mean, std = standardiser(h)
    w, b = head_start(d, mean, std)
    assert np.allclose((h - mean) / std @ w + b, h @ d)


def test_side_by_side_fits_each_match_lbfgs():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 5))
    y = (x @ [1.0, -2.0, 0.5, 0, 0] + rng.normal(size=400) > 0).astype(np.float32)
    lams = [0.01, 0.3]
    run = fit_probe(x, y, lams, x, y, steps=3000, lr=0.05)
    for i, lam in enumerate(lams):
        w, b = sklearn_probe(x, y, lam)
        assert run["train"][-1, i] == pytest.approx(cross_entropy(x, y, w, b), abs=1e-4)
        assert run["w"][i] == pytest.approx(w, abs=1e-2)
        assert run["b"][i] == pytest.approx(b, abs=1e-2)


def test_length_weights_balance_labels_within_each_band():
    seconds = np.array([1.0, 1.1, 1.2, 1.3, 5.0, 5.1, 5.2, 5.3])
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    w = length_weights(seconds, y, bins=2)
    for band in (slice(0, 4), slice(4, 8)):
        assert w[band][y[band] == 0].sum() == pytest.approx(w[band][y[band] == 1].sum())


def test_weighted_loss_equals_repeating_clips():
    import torch

    from decision_omni.experiments.turn.probe import mean_cross_entropy

    x, y = torch.randn(3, 2), torch.tensor([1.0, 0.0, 1.0])
    w, b = torch.randn(1, 2), torch.zeros(1)
    repeated = mean_cross_entropy(x[[0, 0, 1, 2]], y[[0, 0, 1, 2]], w, b)
    weighted = mean_cross_entropy(x, y, w, b, torch.tensor([2.0, 1.0, 1.0]))
    assert torch.allclose(repeated, weighted)
