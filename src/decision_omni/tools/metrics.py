"""Metrics shared by the baselines: Brier score, calibration error, AUC, Pearson correlation and
RMSE."""

import math
import statistics

import numpy as np

CALIBRATION_BINS = 10


def brier(probabilities: dict[str, float], answer: str) -> float:
    """Sum over options of the squared gap to 1 (right) or 0 (wrong): 0 is perfect, 2 is the
    worst, a confident wrong answer."""
    return sum((p - (name == answer)) ** 2 for name, p in probabilities.items())


def calibration_error(results: list[dict], bins: int = CALIBRATION_BINS) -> float:
    """Expected calibration error: group answers by the top option's probability, then average
    the gap between that probability and the accuracy in each group."""
    groups = [[] for _ in range(bins)]
    for result in results:
        groups[min(int(result["top_probability"] * bins), bins - 1)].append(result)
    return sum(
        len(group)
        / len(results)
        * abs(
            statistics.fmean(r["correct"] for r in group)
            - statistics.fmean(r["top_probability"] for r in group)
        )
        for group in groups
        if group
    )


def auc(rows: list[dict], key: str, label: str) -> float:
    """Chance that a random row where `label` is true has a larger `key` than a random row where
    it is false, ties counting half: 0.5 means `key` says nothing about the label; 1 or 0 means
    it separates them."""
    positive = [row[key] for row in rows if row[label]]
    negative = [row[key] for row in rows if not row[label]]
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def pearson(rows: list[dict], key: str, target: str) -> float:
    """Pearson correlation between `key` and `target`: Σ(x − x̄)(y − ȳ) / √(Σ(x − x̄)² · Σ(y − ȳ)²).
    1 is a rising straight line, 0 no linear relationship; offset and scale don't change it."""
    x = [row[key] for row in rows]
    y = [row[target] for row in rows]
    x_mean, y_mean = statistics.fmean(x), statistics.fmean(y)
    covariance = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
    spread = math.sqrt(sum((xi - x_mean) ** 2 for xi in x) * sum((yi - y_mean) ** 2 for yi in y))
    return covariance / spread


def rmse(rows: list[dict], key: str, target: str) -> float:
    """Root mean squared error: the typical gap between `key` and `target`, in their units."""
    return math.sqrt(statistics.fmean((row[key] - row[target]) ** 2 for row in rows))


def paired_bootstrap(difference, n_items: int, resamples: int = 2000, seed: int = 0):
    """`difference(indices)` (model B's score minus model A's on those items) over all items, and
    a 95% interval from resampling the items with replacement. Both models answered the same
    items, so each draw resamples them together: that cancels what the items share (some are just
    hard) and gives a much narrower interval than two separate margins would."""
    rng = np.random.default_rng(seed)
    draws = [difference(rng.integers(0, n_items, n_items)) for _ in range(resamples)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(difference(np.arange(n_items))), float(low), float(high)
