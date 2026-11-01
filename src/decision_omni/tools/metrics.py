"""Metrics shared by the baselines: Brier score, calibration error, AUC, Pearson correlation,
RMSE, paired bootstrap intervals, and selective prediction (acting only above a threshold)."""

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


def cluster_groups(clusters) -> list[np.ndarray]:
    """The item indices of each cluster."""
    _, inverse = np.unique(np.asarray(clusters), return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)


def paired_bootstrap(difference, n_items: int, resamples: int = 2000, seed: int = 0, clusters=None):
    """`difference(indices)` (model B's score minus model A's on those items) over all items, and
    a 95% interval from resampling the items with replacement. Both models answered the same
    items, so each draw resamples them together: that cancels what the items share (some are just
    hard) and gives a much narrower interval than two separate margins would.

    With `clusters` (one label per item, such as SLURP's sentence ID), each draw takes whole
    clusters instead of items. Near-copies, such as one take on a headset and a room microphone,
    then count as the one piece of evidence they are, which widens the interval."""
    rng = np.random.default_rng(seed)
    if clusters is None:
        draws = [difference(rng.integers(0, n_items, n_items)) for _ in range(resamples)]
    else:
        groups = cluster_groups(clusters)
        draws = [
            difference(
                np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            )
            for _ in range(resamples)
        ]
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(difference(np.arange(n_items))), float(low), float(high)


def selective_curve(results: list[dict], none: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A harness that acts when a question's top option isn't `none` and its probability is at
    least a threshold, at every threshold at once, from the highest down: the threshold, the share
    of all questions where it takes a wrong action (one the speaker didn't ask for, including
    acting when the answer is `none`), and the share of questions with a real answer where it
    takes the right one."""
    acting = sorted((r for r in results if r["top"] != none), key=lambda r: -r["top_probability"])
    p = np.array([r["top_probability"] for r in acting])
    right = np.array([r["top"] == r["answer"] for r in acting], bool)
    wrong_share = np.cumsum(~right) / len(results)
    right_share = np.cumsum(right) / max(sum(r["answer"] != none for r in results), 1)
    last = np.r_[p[1:] != p[:-1], True]  # acting at a threshold takes every option tied with it
    return p[last], wrong_share[last], right_share[last]


def threshold_for(results: list[dict], cap: float, none: str) -> float:
    """The lowest threshold that keeps wrong actions at or under `cap` on `results`, or infinity
    (never act) if even the most confident action breaks it. Wrong actions only grow as the
    threshold falls, so the thresholds that keep the cap are the highest ones."""
    p, wrong, _ = selective_curve(results, none)
    kept = np.flatnonzero(wrong <= cap)
    return float(p[kept[-1]]) if len(kept) and kept[0] == 0 else math.inf


def selective(results: list[dict], threshold: float, none: str) -> dict[str, float]:
    """Wrong and right actions, as in `selective_curve`, at one threshold."""
    acted = [r for r in results if r["top"] != none and r["top_probability"] >= threshold]
    real = sum(r["answer"] != none for r in results)
    return {
        "wrong_actions": sum(r["top"] != r["answer"] for r in acted) / len(results),
        "right_actions": sum(r["top"] == r["answer"] for r in acted) / max(real, 1),
    }


def right_at_cap(results: list[dict], cap: float, none: str) -> float:
    """Right actions at the best threshold for `results` themselves that keeps wrong actions at
    or under `cap`: compares models without choosing a threshold, so it's a best case."""
    _, wrong, right = selective_curve(results, none)
    kept = wrong <= cap
    return float(right[kept].max()) if kept.any() else 0.0
