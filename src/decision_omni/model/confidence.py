"""Jev's published confidence formulas (docs.typesafe.ai/confidence).

These summarise how concentrated a distribution is. They are not learned estimates of
whether the answer is correct.
"""

from collections.abc import Sequence


def choice_confidence(p: Sequence[float]) -> float:
    """0 for a uniform distribution, 1 when one option has all the mass."""
    n = len(p)
    return (max(p) - 1 / n) / (1 - 1 / n)


def score_confidence(p: Sequence[float]) -> float:
    """1 when one level has all the mass, falling as mass spreads away from the top level.

    Spread is measured as the expected distance from the most likely level `m`, relative to
    the expected distance from the middle under a uniform distribution.
    """
    n = len(p)
    m = max(range(n), key=lambda i: p[i])
    spread = sum(p_i * abs(i - m) for i, p_i in enumerate(p))
    uniform_spread = sum(abs(i - (n - 1) / 2) for i in range(n)) / n
    return max(0.0, 1 - spread / uniform_spread)
