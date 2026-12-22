"""Small-sample statistics, so a gate can tell a real regression from noise."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def wilson_interval(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a pass rate. Behaves well near 0, near 1 and for small n."""
    if total <= 0:
        return 0.0, 1.0
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(regressed: int, fixed: int) -> float:
    """Two-sided exact McNemar p-value for paired pass/fail results.

    Only cases whose outcome changed carry information. Under "no real change"
    a changed case is equally likely to have regressed or been fixed.
    """
    n = regressed + fixed
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(regressed, fixed) + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_mean_ci(diffs: Sequence[float], samples: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """95% percentile bootstrap interval for the mean of paired differences."""
    if len(diffs) < 2:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(samples))
    return means[int(0.025 * samples)], means[min(samples - 1, int(0.975 * samples))]


def cohens_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    """Agreement between two raters beyond chance. None when chance agreement is already total."""
    if len(a) != len(b):
        raise ValueError("both raters must label the same items")
    if not a:
        return None
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)
