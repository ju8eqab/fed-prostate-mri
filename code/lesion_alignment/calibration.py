from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata

from .discrimination import Estimate, aligned, vector
from .head import BinomialSite, fit_logistic


@dataclass(frozen=True)
class ReliabilityBin:
    count: int
    predicted: float
    observed: float
    minimum: float
    maximum: float


def reliability(labels: ArrayLike, risks: ArrayLike, bins: int = 10) -> tuple[ReliabilityBin, ...]:
    y, p = aligned(labels, risks, True)
    if bins < 1:
        raise ValueError("Invalid number of calibration groups")
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]))
    membership = np.searchsorted(edges, p, side="left")
    rows = []
    for index in np.unique(membership):
        select = membership == index
        scores = p[select]
        rows.append(
            ReliabilityBin(
                len(scores),
                float(scores.mean()),
                float(y[select].mean()),
                float(scores.min()),
                float(scores.max()),
            )
        )
    return tuple(rows)


@dataclass(frozen=True)
class Calibration:
    slope: float
    intercept: float
    calibration_in_large: float
    expected_error: float
    brier: float
    bins: tuple[ReliabilityBin, ...]


def assess_calibration(labels: ArrayLike, risks: ArrayLike, bins: int = 10) -> Calibration:
    y, p = aligned(labels, risks, True)
    covariate = logit(np.clip(p, 1e-8, 1 - 1e-8))
    if np.ptp(covariate) < 1e-12:
        raise ValueError("Calibration slope unidentified for constant risks")
    if min(y.sum(), len(y) - y.sum()) == 0:
        raise ValueError("Calibration requires both classes")
    if min(covariate[y == 1]) >= max(covariate[y == 0]) or max(covariate[y == 1]) <= min(
        covariate[y == 0]
    ):
        raise ValueError("Calibration slope unidentified under separation")
    site = BinomialSite(np.column_stack((np.ones(len(y)), covariate)), y)
    fit = fit_logistic([site], ridge=0.0)
    if not fit.converged:
        raise ValueError("Calibration fit did not converge")

    def offset_equation(offset: float) -> float:
        return float(expit(covariate + offset).sum() - y.sum())

    offset = float(brentq(offset_equation, -100, 100))
    rows = reliability(y, p, bins)
    ece = sum(row.count * abs(row.predicted - row.observed) for row in rows) / len(y)
    return Calibration(
        float(fit.beta[1]), float(fit.beta[0]), offset, ece, float(np.mean((y - p) ** 2)), rows
    )


def spearman(values: ArrayLike, grades: ArrayLike) -> float:
    x, y = vector(values), vector(grades)
    if len(x) != len(y) or min(np.ptp(x), np.ptp(y)) == 0:
        raise ValueError("Rank correlation requires paired varying observations")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


class StratifiedBootstrap:
    def __init__(self, groups: Sequence[str], repeats: int = 2000, seed: int = 37):
        if not groups or repeats < 2:
            raise ValueError("Bootstrap requires observations and repeated draws")
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, group in enumerate(groups):
            buckets[group].append(i)
        self.strata = tuple(np.asarray(v, dtype=np.int64) for v in buckets.values())
        self.size = len(groups)
        self.repeats = repeats
        self.seed = seed

    def draws(self) -> Iterator[NDArray[np.int64]]:
        generator = np.random.default_rng(self.seed)
        for _ in range(self.repeats):
            yield np.concatenate(
                [generator.choice(rows, len(rows), replace=True) for rows in self.strata]
            )

    def interval(
        self, statistic: Callable[[NDArray[np.int64]], float], confidence: float = 0.95
    ) -> Estimate:
        if not 0 < confidence < 1:
            raise ValueError("Invalid bootstrap interval probability")
        actual = statistic(np.arange(self.size, dtype=np.int64))
        samples = np.fromiter((statistic(index) for index in self.draws()), dtype=np.float64)
        if not np.isfinite(actual) or not np.isfinite(samples).all():
            raise ValueError("Undefined bootstrap statistic")
        tails = (1 - confidence) / 2
        low, high = np.quantile(samples, [tails, 1 - tails])
        return Estimate(actual, float(low), float(high))


@dataclass(frozen=True)
class Benefit:
    threshold: float
    model: Estimate
    biopsy_all: float
    biopsy_none: float


def decision_curve(
    labels: ArrayLike,
    risks: ArrayLike,
    groups: Sequence[str],
    thresholds: Sequence[float],
    repeats: int = 2000,
    seed: int = 37,
) -> list[Benefit]:
    y, p = aligned(labels, risks, True)
    if len(groups) != len(y) or not thresholds or any(not 0 < t < 1 for t in thresholds):
        raise ValueError("Decision curve requires valid thresholds and aligned hospitals")
    bootstrap = StratifiedBootstrap(groups, repeats, seed)
    result = []
    prevalence = float(y.mean())
    for threshold in thresholds:
        odds = threshold / (1 - threshold)
        outcomes = (p >= threshold) * (y - (1 - y) * odds)

        def mean_outcome(indices: NDArray[np.int64]) -> float:
            return float(outcomes[indices].mean())

        interval = bootstrap.interval(mean_outcome)
        result.append(Benefit(threshold, interval, prevalence - (1 - prevalence) * odds, 0.0))
    return result


def case_mix_bound(counts: Sequence[tuple[int, int]], lipschitz: float, convexity: float) -> float:
    if not counts or lipschitz < 0 or convexity <= 0:
        raise ValueError("Invalid conditional head bound")
    sizes = np.asarray([a + b for a, b in counts])
    if np.any(sizes <= 0) or any(min(pair) < 0 for pair in counts):
        raise ValueError("Hospital requires a nonempty class distribution")
    weights = sizes / sizes.sum()
    prevalence = np.asarray([a for a, _ in counts]) / sizes
    pooled = float(weights @ prevalence)
    variation = float(weights @ np.abs(prevalence - pooled))
    return 2 * lipschitz**2 / convexity * variation**2


def prevalence_shift(first: float, second: float, slope: float) -> float:
    if not 0 < first < 1 or not 0 < second < 1 or slope <= 0:
        raise ValueError("Undefined log-odds shift")
    return abs(math.log(second / (1 - second)) - math.log(first / (1 - first))) / slope


def unscored_expression(
    missing_fraction: float, rate_difference: float, scored_prevalence: float
) -> float:
    if (
        not 0 <= missing_fraction <= 1
        or not -1 <= rate_difference <= 1
        or not 0 < scored_prevalence < 1
    ):
        raise ValueError("Invalid inputs to the Appendix A.6 expression")
    return missing_fraction * abs(rate_difference) / (scored_prevalence * (1 - scored_prevalence))
