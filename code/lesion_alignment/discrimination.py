from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]


def vector(values: ArrayLike) -> Vector:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError("Expected a nonempty finite vector")
    return result


def aligned(
    labels: ArrayLike, scores: ArrayLike, probability: bool = False
) -> tuple[Vector, Vector]:
    y, p = vector(labels), vector(scores)
    if y.shape != p.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("Scores require aligned binary reference classes")
    if probability and (np.any(p < 0) or np.any(p > 1)):
        raise ValueError("Risks must lie in the unit interval")
    return y, p


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def quantile_z(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError("Confidence level must lie between zero and one")
    return NormalDist().inv_cdf((1 + confidence) / 2)


def normal_interval(
    value: float,
    variance: float,
    confidence: float = 0.95,
    bounds: tuple[float, float] | None = None,
) -> Estimate:
    if not math.isfinite(variance) or variance < -1e-12:
        raise ValueError("Invalid variance")
    width = quantile_z(confidence) * math.sqrt(max(0, variance))
    low, high = value - width, value + width
    if bounds is not None:
        low, high = max(bounds[0], low), min(bounds[1], high)
    return Estimate(value, low, high)


def wilson(successes: int, total: int, confidence: float = 0.95) -> Estimate:
    if (
        type(total) is not int
        or type(successes) is not int
        or not 0 <= successes <= total
        or not total
    ):
        raise ValueError("Invalid binomial count")
    z = quantile_z(confidence)
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    width = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denom
    return Estimate(p, max(0, center - width), min(1, center + width))


def placements(labels: ArrayLike, scores: ArrayLike) -> tuple[Vector, Vector]:
    y, s = aligned(labels, scores)
    cancer = s[y == 1]
    benign = s[y == 0]
    if not len(cancer) or not len(benign):
        raise ValueError("AUC requires both classes")
    reference = np.sort(benign)
    left = np.searchsorted(reference, cancer, side="left")
    right = np.searchsorted(reference, cancer, side="right")
    positive = (left + right) / (2 * len(benign))
    reference = np.sort(cancer)
    left = np.searchsorted(reference, benign, side="left")
    right = np.searchsorted(reference, benign, side="right")
    negative = 1 - (left + right) / (2 * len(cancer))
    return positive, negative


def auc(labels: ArrayLike, scores: ArrayLike) -> float:
    return float(placements(labels, scores)[0].mean())


@dataclass(frozen=True)
class PairedAUC:
    means: Vector
    covariance: NDArray[np.float64]

    def interval(self, index: int, confidence: float = 0.95) -> Estimate:
        return normal_interval(
            float(self.means[index]), float(self.covariance[index, index]), confidence, (0, 1)
        )

    def difference(self, first: int, second: int, confidence: float = 0.95) -> Estimate:
        contrast = np.zeros(len(self.means))
        contrast[first] += 1
        contrast[second] -= 1
        mean = float(contrast @ self.means)
        variance = float(contrast @ self.covariance @ contrast)
        return normal_interval(mean, variance, confidence, (-1, 1))


def delong(labels: ArrayLike, predictions: Sequence[ArrayLike]) -> PairedAUC:
    if not predictions:
        raise ValueError("No score columns")
    groups = [placements(labels, score) for score in predictions]
    positive = np.stack([p for p, _ in groups])
    negative = np.stack([n for _, n in groups])
    if min(positive.shape[1], negative.shape[1]) < 2:
        raise ValueError("DeLong variance requires two lesions of each class")
    cov_pos = np.atleast_2d(np.cov(positive, ddof=1))
    cov_neg = np.atleast_2d(np.cov(negative, ddof=1))
    return PairedAUC(
        positive.mean(axis=1), cov_pos / positive.shape[1] + cov_neg / negative.shape[1]
    )


def roc_points(labels: ArrayLike, scores: ArrayLike) -> tuple[Vector, Vector, Vector]:
    y, p = aligned(labels, scores)
    cases = int(y.sum())
    controls = len(y) - cases
    if min(cases, controls) == 0:
        raise ValueError("ROC requires both classes")
    order = np.argsort(-p, kind="stable")
    ordered = p[order]
    endpoints = np.r_[np.flatnonzero(np.diff(ordered)), len(ordered) - 1]
    positives = y[order].cumsum()[endpoints]
    negatives = endpoints + 1 - positives
    return (
        np.r_[0, negatives / controls],
        np.r_[0, positives / cases],
        np.r_[np.inf, ordered[endpoints]],
    )


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    tn: int
    fn: int

    @classmethod
    def from_calls(cls, labels: ArrayLike, calls: ArrayLike) -> Counts:
        y, c = aligned(labels, calls)
        if not np.isin(c, (0, 1)).all():
            raise ValueError("Expected binary calls")
        return cls(
            int(((y == 1) & (c == 1)).sum()),
            int(((y == 0) & (c == 1)).sum()),
            int(((y == 0) & (c == 0)).sum()),
            int(((y == 1) & (c == 0)).sum()),
        )

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def measures(self) -> dict[str, Estimate | None]:
        values = {
            "sensitivity": (self.tp, self.tp + self.fn),
            "specificity": (self.tn, self.tn + self.fp),
            "ppv": (self.tp, self.tp + self.fp),
            "npv": (self.tn, self.tn + self.fn),
            "biopsy_fraction": (self.tp + self.fp, self.total),
            "miss_fraction_of_cancers": (self.fn, self.tp + self.fn),
        }
        return {k: wilson(x, n) if n else None for k, (x, n) in values.items()}

    def per_thousand(self) -> dict[str, float]:
        if not self.total:
            raise ValueError("Empty decision cohort")
        scale = 1000 / self.total
        return {
            "biopsied": (self.tp + self.fp) * scale,
            "procedures_avoided": (self.tn + self.fn) * scale,
            "cancers_deferred": self.fn * scale,
        }


def operating_point(labels: ArrayLike, risks: ArrayLike, threshold: float) -> Counts:
    y, p = aligned(labels, risks, True)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold outside the probability range")
    return Counts.from_calls(y, p >= threshold)


def sensitivity_threshold(labels: ArrayLike, risks: ArrayLike, target: float) -> float:
    y, p = aligned(labels, risks, True)
    if not 0 < target <= 1:
        raise ValueError("Invalid sensitivity target")
    cancer = np.sort(p[y == 1])[::-1]
    if not len(cancer):
        raise ValueError("Threshold lock requires development cancers")
    index = math.ceil(target * len(cancer)) - 1
    return float(cancer[index])


def crosstab_sweep(
    labels: ArrayLike, risks: ArrayLike, thresholds: Iterable[float]
) -> list[dict[str, object]]:
    result = []
    for cutoff in thresholds:
        counts = operating_point(labels, risks, cutoff)
        result.append(
            {
                "threshold": cutoff,
                "counts": asdict(counts),
                "rates": {
                    k: asdict(v) if v is not None else None for k, v in counts.measures().items()
                },
            }
        )
    return result
