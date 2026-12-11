from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Curvature:
    loss: float
    gradient: Array
    hessian: Array
    count: int

    def __add__(self, other: Curvature) -> Curvature:
        if self.gradient.shape != other.gradient.shape:
            raise ValueError("Site design matrices use different columns")
        return Curvature(
            self.loss + other.loss,
            self.gradient + other.gradient,
            self.hessian + other.hessian,
            self.count + other.count,
        )


class BinomialSite:
    def __init__(self, design: Array, labels: Array):
        if design.ndim != 2 or labels.shape != (len(design),) or not len(labels):
            raise ValueError("Invalid design matrix or target dimensions")
        if not np.isfinite(design).all() or not np.isin(labels, (0, 1)).all():
            raise ValueError("Expected finite features and binary labels")
        self.design = design
        self.labels = labels
        self.width = design.shape[1]

    def derivatives(self, beta: Array) -> Curvature:
        eta = self.design @ beta
        probabilities = expit(eta)
        scale = probabilities * (1 - probabilities)
        loss = float((np.logaddexp(0.0, eta) - self.labels * eta).sum())
        gradient = self.design.T @ (probabilities - self.labels)
        hessian = self.design.T @ (scale[:, None] * self.design)
        return Curvature(loss, gradient, hessian, len(self.labels))

    def objective(self, beta: Array) -> float:
        eta = self.design @ beta
        return float((np.logaddexp(0.0, eta) - self.labels * eta).sum())


def fixed_design(features: Array, site: str, sites: Sequence[str]) -> Array:
    if site not in sites or not sites or len(set(sites)) != len(sites):
        raise ValueError("Fixed effects require a registered site and unique levels")
    if features.ndim != 2:
        raise ValueError("Expected one feature row per lesion")
    site_indicators = np.zeros((len(features), len(sites) - 1))
    if site != sites[0]:
        site_indicators[:, sites.index(site) - 1] = 1
    return np.column_stack((np.ones(len(features)), features, site_indicators))


@dataclass(frozen=True)
class Fit:
    beta: Array
    iterations: int
    converged: bool
    objective: float
    gradient_norm: float

    def probabilities(self, design: Array) -> Array:
        if design.ndim != 2 or design.shape[1] != len(self.beta) or not np.isfinite(design).all():
            raise ValueError("Evaluation design is incompatible with the fitted head")
        return np.asarray(expit(design @ self.beta), dtype=np.float64)


def pooled_curvature(sites: Sequence[BinomialSite], beta: Array, penalty: Array) -> Curvature:
    totals = sites[0].derivatives(beta)
    for site in sites[1:]:
        totals = totals + site.derivatives(beta)
    regular = penalty * beta
    return Curvature(
        totals.loss + 0.5 * float(regular @ beta),
        totals.gradient + regular,
        totals.hessian + np.diag(penalty),
        totals.count,
    )


def fit_logistic(
    sites: Sequence[BinomialSite], ridge: float, steps: int = 80, tol: float = 1e-8
) -> Fit:
    if not sites or ridge < 0 or steps < 1 or tol <= 0:
        raise ValueError("Invalid head training settings")
    width = sites[0].width
    if any(s.width != width for s in sites):
        raise ValueError("All sites must use a common feature schema")
    total = sum(len(s.labels) for s in sites)
    cases = sum(int(s.labels.sum()) for s in sites)
    if min(cases, total - cases) == 0:
        raise ValueError("Logistic fit requires both reference classes")
    penalty = np.full(width, ridge, dtype=np.float64)
    penalty[0] = 0.0

    def objective(beta: Array) -> float:
        return sum(s.objective(beta) for s in sites) + 0.5 * float((penalty * beta) @ beta)

    return newton_fit(width, steps, tol, lambda b: pooled_curvature(sites, b, penalty), objective)


def newton_fit(
    width: int,
    steps: int,
    tol: float,
    derivatives: Callable[[Array], Curvature],
    objective: Callable[[Array], float],
) -> Fit:
    beta = np.zeros(width)
    for turn in range(1, steps + 1):
        c = derivatives(beta)
        norm = float(np.linalg.norm(c.gradient, ord=np.inf))
        if norm <= tol * max(1, c.count):
            return Fit(beta, turn - 1, True, c.loss, norm)
        direction = np.linalg.lstsq(c.hessian, c.gradient, rcond=None)[0]
        rate = 1.0
        decrement = float(c.gradient @ direction)
        accepted = False
        while rate >= 2**-24:
            candidate = beta - rate * direction
            loss = objective(candidate)
            if loss <= c.loss - 1e-4 * rate * decrement + 1e-13:
                beta = candidate
                accepted = True
                break
            rate *= 0.5
        if not accepted:
            return Fit(beta, turn, False, c.loss, norm)
    final = derivatives(beta)
    norm = float(np.max(np.abs(final.gradient)))
    return Fit(beta, steps, norm <= tol * final.count, final.loss, norm)


class SiteHead:
    def __init__(self, sites: Sequence[str], width: int, fit: Fit):
        self.sites = tuple(sites)
        self.width = width
        self.fit = fit
        if len(fit.beta) != width + len(sites):
            raise ValueError("Invalid site-adjusted coefficient count")

    @classmethod
    def train(
        cls, partitions: dict[str, tuple[Array, Array]], ridge: float, steps: int
    ) -> SiteHead:
        levels = tuple(sorted(partitions))
        if not levels:
            raise ValueError("No head training data")
        batches = []
        for site in levels:
            features, labels = partitions[site]
            batches.append(BinomialSite(fixed_design(features, site, levels), labels))
        fit = fit_logistic(batches, ridge, steps)
        if not fit.converged:
            raise RuntimeError("Head fit did not converge")
        return cls(levels, partitions[levels[0]][0].shape[1], fit)

    def heldout_probabilities(self, features: Array, site: str) -> Array:
        return self.fit.probabilities(fixed_design(features, site, self.sites))
