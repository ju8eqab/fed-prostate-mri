from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from .discrimination import Counts, auc, delong, wilson
from .registry import anonymous_code, yes_no


@dataclass(frozen=True)
class Reading:
    reader: str
    lesion: str
    arm: str
    cancer: bool
    suspicion: float
    biopsy: bool
    seconds: float
    order: int

    @classmethod
    def from_row(cls, row: dict[str, str]) -> Reading:
        result = cls(
            anonymous_code(row["reader"]),
            anonymous_code(row["lesion"]),
            anonymous_code(row["arm"]),
            yes_no(row["cancer"]),
            float(row["suspicion"]),
            yes_no(row["biopsy"]),
            float(row["seconds"]),
            int(row["order"]),
        )
        if (
            not np.isfinite(result.suspicion)
            or not np.isfinite(result.seconds)
            or result.seconds <= 0
            or result.order < 1
        ):
            raise ValueError("Invalid reading, timing or sequence position")
        return result


def fleiss_kappa(calls: ArrayLike) -> float:
    matrix = np.asarray(calls)
    if matrix.ndim != 2 or min(matrix.shape) < 2 or not np.isin(matrix, [0, 1]).all():
        raise ValueError("Agreement needs a binary lesion-by-reader matrix")
    readers = matrix.shape[1]
    votes = matrix.sum(axis=1)
    pairs = votes * (votes - 1) + (readers - votes) * (readers - votes - 1)
    observed = float(pairs.mean() / (readers * (readers - 1)))
    frequency = float(matrix.mean())
    expected = frequency**2 + (1 - frequency) ** 2
    if expected == 1:
        raise ValueError("Agreement undefined for constant calls")
    return (observed - expected) / (1 - expected)


class Crossover:
    def __init__(self, readings: Iterable[Reading]):
        self.cells: dict[tuple[str, str], dict[str, Reading]] = defaultdict(dict)
        truth: dict[str, bool] = {}
        orders: dict[tuple[str, str], set[int]] = defaultdict(set)
        for row in readings:
            key = (row.reader, row.arm)
            if row.lesion in self.cells[key] or row.order in orders[key]:
                raise ValueError("Duplicate reading or order in session")
            if truth.setdefault(row.lesion, row.cancer) != row.cancer:
                raise ValueError("Reader arms disagree on reference pathology")
            self.cells[key][row.lesion] = row
            orders[key].add(row.order)
        if not truth:
            raise ValueError("Empty crossover panel")
        self.lesions = tuple(sorted(truth))
        self.readers = tuple(sorted({r for r, _ in self.cells}))
        self.arms = tuple(sorted({a for _, a in self.cells}))
        for reader in self.readers:
            for arm in self.arms:
                if set(self.cells.get((reader, arm), {})) != set(truth):
                    raise ValueError("Incomplete reader crossover")
        self.labels = np.array([truth[x] for x in self.lesions], dtype=int)

    @classmethod
    def read(cls, path: Path) -> Crossover:
        with path.open(newline="", encoding="utf-8") as stream:
            return cls(Reading.from_row(r) for r in csv.DictReader(stream))

    def series(self, reader: str, arm: str) -> tuple[Reading, ...]:
        return tuple(self.cells[reader, arm][i] for i in self.lesions)

    def reader_change(self, before: str, after: str) -> list[dict[str, object]]:
        result = []
        for reader in self.readers:
            source, target = self.series(reader, before), self.series(reader, after)
            paired = delong(
                self.labels, [[r.suspicion for r in group] for group in (source, target)]
            )
            seconds_a = np.array([r.seconds for r in source])
            seconds_b = np.array([r.seconds for r in target])
            result.append(
                {
                    "reader": reader,
                    "unaided": paired.interval(0).as_dict(),
                    "aided": paired.interval(1).as_dict(),
                    "change": paired.difference(1, 0).as_dict(),
                    "median_seconds_before": float(np.median(seconds_a)),
                    "median_seconds_after": float(np.median(seconds_b)),
                    "median_paired_difference_seconds": float(np.median(seconds_b - seconds_a)),
                }
            )
        return result

    def arm(self, arm: str) -> dict[str, object]:
        rows = [self.series(reader, arm) for reader in self.readers]
        calls = np.array([[r.biopsy for r in group] for group in rows], dtype=int)
        aucs = [auc(self.labels, [r.suspicion for r in group]) for group in rows]
        readings = Counts.from_calls(np.tile(self.labels, len(rows)), calls.flatten())
        rates = {k: v.value if v else None for k, v in readings.measures().items()}
        return {
            "mean_reader_auc": float(np.mean(aucs)),
            "decision_rates": rates,
            "kappa": fleiss_kappa(calls.T),
            "readers": len(rows),
            "lesions": len(self.lesions),
            "median_seconds": float(np.median([r.seconds for group in rows for r in group])),
        }

    def overrides(self, arm: str, risks: dict[str, float], cut: float) -> dict[str, object]:
        if (
            set(risks) != set(self.lesions)
            or not 0 < cut < 1
            or any(not 0 <= v <= 1 for v in risks.values())
        ):
            raise ValueError("Locked risk records must match the reader panel")
        totals = []
        for reader in self.readers:
            rows = self.series(reader, arm)
            low = [r for r in rows if risks[r.lesion] < cut]
            override = [r for r in low if r.biopsy]
            proper = sum(int(r.cancer) for r in override)
            totals.append(
                {
                    "reader": reader,
                    "low": len(low),
                    "overrides": len(override),
                    "correct": proper,
                    "yield": wilson(proper, len(override)).as_dict() if override else None,
                }
            )
        return {"threshold": cut, "by_reader": totals}


def session_order(
    lesions: Sequence[str], readers: Sequence[str], seed: int
) -> dict[str, dict[str, list[str]]]:
    if (
        len(set(lesions)) != len(lesions)
        or len(set(readers)) != len(readers)
        or not lesions
        or not readers
    ):
        raise ValueError("Expected unique lesion and reader identifiers")
    random = np.random.default_rng(seed)
    return {
        r: {arm: random.permutation(lesions).tolist() for arm in ("unaided", "aided")}
        for r in readers
    }
