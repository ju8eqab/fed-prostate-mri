from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .calibration import assess_calibration, decision_curve, spearman
from .discrimination import Vector, crosstab_sweep, delong, roc_points, sensitivity_threshold
from .registry import Period, anonymous_code, optional_number, yes_no


@dataclass(frozen=True)
class Observation:
    lesion: str
    patient: str
    site: str
    period: Period
    fold: int | None
    label: int
    scores: Mapping[str, float]
    age: float | None
    gland_ml: float | None
    region: str
    prior_negative: bool | None
    adc: float | None
    grade: int | None
    inflammation_axis: float | None

    @classmethod
    def from_row(cls, row: Mapping[str, str], models: Sequence[str]) -> Observation:
        def optional(key: str) -> float | None:
            return optional_number(row.get(key, ""))

        scores = {}
        for model in models:
            value = optional("risk_" + model)
            if value is None or not 0 <= value <= 1:
                raise ValueError("Expected a probability for every compared model")
            scores[model] = value
        label = int(row["label"])
        grade = int(row["grade"]) if row.get("grade") else None
        if label not in (0, 1) or grade is not None and grade not in range(5):
            raise ValueError("Invalid pathology label or inflammation grade")
        period = Period(row["period"])
        fold = int(row["fold"]) if row.get("fold") else None
        if (period == Period.DEVELOPMENT) != (fold is not None):
            raise ValueError("Only out-of-fold development scores carry a fold")
        return cls(
            anonymous_code(row["lesion"]),
            anonymous_code(row["patient"]),
            anonymous_code(row["site"]),
            period,
            fold,
            label,
            scores,
            optional("age"),
            optional("gland_ml"),
            row.get("region", ""),
            yes_no(row["prior_negative"]) if row.get("prior_negative") else None,
            optional("adc"),
            grade,
            optional("inflammation_axis"),
        )


class StudyScores:
    def __init__(self, rows: Iterable[Observation], models: Sequence[str]):
        self.models = tuple(models)
        if not models or len(set(models)) != len(models):
            raise ValueError("Expected distinct model columns")
        self.rows = tuple(rows)
        if not self.rows or len({(r.site, r.lesion) for r in self.rows}) != len(self.rows):
            raise ValueError("Empty or repeated lesion-level analysis rows")
        if any(set(r.scores) != set(models) for r in self.rows):
            raise ValueError("Missing paired scores")
        assignments: dict[str, tuple[str, Period, int | None]] = {}
        for row in self.rows:
            assignment = (row.site, row.period, row.fold)
            if assignments.setdefault(row.patient, assignment) != assignment:
                raise ValueError("Patient leakage between evaluation partitions")

    @classmethod
    def read(cls, path: Path) -> StudyScores:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            models = [f[5:] for f in reader.fieldnames or [] if f.startswith("risk_")]
            return cls([Observation.from_row(r, models) for r in reader], models)

    def select(self, predicate: Callable[[Observation], bool]) -> StudyScores:
        return StudyScores((r for r in self.rows if predicate(r)), self.models)

    def columns(self, model: str) -> tuple[Vector, Vector]:
        return np.array([r.label for r in self.rows], dtype=float), np.array(
            [r.scores[model] for r in self.rows]
        )

    def composition(self) -> dict[str, object]:
        return {
            "lesions": len(self.rows),
            "patients": len({r.patient for r in self.rows}),
            "sites": dict(Counter(r.site for r in self.rows)),
            "cancers": sum(r.label for r in self.rows),
            "periods": dict(Counter(r.period.value for r in self.rows)),
        }

    def lock(self, model: str, targets: Sequence[float], folds: int = 5) -> tuple[float, ...]:
        if any(r.period != Period.DEVELOPMENT for r in self.rows) or {
            r.fold for r in self.rows
        } != set(range(folds)):
            raise ValueError("Threshold fitting requires complete development folds only")
        y, p = self.columns(model)
        return tuple(sensitivity_threshold(y, p, target) for target in targets)

    def discrimination(self) -> dict[str, object]:
        y, _ = self.columns(self.models[0])
        matrix = delong(y, [self.columns(m)[1] for m in self.models])
        estimates = {m: matrix.interval(i).as_dict() for i, m in enumerate(self.models)}
        differences = {m: matrix.difference(0, i).as_dict() for i, m in enumerate(self.models) if i}
        return {"auc": estimates, "paired_first_minus_comparator": differences}

    def operating(self, model: str, thresholds: Sequence[float]) -> list[dict[str, object]]:
        return crosstab_sweep(*self.columns(model), thresholds)

    def curves(self, model: str) -> list[dict[str, float | None]]:
        fpr, tpr, cuts = roc_points(*self.columns(model))
        return [
            {"fpr": float(f), "tpr": float(t), "threshold": float(c) if np.isfinite(c) else None}
            for f, t, c in zip(fpr, tpr, cuts, strict=True)
        ]

    def benefit(
        self, model: str, thresholds: Sequence[float], repeats: int = 2000
    ) -> list[dict[str, object]]:
        labels, risks = self.columns(model)
        return [
            asdict(row)
            for row in decision_curve(
                labels, risks, [r.site for r in self.rows], thresholds, repeats
            )
        ]

    def grouped(self, group: Callable[[Observation], str | None]) -> dict[str, StudyScores]:
        buckets: dict[str, list[Observation]] = defaultdict(list)
        for row in self.rows:
            name = group(row)
            if name is not None:
                buckets[name].append(row)
        return {name: StudyScores(rows, self.models) for name, rows in sorted(buckets.items())}

    def subgroups(self, model: str) -> dict[str, object]:
        groups = (
            self.grouped(
                lambda r: (
                    None
                    if r.age is None
                    else "age_under60" if r.age < 60 else "age60_69" if r.age < 70 else "age70_plus"
                )
            ),
            self.grouped(
                lambda r: (
                    None
                    if r.gland_ml is None
                    else (
                        "volume_under40"
                        if r.gland_ml < 40
                        else "volume40_60" if r.gland_ml <= 60 else "volume_over60"
                    )
                )
            ),
            self.grouped(lambda r: "region_" + r.region if r.region else None),
            self.grouped(
                lambda r: (
                    None
                    if r.prior_negative is None
                    else "prior_negative" if r.prior_negative else "naive"
                )
            ),
        )
        result: dict[str, object] = {}
        for grouping in groups:
            for name, cohort in grouping.items():
                labels, risks = cohort.columns(model)
                estimate = (
                    delong(labels, [risks]).interval(0)
                    if min(labels.sum(), len(labels) - labels.sum()) >= 2
                    else None
                )
                result[name] = {"n": len(labels), "auc": estimate.as_dict() if estimate else None}
        return result

    def adc_tertiles(self, first: str, second: str) -> list[dict[str, object]]:
        present = [r for r in self.rows if r.adc is not None]
        if len(present) < 3:
            raise ValueError("Too few measured ADC values")
        edges = np.quantile([r.adc for r in present], [1 / 3, 2 / 3])
        parts = StudyScores(present, self.models).grouped(
            lambda r: (
                str(int(np.searchsorted(edges, r.adc, side="left"))) if r.adc is not None else None
            )
        )
        result = []
        for index, cohort in parts.items():
            y, a = cohort.columns(first)
            _, b = cohort.columns(second)
            comparison = delong(y, [a, b])
            result.append(
                {
                    "tertile": int(index) + 1,
                    "lesions": len(y),
                    "auc_first": float(comparison.means[0]),
                    "auc_second": float(comparison.means[1]),
                    "gain": comparison.difference(0, 1).as_dict(),
                }
            )
        return result

    def inflammation(self) -> dict[str, object]:
        graded = [r for r in self.rows if r.grade is not None and r.inflammation_axis is not None]
        axes = np.asarray([r.inflammation_axis for r in graded], dtype=float)
        grades = np.asarray([r.grade for r in graded], dtype=float)
        return {
            "lesions": len(graded),
            "rho": spearman(axes, grades),
            "by_grade": [
                {
                    "grade": int(g),
                    "n": int((grades == g).sum()),
                    "median": float(np.median(axes[grades == g])),
                }
                for g in np.unique(grades)
            ],
        }

    def site_calibration(self, model: str) -> dict[str, object]:
        result: dict[str, object] = {}
        for name, cohort in self.grouped(lambda r: r.site).items():
            y, p = cohort.columns(model)
            try:
                result[name] = {"estimate": asdict(assess_calibration(y, p)), "reason": None}
            except ValueError as error:
                result[name] = {"estimate": None, "reason": str(error)}
        return result
