from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .discrimination import delong
from .head import SiteHead
from .registry import Histology, Lesion, SiteRegister, optional_number, relative_file
from .window import distribution

CLINICAL = ("density", "gland_ml", "age", "prior_negative")


@dataclass(frozen=True)
class Measurements:
    lesion: str
    values: Mapping[str, float | None]

    @classmethod
    def read_site(cls, root: Path) -> dict[str, Measurements]:
        result = {}
        with relative_file(root, "measurements.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if "lesion" not in (reader.fieldnames or []):
                raise ValueError("Clinical measurements must be linked by lesion")
            for row in reader:
                key = row.pop("lesion")
                if key in result:
                    raise ValueError("Duplicate lesion measurements")
                values = {name: optional_number(value) for name, value in row.items()}
                result[key] = cls(key, values)
        return result

    def complete(self, columns: Sequence[str]) -> list[float] | None:
        vector = [self.values.get(column) for column in columns]
        if any(value is None for value in vector):
            return None
        return [v for v in vector if v is not None]


def describe_register(
    register: SiteRegister, measurements: Mapping[str, Measurements]
) -> dict[str, object]:
    eligible = [r for r in register.records if r.exclusion() is None]
    if not eligible:
        raise ValueError("No eligible development lesions")
    by_class = Counter(r.histology.value for r in eligible)
    fields = sorted({c for record in measurements.values() for c in record.values})
    descriptions = {}
    for field in fields:
        groups: dict[int, list[float]] = {0: [], 1: []}
        complete = 0
        for row in eligible:
            entry = measurements.get(row.lesion)
            value = entry.values.get(field) if entry else None
            if value is not None:
                complete += 1
                if row.target is not None:
                    groups[row.target].append(value)
        benign, cancer = groups[0], groups[1]
        standardized = None
        if min(len(benign), len(cancer)) >= 2:
            pooled = np.sqrt((np.var(benign, ddof=1) + np.var(cancer, ddof=1)) / 2)
            if pooled > 0:
                standardized = float((np.mean(cancer) - np.mean(benign)) / pooled)
        descriptions[field] = {
            "present": complete,
            "denominator": len(eligible),
            "inflammation": distribution(benign),
            "cancer": distribution(cancer),
            "standardized_difference": standardized,
        }
    return {
        "patients": len({r.patient for r in eligible}),
        "lesions": len(eligible),
        "class_counts": dict(by_class),
        "primary": sum(r.target is not None for r in eligible),
        "measurements": descriptions,
    }


def clinical_matrix(
    records: Sequence[Lesion], measurements: Mapping[str, Measurements], columns: Sequence[str]
) -> tuple[list[Lesion], np.ndarray, np.ndarray]:
    subset: list[Lesion] = []
    values: list[list[float]] = []
    for row in records:
        measure = measurements.get(row.lesion)
        if row.target is not None and measure is not None:
            sample = measure.complete(columns)
            if sample is not None:
                subset.append(row)
                values.append(sample)
    if not values:
        raise ValueError("Clinical comparator has no complete primary cases")
    return subset, np.asarray(values), np.array([r.target for r in subset], dtype=float)


def clinical_fold(
    registers: Sequence[SiteRegister], holdout: int, ridge: float, steps: int
) -> list[dict[str, object]]:
    partitions = {}
    panels = {}
    for register in registers:
        measures = Measurements.read_site(register.root)
        _, x, y = clinical_matrix(register.partition(holdout, True, True), measures, CLINICAL)
        partitions[register.site] = (x, y)
        panels[register.site] = clinical_matrix(
            register.partition(holdout, False, True), measures, CLINICAL
        )
    head = SiteHead.train(partitions, ridge, steps)
    predictions: list[dict[str, object]] = []
    for site, (rows, features, _) in panels.items():
        risks = head.heldout_probabilities(features, site)
        predictions.extend(
            {
                "lesion": r.lesion,
                "patient": r.patient,
                "site": site,
                "period": r.period.value,
                "fold": holdout,
                "label": r.target,
                "risk_clinical": float(p),
            }
            for r, p in zip(rows, risks, strict=True)
        )
    return predictions


def failure_distribution(
    labels: Sequence[int], risks: Sequence[float], causes: Sequence[str | None], threshold: float
) -> dict[str, object]:
    if not len(labels) == len(risks) == len(causes) or not labels:
        raise ValueError("Failure review columns must refer to the same lesions")
    allowed = {
        "haemorrhage",
        "small_lesion",
        "anterior_granuloma",
        "diffuse_inflammation",
        "motion",
        "unlocalized_report",
        "other",
    }
    bins: Counter[str] = Counter()
    total = 0
    for label, score, cause in zip(labels, risks, causes, strict=True):
        if label not in (0, 1) or not 0 <= score <= 1:
            raise ValueError("Invalid failure review entry")
        failed = bool(label) != (score >= threshold)
        if cause and (cause not in allowed or not failed):
            raise ValueError("Cause must belong to an observed error")
        if failed:
            total += 1
            bins[cause or "unadjudicated"] += 1
    return {
        "errors": total,
        "classifications": {k: {"count": n, "share": n / total} for k, n in bins.items()},
    }


def acquisition_comparison(
    labels: Sequence[int], reference: Sequence[float], conditions: Mapping[str, Sequence[float]]
) -> list[dict[str, object]]:
    if not conditions:
        raise ValueError("Expected precomputed matched condition scores")
    result = []
    for condition, scores in conditions.items():
        pair = delong(labels, [scores, reference])
        result.append(
            {
                "condition": condition,
                "auc": pair.interval(0).as_dict(),
                "change": pair.difference(0, 1).as_dict(),
                "lesions": len(labels),
            }
        )
    return result


def reference_agreement(
    first: Sequence[str], second: Sequence[str], consensus: Sequence[str]
) -> dict[str, object]:
    allowed = {h.value for h in Histology if h not in {Histology.UNKNOWN, Histology.FOLLOWUP}}
    if not first or not len(first) == len(second) == len(consensus):
        raise ValueError("Pathology readings must form complete triples")
    conflicts = 0
    classes: Counter[str] = Counter()
    for a, b, final in zip(first, second, consensus, strict=True):
        if {a, b, final} - allowed:
            raise ValueError("Invalid biopsy class")
        if a == b and final != a:
            raise ValueError("Consensus changed a concordant reference")
        conflicts += int(a != b)
        classes[final] += 1
    return {
        "cases": len(first),
        "disagreements": conflicts,
        "disagreement_rate": conflicts / len(first),
        "final_classes": dict(classes),
    }
