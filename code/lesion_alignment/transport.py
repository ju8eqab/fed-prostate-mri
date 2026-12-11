from __future__ import annotations

import csv
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .analysis_set import StudyScores
from .discrimination import delong, operating_point
from .registry import Period, anonymous_code


@dataclass(frozen=True)
class ExternalReference:
    site: str
    lesion: str
    patient: str
    category: int
    significant: bool
    reference: str
    cohort: Period
    year: int

    @classmethod
    def from_row(cls, row: Mapping[str, str]) -> ExternalReference:
        from .registry import yes_no

        entry = cls(
            anonymous_code(row["site"]),
            anonymous_code(row["lesion"]),
            anonymous_code(row["patient"]),
            int(row["category"]),
            yes_no(row["significant"]),
            row["reference"],
            Period(row["cohort"]),
            int(row["year"]),
        )
        if entry.cohort not in (Period.TEMPORAL, Period.PUBLIC):
            raise ValueError("Transport reference requires an external cohort")
        if entry.category != 3 or entry.cohort == Period.TEMPORAL and entry.year != 2025:
            raise ValueError("External lesion fails the study accrual definition")
        if entry.reference not in {
            "targeted_pathology",
            "systematic_pathology",
            "verified_followup",
        }:
            raise ValueError("External endpoint requires an adjudicated reference")
        if entry.significant and entry.reference == "verified_followup":
            raise ValueError("Cancer grade requires pathology")
        return entry


def read_external_reference(path: Path) -> tuple[ExternalReference, ...]:
    with path.open(encoding="utf-8", newline="") as stream:
        return tuple(ExternalReference.from_row(row) for row in csv.DictReader(stream))


def transport_summary(
    scores: StudyScores, reference: Sequence[ExternalReference], model: str, cut: float
) -> dict[str, object]:
    if not reference or len({r.cohort for r in reference}) != 1:
        raise ValueError("Summarize one transport cohort at a time")
    cohort = reference[0].cohort
    expected = {(r.site, r.lesion): r for r in reference}
    if len(expected) != len(reference):
        raise ValueError("Repeated external reference")
    rows = scores.select(lambda r: r.period == cohort)
    observed = {(r.site, r.lesion) for r in rows.rows}
    if observed != set(expected):
        raise ValueError("External scores and the prespecified reference roster differ")
    for row in rows.rows:
        item = expected[row.site, row.lesion]
        if item.patient != row.patient or int(item.significant) != row.label:
            raise ValueError("External score joined to the wrong pathology or patient")
    y, p = rows.columns(model)
    cm = operating_point(y, p, cut)
    top = p >= np.quantile(p, 0.9)
    return {
        "endpoint": "significant cancer versus remaining external reference classes",
        "cohort": cohort.value,
        "composition": rows.composition(),
        "auc": delong(y, [p]).interval(0).as_dict(),
        "threshold": cut,
        "counts": asdict(cm),
        "top_decile_n": int(top.sum()),
        "top_decile_overprediction": float((p[top] - y[top]).mean()),
        "reference_sources": dict(Counter(r.reference for r in reference)),
    }


def site_spread(scores: StudyScores, model: str, local: str) -> dict[str, object]:
    if any(row.period != Period.DEVELOPMENT for row in scores.rows):
        raise ValueError("Site comparison requires development folds")
    values: dict[str, tuple[float, float]] = {}
    comparisons: dict[str, object] = {}
    for site, cohort in scores.grouped(lambda r: r.site).items():
        y, p = cohort.columns(model)
        _, other = cohort.columns(local)
        estimates = delong(y, [p, other])
        values[site] = (float(estimates.means[0]), float(estimates.means[1]))
        comparisons[site] = {
            "lesions": len(y),
            "federated": estimates.interval(0).as_dict(),
            "local": estimates.interval(1).as_dict(),
            "change": estimates.difference(0, 1).as_dict(),
        }
    if len(values) < 2:
        raise ValueError("A site range needs multiple hospitals")
    table = np.array(list(values.values()))
    spread = np.ptp(table, axis=0)
    return {
        "sites": comparisons,
        "federated_range": float(spread[0]),
        "local_range": float(spread[1]),
        "narrowing": float(spread[1] - spread[0]),
    }


def paired_noninferiority(
    scores: StudyScores, model: str, pooled: str, margin: float = 0.03
) -> dict[str, object]:
    if not 0 < margin < 1:
        raise ValueError("Equivalence margin must lie in the probability range")
    y, p = scores.columns(model)
    _, ceiling = scores.columns(pooled)
    difference = delong(y, [p, ceiling]).difference(0, 1)
    return {
        "definition": "federated minus pooled",
        "two_sided_95_interval": difference.as_dict(),
        "margin": margin,
        "noninferior": difference.low > -margin,
        "inside_both_margins": difference.low > -margin and difference.high < margin,
    }
