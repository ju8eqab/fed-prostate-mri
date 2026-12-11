from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from .calibration import StratifiedBootstrap
from .discrimination import wilson
from .registry import anonymous_code, optional_number, yes_no
from .window import distribution


@dataclass(frozen=True)
class Pathway:
    lesion: str
    patient: str
    site: str
    period: str
    biopsied: bool
    cancer: bool
    change: str
    decision_days: float
    complications: bool
    readmitted: bool
    organ_confined: bool | None
    attributed_deferral: bool
    score_opened: bool | None
    minutes_to_signature: float | None
    days_to_biopsy: float | None

    @classmethod
    def from_row(cls, row: dict[str, str]) -> Pathway:
        obj = cls(
            anonymous_code(row["lesion"]),
            anonymous_code(row["patient"]),
            anonymous_code(row["site"]),
            row["period"],
            yes_no(row["biopsied"]),
            yes_no(row["cancer"]),
            row["change"],
            float(row["decision_days"]),
            yes_no(row["complications"]),
            yes_no(row["readmitted"]),
            yes_no(row["organ_confined"]) if row.get("organ_confined") else None,
            yes_no(row["attributed_deferral"]),
            yes_no(row["score_opened"]) if row.get("score_opened") else None,
            optional_number(row.get("minutes_to_signature", "")),
            optional_number(row.get("days_to_biopsy", "")),
        )
        if obj.period not in {"pilot", "comparator"}:
            raise ValueError("Unrecognized 17-week period")
        if obj.change not in {"none", "deferred", "expedited", "saturation"}:
            raise ValueError("Unrecognized decision change")
        if obj.period == "comparator" and (obj.change != "none" or obj.score_opened is not None):
            raise ValueError("Comparator cannot have score-related interventions")
        if not np.isfinite(obj.decision_days) or obj.decision_days < 0:
            raise ValueError("Invalid management interval")
        if obj.attributed_deferral and obj.change != "deferred":
            raise ValueError("Deferral harm lacks a deferral decision")
        return obj


class PilotComparison:
    def __init__(self, rows: Iterable[Pathway]):
        records = tuple(rows)
        if len({(r.period, r.site, r.lesion) for r in records}) != len(records):
            raise ValueError("Duplicate pathway observation")
        self.pilot = tuple(r for r in records if r.period == "pilot")
        self.before = tuple(r for r in records if r.period == "comparator")
        sites = {r.site for r in self.pilot}
        if not sites or sites != {r.site for r in self.before}:
            raise ValueError("Both windows must include the same hospitals")

    @classmethod
    def read(cls, path: Path) -> PilotComparison:
        with path.open(encoding="utf-8", newline="") as stream:
            return cls(Pathway.from_row(row) for row in csv.DictReader(stream))

    @staticmethod
    def period_summary(rows: Sequence[Pathway]) -> dict[str, object]:
        biopsied = [r for r in rows if r.biopsied]
        deferred = [r for r in rows if r.change == "deferred" and r.cancer]
        return {
            "lesions": len(rows),
            "patients": len({r.patient for r in rows}),
            "biopsy_rate": wilson(len(biopsied), len(rows)).as_dict(),
            "biopsy_yield": (
                wilson(sum(r.cancer for r in biopsied), len(biopsied)).as_dict()
                if biopsied
                else None
            ),
            "cancer_any_pathway": sum(r.cancer for r in rows),
            "decision_days": distribution([r.decision_days for r in rows]),
            "changes": dict(Counter(r.change for r in rows)),
            "complications": sum(r.complications for r in rows),
            "cancers_deferred": len(deferred),
            "confined_at_diagnosis": sum(r.organ_confined is True for r in deferred),
            "deferral_readmissions": sum(r.attributed_deferral and r.readmitted for r in rows),
        }

    def paired_windows(self, repeats: int = 2000, seed: int = 37) -> dict[str, object]:
        rows = (*self.pilot, *self.before)
        pilot = np.array([r.period == "pilot" for r in rows])
        biopsy = np.array([r.biopsied for r in rows], dtype=float)
        days = np.array([r.decision_days for r in rows])
        bootstrap = StratifiedBootstrap([r.site + "." + r.period for r in rows], repeats, seed)

        def different_rate(index: NDArray[np.int64]) -> float:
            group = pilot[index]
            return float(biopsy[index[group]].mean() - biopsy[index[~group]].mean())

        def different_delay(index: NDArray[np.int64]) -> float:
            group = pilot[index]
            return float(np.median(days[index[group]]) - np.median(days[index[~group]]))

        return {
            "pilot": self.period_summary(self.pilot),
            "comparator": self.period_summary(self.before),
            "biopsy_rate_difference": bootstrap.interval(different_rate).as_dict(),
            "median_decision_days_difference": bootstrap.interval(different_delay).as_dict(),
        }

    def workflow(self) -> dict[str, object]:
        observed = [r for r in self.pilot if r.score_opened is not None]
        opened = [r for r in observed if r.score_opened]
        times = [r.minutes_to_signature for r in opened if r.minutes_to_signature is not None]
        return {
            "opening_observed": len(observed),
            "opened": len(opened),
            "opening_rate": wilson(len(opened), len(observed)).as_dict() if observed else None,
            "opened_within_five_minutes": (
                wilson(sum(0 <= t <= 5 for t in times), len(times)).as_dict() if times else None
            ),
            "minutes_to_signature": distribution(times),
            "decision_to_biopsy_days": distribution(
                [r.days_to_biopsy for r in self.pilot if r.days_to_biopsy is not None]
            ),
        }


@dataclass(frozen=True)
class CostSchedule:
    procedure: float
    pathology: float
    admission: float
    admission_probability: float
    fixed_overhead: float
    variable_per_lesion: float

    def compare(
        self, before_rate: float, pilot_rate: float, volume: int
    ) -> dict[str, float | None]:
        costs = (
            self.procedure,
            self.pathology,
            self.admission,
            self.fixed_overhead,
            self.variable_per_lesion,
        )
        if not all(np.isfinite(v) and v >= 0 for v in costs):
            raise ValueError("Costs must be finite and nonnegative")
        if (
            min(before_rate, pilot_rate, self.admission_probability) < 0
            or max(before_rate, pilot_rate, self.admission_probability) > 1
            or volume < 1
        ):
            raise ValueError("Invalid procedure rates or volume")
        avoided_rate = before_rate - pilot_rate
        unit = self.procedure + self.pathology + self.admission * self.admission_probability
        savings_per_lesion = avoided_rate * unit - self.variable_per_lesion
        avoided = avoided_rate * volume
        overhead = self.fixed_overhead + volume * self.variable_per_lesion
        return {
            "avoided_procedures": avoided,
            "expected_admissions_avoided": avoided * self.admission_probability,
            "gross_saving": avoided * unit,
            "net_saving": avoided * unit - overhead,
            "cost_per_avoided_procedure": overhead / avoided if avoided > 0 else None,
            "break_even_lesions": (
                float(np.ceil(self.fixed_overhead / savings_per_lesion))
                if savings_per_lesion > 0
                else None
            ),
        }
