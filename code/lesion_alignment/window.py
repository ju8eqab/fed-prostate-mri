from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .calibration import assess_calibration
from .discrimination import delong, operating_point, wilson
from .head import BinomialSite, fit_logistic, fixed_design
from .registry import anonymous_code, optional_number, yes_no


@dataclass(frozen=True)
class WindowCase:
    lesion: str
    patient: str
    site: str
    month: int
    risk: float | None
    missing: str
    cancer: bool | None
    seconds: float | None
    biopsy_days: float | None
    grade_group: int | None
    diagnosis_days: float | None
    metastatic: bool | None
    age: float | None
    density: float | None

    @classmethod
    def from_row(cls, row: dict[str, str]) -> WindowCase:
        def flag(k: str) -> bool | None:
            return yes_no(row[k]) if row.get(k) else None

        def number(k: str) -> float | None:
            return optional_number(row.get(k, ""))

        item = cls(
            anonymous_code(row["lesion"]),
            anonymous_code(row["patient"]),
            anonymous_code(row["site"]),
            int(row["month"]),
            number("risk"),
            row.get("missing", ""),
            flag("cancer"),
            number("seconds"),
            number("biopsy_days"),
            int(row["grade_group"]) if row.get("grade_group") else None,
            number("diagnosis_days"),
            flag("metastatic"),
            number("age"),
            number("density"),
        )
        if item.month not in range(1, 8):
            raise ValueError("Expected the seven-month silent window")
        if (item.risk is None) != bool(item.missing):
            raise ValueError("A missing score must carry its reason")
        if item.risk is not None and not 0 <= item.risk <= 1:
            raise ValueError("Invalid recorded probability")
        if any(
            n is not None and n < 0
            for n in (item.seconds, item.biopsy_days, item.diagnosis_days, item.density)
        ):
            raise ValueError("Invalid clinical timing or density")
        if item.grade_group is not None and item.grade_group not in range(1, 6):
            raise ValueError("Invalid grade group")
        return item


def distribution(numbers: Sequence[float]) -> dict[str, float] | None:
    if not numbers:
        return None
    data = np.asarray(numbers, dtype=np.float64)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite measurement")
    q25, median, q75, q95 = np.quantile(data, [0.25, 0.5, 0.75, 0.95])
    return {
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
        "q95": float(q95),
        "maximum": float(data.max()),
    }


@dataclass(frozen=True)
class Month:
    site: str
    month: int
    eligible: int
    scored: int
    flagged: int
    verified: int
    cancers: int
    latency: dict[str, float] | None
    slope: float | None

    @property
    def burden(self) -> float | None:
        return 100 * self.flagged / self.scored if self.scored else None

    @property
    def coverage(self) -> float:
        return self.scored / self.eligible


class SilentWindow:
    def __init__(self, rows: Iterable[WindowCase]):
        self.rows = tuple(rows)
        if not self.rows or len({(r.site, r.lesion) for r in self.rows}) != len(self.rows):
            raise ValueError("Silent window requires distinct eligible lesions")

    @classmethod
    def read(cls, path: Path) -> SilentWindow:
        with path.open(newline="", encoding="utf-8") as stream:
            return cls(WindowCase.from_row(row) for row in csv.DictReader(stream))

    @property
    def observed(self) -> tuple[WindowCase, ...]:
        return tuple(r for r in self.rows if r.risk is not None and r.cancer is not None)

    def summary(self, cut: float) -> dict[str, object]:
        scored = [r for r in self.rows if r.risk is not None]
        observed = self.observed
        y = [bool(r.cancer) for r in observed]
        p = [r.risk for r in observed if r.risk is not None]
        cases = sum(bool(label) for label in y)
        d = delong(y, [p]).interval(0) if min(cases, len(y) - cases) >= 2 else None
        cm = operating_point(y, p, cut) if y else None
        return {
            "eligible": len(self.rows),
            "patients": len({r.patient for r in self.rows}),
            "scored": len(scored),
            "verified_scored": len(observed),
            "coverage": wilson(len(scored), len(self.rows)).as_dict(),
            "unscored_by_reason": dict(Counter(r.missing for r in self.rows if r.risk is None)),
            "threshold": cut,
            "operating_counts": asdict(cm) if cm else None,
            "auc": asdict(d) if d else None,
            "latency_seconds": distribution([r.seconds for r in scored if r.seconds is not None]),
        }

    def by_month(self, cut: float) -> list[Month]:
        partitions: dict[tuple[str, int], list[WindowCase]] = defaultdict(list)
        for row in self.rows:
            partitions[row.site, row.month].append(row)
        result = []
        for (site, month), records in sorted(partitions.items()):
            scored = [r for r in records if r.risk is not None]
            observed = [r for r in scored if r.cancer is not None]
            try:
                slope = assess_calibration(
                    [bool(r.cancer) for r in observed],
                    [r.risk for r in observed if r.risk is not None],
                ).slope
            except ValueError:
                slope = None
            flagged = sum(r.risk is not None and r.risk >= cut for r in scored)
            result.append(
                Month(
                    site,
                    month,
                    len(records),
                    len(scored),
                    flagged,
                    len(observed),
                    sum(bool(r.cancer) for r in observed),
                    distribution([r.seconds for r in scored if r.seconds is not None]),
                    slope,
                )
            )
        return result

    def missed(self, cut: float) -> dict[str, object]:
        missed = [r for r in self.observed if r.cancer and r.risk is not None and r.risk < cut]
        known = [r.diagnosis_days for r in missed if r.diagnosis_days is not None]
        return {
            "total": len(missed),
            "grades": dict(Counter(str(r.grade_group or "unknown") for r in missed)),
            "known_delay": len(known),
            "later_than_90_days": sum(day > 90 for day in known),
            "delay_days": distribution(known),
            "stage_known": sum(r.metastatic is not None for r in missed),
            "metastatic": sum(r.metastatic is True for r in missed),
        }

    def response_odds(self, cut: float) -> dict[str, float | int]:
        rows = [
            r
            for r in self.rows
            if r.risk is not None and r.age is not None and r.density is not None
        ]
        sites = sorted({r.site for r in rows})
        pieces = []
        for site in sites:
            local = [r for r in rows if r.site == site]
            x = np.array(
                [[float(r.risk >= cut), r.age, r.density] for r in local if r.risk is not None]
            )
            y = np.array(
                [r.biopsy_days is not None and r.biopsy_days <= 60 for r in local], dtype=float
            )
            pieces.append(BinomialSite(fixed_design(x, site, sites), y))
        fit = fit_logistic(pieces, 0.0)
        if not fit.converged:
            raise ValueError("Biopsy response regression did not converge")
        h = sum(
            (s.derivatives(fit.beta).hessian for s in pieces),
            start=np.zeros((len(fit.beta), len(fit.beta))),
        )
        if np.linalg.matrix_rank(h) != len(h):
            raise ValueError("Biopsy response coefficients are unidentified")
        se = float(np.sqrt(np.linalg.inv(h)[1, 1]))
        b = float(fit.beta[1])
        return {
            "records": len(rows),
            "odds_ratio": float(np.exp(b)),
            "low": float(np.exp(b - 1.95996398454 * se)),
            "high": float(np.exp(b + 1.95996398454 * se)),
        }


def review_history(
    months: Sequence[Month], lower: float = 45, upper: float = 75
) -> list[dict[str, object]]:
    if not 0 <= lower < upper <= 100:
        raise ValueError("Invalid alert burden band")
    previous: dict[str, Month] = {}
    streak: Counter[str] = Counter()
    trends: dict[str, int] = {}
    output = []
    for row in sorted(months, key=lambda m: (m.site, m.month)):
        last = previous.get(row.site)
        if last is not None and row.month == last.month:
            raise ValueError("Duplicate site-month")
        adjacent = last is not None and row.month == last.month + 1
        burden = row.burden
        outside = burden is not None and not lower <= burden <= upper
        streak[row.site] = ((streak[row.site] if adjacent else 0) + 1) if outside else 0
        direction = 0
        if adjacent and last is not None and last.burden is not None and burden is not None:
            direction = int(np.sign(burden - last.burden))
        trend = direction != 0 and direction == trends.get(row.site)
        missing = (row.eligible - row.scored) * 10 > row.eligible
        output.append(
            {
                "site": row.site,
                "month": row.month,
                "coverage": row.coverage,
                "burden": burden,
                "outside_band": outside,
                "two_changes_same_direction": trend,
                "review": outside or trend,
                "suspension_criterion": missing or streak[row.site] >= 2,
            }
        )
        trends[row.site] = direction
        previous[row.site] = row
    return output
