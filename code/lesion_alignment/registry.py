from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Iterable, Iterator, Sequence


class Period(StrEnum):
    DEVELOPMENT = "development"
    TEMPORAL = "temporal"
    PUBLIC = "public"
    SILENT = "silent"
    PILOT = "pilot"


class Histology(StrEnum):
    SIGNIFICANT = "significant"
    INFLAMMATION = "inflammation"
    LOW_GRADE = "grade_one"
    OTHER = "other_benign"
    FOLLOWUP = "followup"
    UNKNOWN = "unknown"

    @property
    def primary(self) -> int | None:
        if self == Histology.SIGNIFICANT:
            return 1
        if self == Histology.INFLAMMATION:
            return 0
        return None


def anonymous_code(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) is None:
        raise ValueError("Expected an anonymous alphanumeric code")
    return value


def relative_file(root: Path, value: str) -> Path:
    part = Path(value)
    if not value or part.is_absolute() or ".." in part.parts:
        raise ValueError("Expected a site-relative file")
    path = (root / part).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Local input missing or outside the site")
    return path


def optional_number(value: str) -> float | None:
    if value == "":
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Clinical values must be finite or absent")
    return number


def yes_no(value: str) -> bool:
    if value not in {"0", "1"}:
        raise ValueError("Expected a binary flag")
    return value == "1"


@dataclass(frozen=True)
class Lesion:
    lesion: str
    patient: str
    site: str
    period: Period
    year: int
    fold: int | None
    category: int
    psa_days: float | None
    biopsy_days: float | None
    systematic: bool
    followup_months: float | None
    prior_treatment: bool
    histology: Histology
    side: str
    zone: str
    volume: str
    paragraph: str

    @classmethod
    def parse(cls, row: dict[str, str]) -> Lesion:
        record = cls(
            anonymous_code(row["lesion"]),
            anonymous_code(row["patient"]),
            anonymous_code(row["site"]),
            Period(row["period"]),
            int(row["year"]),
            int(row["fold"]) if row["fold"] else None,
            int(row["category"]),
            optional_number(row["psa_days"]),
            optional_number(row["biopsy_days"]),
            yes_no(row["systematic"]),
            optional_number(row["followup_months"]),
            yes_no(row["prior_treatment"]),
            Histology(row["histology"]),
            row["side"],
            row["zone"],
            row["volume"],
            row["paragraph"],
        )
        if record.side not in {"left", "right", "midline"} or record.zone not in {
            "peripheral",
            "transition",
            "central",
        }:
            raise ValueError("Lesion laterality or zone is invalid")
        if record.category not in range(1, 6):
            raise ValueError("PI-RADS category out of range")
        if record.period != Period.DEVELOPMENT and record.fold is not None:
            raise ValueError("External and prospective records cannot receive training folds")
        if record.period == Period.TEMPORAL and record.year != 2025:
            raise ValueError("Temporal cohort requires the 2025 accrual year")
        if record.period in {Period.SILENT, Period.PILOT} and record.year != 2026:
            raise ValueError("Prospective period requires the 2026 accrual year")
        return record

    def exclusion(self) -> str | None:
        if self.period != Period.DEVELOPMENT:
            return "reserved_period"
        if not 2019 <= self.year <= 2024:
            return "accrual_window"
        if self.category != 3:
            return "category"
        if self.prior_treatment:
            return "prior_pelvic_treatment"
        if self.psa_days is None or abs(self.psa_days) > 60:
            return "psa_window"
        if self.histology == Histology.FOLLOWUP:
            if self.followup_months is not None and self.followup_months >= 24:
                return None
            return "short_followup"
        if self.histology == Histology.UNKNOWN:
            return "reference_missing"
        if not self.systematic or self.biopsy_days is None or not 0 <= self.biopsy_days <= 120:
            return "biopsy_reference"
        return None

    @property
    def target(self) -> int | None:
        if self.exclusion() is not None:
            return None
        return self.histology.primary


class SiteRegister:
    def __init__(self, root: Path, records: Sequence[Lesion], folds: int):
        if not records:
            raise ValueError("No site records")
        self.root = root
        self.site = records[0].site
        self.records = tuple(records)
        self.folds = folds
        seen: set[str] = set()
        assignments: dict[str, tuple[Period, int | None]] = {}
        for row in self.records:
            if row.site != self.site or row.lesion in seen:
                raise ValueError("Mixed sites or duplicate lesion code")
            seen.add(row.lesion)
            membership = (row.period, row.fold)
            if assignments.setdefault(row.patient, membership) != membership:
                raise ValueError("Patient occurs across fold or cohort boundaries")
            if row.period == Period.DEVELOPMENT and (row.fold is None or not 0 <= row.fold < folds):
                raise ValueError("Development record missing its assigned fold")

    @classmethod
    def open(cls, root: Path, folds: int) -> SiteRegister:
        with relative_file(root, "lesions.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or set(reader.fieldnames) != set(
                Lesion.__dataclass_fields__
            ):
                raise ValueError("Unexpected lesion manifest columns")
            records = [Lesion.parse(row) for row in reader]
        return cls(root, records, folds)

    def partition(self, holdout: int, train: bool, primary: bool = False) -> tuple[Lesion, ...]:
        if not 0 <= holdout < self.folds:
            raise ValueError("Invalid held-out fold")
        return tuple(
            r
            for r in self.records
            if r.exclusion() is None
            and (r.fold != holdout) == train
            and (not primary or r.target is not None)
        )

    def disposition(self) -> dict[str, int]:
        return dict(Counter(row.exclusion() or "eligible" for row in self.records))

    def digest(self) -> str:
        serial = [asdict(r) for r in self.records]
        return hashlib.sha256(json.dumps(serial, sort_keys=True).encode()).hexdigest()


def audit_registers(registers: Iterable[SiteRegister]) -> dict[str, dict[str, int]]:
    sites: dict[str, dict[str, int]] = {}
    assignments: dict[str, tuple[str, Period, int | None]] = {}
    for register in registers:
        if register.site in sites:
            raise ValueError("Site registered twice")
        sites[register.site] = register.disposition()
        if (register.root / "alignment.csv").is_file():
            with relative_file(register.root, "alignment.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                for entry in csv.DictReader(stream):
                    person = anonymous_code(entry["patient"])
                    membership_extra = (register.site, Period.DEVELOPMENT, int(entry["fold"]))
                    if assignments.setdefault(person, membership_extra) != membership_extra:
                        raise ValueError(
                            "Alignment pseudonym appears across site or fold boundaries"
                        )
        for row in register.records:
            membership = (row.site, row.period, row.fold)
            if assignments.setdefault(row.patient, membership) != membership:
                raise ValueError("Pseudonym appears across site, cohort or fold boundaries")
    return sites


def fold_composition(records: Iterable[Lesion]) -> Iterator[tuple[str, int, int, int, int]]:
    counts: dict[tuple[str, int], Counter[int | None]] = defaultdict(Counter)
    for row in records:
        if row.exclusion() is None and row.fold is not None:
            counts[row.site, row.fold][row.target] += 1
    for (site, fold), values in sorted(counts.items()):
        yield site, fold, values[1], values[0], values[None]
