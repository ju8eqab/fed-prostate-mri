from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .discrimination import delong


@dataclass(frozen=True)
class GaussianStep:
    updates: int
    clipped_norm: float
    noise_sd: float

    def full_batch_rdp(self, order: float) -> float:
        if self.updates < 1 or self.clipped_norm <= 0 or self.noise_sd <= 0 or order <= 1:
            raise ValueError("Invalid Gaussian accounting inputs")
        sensitivity = 2 * self.clipped_norm
        return self.updates * order * (sensitivity / self.noise_sd) ** 2 / 2


def conditional_accounting(
    history: Sequence[GaussianStep], delta: float, orders: Sequence[float]
) -> dict[str, object]:
    if not history or not orders or not 0 < delta < 1:
        raise ValueError("Missing accountant schedule or failure probability")
    candidates = []
    for order in orders:
        rdp = sum(step.full_batch_rdp(order) for step in history)
        epsilon = rdp + math.log(1 / delta) / (order - 1)
        candidates.append((epsilon, order))
    value, order = min(candidates)
    return {
        "conditional_epsilon_upper_bound": value,
        "order": order,
        "delta": delta,
        "mechanism": "Replace-one bounded batch query, Gaussian noise, sequential composition, no subsampling amplification",
        "conditions": "Independent undisclosed Gaussian randomness and public fixed participation and clipping schedules required",
    }


def audit_probe_scores(path: Path) -> dict[str, object]:
    groups: dict[str, tuple[list[int], list[float]]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            arm = row["arm"]
            labels, scores = groups.setdefault(arm, ([], []))
            labels.append(int(row["reference"]))
            scores.append(float(row["measured_score"]))
    result: dict[str, object] = {}
    for arm, (y, p) in groups.items():
        value = delong(y, [p]).interval(0)
        result[arm] = {"positive": sum(y), "negative": len(y) - sum(y), "auc": asdict(value)}
    if not result:
        raise ValueError("No archived probe measurements")
    return result


def transfer_audit(path: Path) -> dict[str, object]:
    rounds: dict[tuple[str, int], int] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["site"], int(row["round"]))
            if key in rounds or key[1] < 1:
                raise ValueError("Duplicate or invalid communication interval")
            values = [int(row[k]) for k in ("sent_bytes", "received_bytes", "raw_record_bytes")]
            if min(values) < 0 or values[-1] > 0:
                raise ValueError("Invalid byte count or raw-record egress")
            rounds[key] = sum(values[:2])
    if not rounds:
        raise ValueError("No transfer measurements")
    totals: dict[str, int] = {}
    for (site, _), count in rounds.items():
        totals[site] = totals.get(site, 0) + count
    return {
        "site_rounds": len(rounds),
        "median_round_bytes": float(np.median(list(rounds.values()))),
        "site_bytes": totals,
        "raw_record_bytes": 0,
    }
