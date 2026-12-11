from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .analysis_set import StudyScores
from .artifacts import write_json
from .registry import SiteRegister
from .settings import Settings


def verify_fold_coverage(
    scores: StudyScores, registers: Sequence[SiteRegister], folds: int
) -> None:
    expected = {
        (r.site, r.lesion): (r.patient, r.fold, r.target)
        for site in registers
        for r in site.records
        if r.target is not None
    }
    observed = {(r.site, r.lesion): (r.patient, r.fold, r.label) for r in scores.rows}
    if expected != observed:
        raise ValueError("Out-of-fold scores differ from the eligible histology register")
    if any(
        {r.fold for r in scores.rows if r.site == site.site} != set(range(folds))
        for site in registers
    ):
        raise ValueError("A registered hospital lacks a held-out fold")


@dataclass(frozen=True)
class ThresholdPair:
    model: str
    balanced: float
    rule_out: float
    targets: tuple[float, float]
    lesions: int
    folds: int
    evidence_sha256: str

    @classmethod
    def select(
        cls, scores: StudyScores, model: str, settings: Settings, registers: Sequence[SiteRegister]
    ) -> ThresholdPair:
        p = settings.protocol
        verify_fold_coverage(scores, registers, p.folds)
        first, second = scores.lock(model, p.targets, p.folds)
        evidence = sorted((r.site, r.lesion, r.fold, r.label, r.scores[model]) for r in scores.rows)
        digest = hashlib.sha256(json.dumps(evidence, separators=(",", ":")).encode()).hexdigest()
        return cls(model, first, second, p.targets, len(evidence), p.folds, digest)

    def canonical(self) -> bytes:
        return json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()


def sign_pair(pair: ThresholdPair, signer: Path, output: Path) -> None:
    payload = pair.canonical()
    with tempfile.TemporaryDirectory() as tmp:
        document = Path(tmp) / "threshold.json"
        document.write_bytes(payload)
        operation = subprocess.run(
            ["openssl", "dgst", "-sha256", "-sign", str(signer), str(document)],
            capture_output=True,
            check=False,
        )
        if operation.returncode or not operation.stdout:
            raise ValueError("Threshold signing failed")
        write_json(
            output,
            {
                "document": asdict(pair),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "signature_hex": operation.stdout.hex(),
                "algorithm": "openssl-dgst-sha256",
            },
        )


def verify_pair(path: Path, public: Path) -> ThresholdPair:
    raw = json.loads(path.read_text(encoding="utf-8"))
    pair = ThresholdPair(**raw["document"])
    payload = pair.canonical()
    if (
        raw["algorithm"] != "openssl-dgst-sha256"
        or hashlib.sha256(payload).hexdigest() != raw["sha256"]
    ):
        raise ValueError("Threshold document hash or identifier mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        document = Path(tmp) / "threshold.json"
        signature = Path(tmp) / "threshold.sig"
        document.write_bytes(payload)
        signature.write_bytes(bytes.fromhex(raw["signature_hex"]))
        result = subprocess.run(
            [
                "openssl",
                "dgst",
                "-sha256",
                "-verify",
                str(public),
                "-signature",
                str(signature),
                str(document),
            ],
            capture_output=True,
            check=False,
        )
    if result.returncode:
        raise ValueError("Threshold signature invalid")
    return pair


def combine_scores(paths: Sequence[Path]) -> StudyScores:
    import csv

    from .analysis_set import Observation

    records: dict[tuple[str, str], dict[str, str]] = {}
    seen: set[tuple[str, str, str]] = set()
    model_names: set[str] = set()
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            models = [k for k in reader.fieldnames or [] if k.startswith("risk_")]
            if not models:
                raise ValueError("A fold export has no risk columns")
            model_names.update(k[5:] for k in models)
            for item in reader:
                key = (item["site"], item["lesion"])
                row = records.setdefault(key, {})
                for field, value in item.items():
                    if field.startswith("risk_"):
                        marker = (*key, field)
                        if marker in seen:
                            raise ValueError("Duplicate model score for a lesion")
                        seen.add(marker)
                    if field in row and row[field] != value:
                        raise ValueError("Paired model exports disagree on lesion metadata")
                    row[field] = value
    names = tuple(sorted(model_names))
    return StudyScores([Observation.from_row(r, names) for r in records.values()], names)
