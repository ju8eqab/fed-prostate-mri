from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import torch

from .analysis_set import StudyScores
from .artifacts import atomic_target, write_json
from .calibration import case_mix_bound, prevalence_shift, unscored_expression
from .cohort_tables import (
    Measurements,
    acquisition_comparison,
    describe_register,
    failure_distribution,
    reference_agreement,
)
from .comparators import Arm
from .experiment import FoldExperiment, Inputs
from .geometry import Condition, Examination, sequence_frequency
from .language import WordPieces
from .pilot import CostSchedule, PilotComparison
from .privacy_review import GaussianStep, audit_probe_scores, conditional_accounting, transfer_audit
from .readers import Crossover
from .registry import Period, SiteRegister, fold_composition
from .settings import Settings
from .thresholds import ThresholdPair, combine_scores, sign_pair, verify_pair
from .towers import ParagraphTransformer
from .transport import (
    paired_noninferiority,
    read_external_reference,
    site_spread,
    transport_summary,
)
from .window import SilentWindow, review_history


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="lesion-alignment")
    sub = top.add_subparsers(dest="action", required=True)
    train = sub.add_parser("train", help="Train and evaluate one development fold")
    train.add_argument("--site", type=Path, action="append", required=True)
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--fold", type=int, required=True)
    train.add_argument("--arm", choices=[a.value for a in Arm], default="aligned")
    train.add_argument("--vocabulary", type=Path)
    train.add_argument("--clinical-weights", type=Path)
    train.add_argument("--axes", type=Path)
    train.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    train.add_argument("--resume", action="store_true")
    train.add_argument("--output", type=Path, required=True)
    cohort = sub.add_parser("register", help="Summarize accrual, folds and clinical completeness")
    cohort.add_argument("--site", type=Path, required=True)
    cohort.add_argument("--config", type=Path, required=True)
    cohort.add_argument("--output", type=Path, required=True)
    analyze = sub.add_parser("analyse", help="Compare paired archived risks in a single cohort")
    analyze.add_argument("--scores", type=Path, nargs="+", required=True)
    analyze.add_argument("--period", choices=[p.value for p in Period], required=True)
    analyze.add_argument("--model", required=True)
    analyze.add_argument(
        "--comparison",
        choices=(
            "discrimination",
            "curves",
            "subgroups",
            "calibration",
            "thresholds",
            "benefit",
            "adc",
            "axis",
            "transport",
            "site-range",
            "noninferiority",
        ),
        required=True,
    )
    analyze.add_argument("--cutoffs", type=float, nargs="+", default=[0.412, 0.208])
    analyze.add_argument("--second", help="Paired comparator column")
    analyze.add_argument("--reference", type=Path, help="Prespecified external lesion roster")
    analyze.add_argument("--output", type=Path, required=True)
    lock = sub.add_parser(
        "lock", help="Select and sign thresholds on complete held-out development risks"
    )
    lock.add_argument("--scores", type=Path, nargs="+", required=True)
    lock.add_argument("--site", type=Path, nargs="+", required=True)
    lock.add_argument("--config", type=Path, required=True)
    lock.add_argument("--model", required=True)
    lock.add_argument("--signer", type=Path, required=True)
    lock.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("verify-lock", help="Authenticate the development decision record")
    check.add_argument("--record", type=Path, required=True)
    check.add_argument("--public", type=Path, required=True)
    reviews = sub.add_parser("review", help="Summarize recorded clinical study measurements")
    reviews.add_argument(
        "table",
        choices=(
            "silent",
            "biopsy-response",
            "pilot",
            "readers",
            "probes",
            "transfer",
            "errors",
            "acquisition",
            "pathology",
            "cost",
            "bound",
            "accounting",
        ),
    )
    reviews.add_argument("--input", type=Path, required=True)
    reviews.add_argument("--output", type=Path, required=True)
    reviews.add_argument("--threshold", type=float, default=0.412)
    imaging = sub.add_parser("geometry", help="Check sequence support and crop geometry")
    imaging.add_argument("--archive", type=Path, nargs="+", required=True)
    imaging.add_argument("--config", type=Path, required=True)
    imaging.add_argument(
        "--condition", choices=[q.value for q in Condition], default=Condition.STANDARD.value
    )
    imaging.add_argument("--output", type=Path, required=True)
    convert = sub.add_parser(
        "clinical-backbone", help="Import a local compatible BERT state dictionary"
    )
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--vocabulary", type=Path, required=True)
    convert.add_argument("--config", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    return top


def analysis(args: argparse.Namespace) -> object:
    all_scores = combine_scores(args.scores)
    cohort = all_scores.select(lambda r: r.period == Period(args.period))
    name = args.model
    if name not in cohort.models:
        raise ValueError("Missing requested model")
    cohort = StudyScores(cohort.rows, [name, *(m for m in cohort.models if m != name)])
    if args.comparison == "transport":
        if args.reference is None:
            raise ValueError("External comparison needs a prespecified reference roster")
        return transport_summary(
            cohort, read_external_reference(args.reference), name, args.cutoffs[0]
        )
    if args.comparison in ("site-range", "noninferiority"):
        if not args.second:
            raise ValueError("A paired comparison needs a second risk column")
        if args.comparison == "site-range":
            return site_spread(cohort, name, args.second)
        return paired_noninferiority(cohort, name, args.second)
    if args.comparison == "curves":
        return cohort.curves(name)
    if args.comparison == "calibration":
        return cohort.site_calibration(name)
    if args.comparison == "subgroups":
        return cohort.subgroups(name)
    if args.comparison == "thresholds":
        return cohort.operating(name, args.cutoffs)
    if args.comparison == "benefit":
        return cohort.benefit(name, args.cutoffs)
    if args.comparison == "adc":
        if not args.second:
            raise ValueError("ADC analysis requires a paired comparator")
        return cohort.adc_tertiles(name, args.second)
    if args.comparison == "axis":
        return cohort.inflammation()
    return {"cohort": cohort.composition(), "estimates": cohort.discrimination()}


def review(args: argparse.Namespace) -> object:
    path = args.input
    if args.table == "biopsy-response":
        return SilentWindow.read(path).response_odds(args.threshold)
    if args.table == "silent":
        window = SilentWindow.read(path)
        months = window.by_month(args.threshold)
        return {
            "overall": window.summary(args.threshold),
            "misses": window.missed(args.threshold),
            "months": [asdict(m) for m in months],
            "burden": review_history(months),
        }
    if args.table == "pilot":
        pilot = PilotComparison.read(path)
        return {"arms": pilot.paired_windows(), "timing": pilot.workflow()}
    if args.table == "readers":
        panel = Crossover.read(path)
        return {
            "individual": panel.reader_change("unaided", "aided"),
            "arms": {a: panel.arm(a) for a in panel.arms},
        }
    if args.table == "probes":
        return audit_probe_scores(path)
    if args.table == "transfer":
        return transfer_audit(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if args.table == "errors":
        return failure_distribution(
            payload["labels"], payload["risks"], payload["causes"], args.threshold
        )
    if args.table == "acquisition":
        return acquisition_comparison(
            payload["labels"], payload["reference"], payload["conditions"]
        )
    if args.table == "pathology":
        return reference_agreement(payload["first"], payload["second"], payload["consensus"])
    if args.table == "cost":
        return CostSchedule(**payload["costs"]).compare(**payload["comparison"])
    if args.table == "bound":
        return {
            "head": case_mix_bound(**payload["head"]),
            "shift": prevalence_shift(**payload["shift"]),
            "unscored_expression": unscored_expression(**payload["unscored"]),
        }
    return conditional_accounting(
        [GaussianStep(**r) for r in payload["history"]], payload["delta"], payload["orders"]
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.action == "train":
        settings = Settings.read(args.config)
        inputs = Inputs(tuple(args.site), args.vocabulary, args.clinical_weights, args.axes)
        experiment = FoldExperiment(
            settings, inputs, args.fold, Arm(args.arm), torch.device(args.device)
        )
        experiment.run(args.output, args.resume)
    elif args.action == "register":
        settings = Settings.read(args.config)
        register = SiteRegister.open(args.site, settings.protocol.folds)
        write_json(
            args.output,
            {
                "cohort": describe_register(register, Measurements.read_site(args.site)),
                "accrual": register.disposition(),
                "folds": list(fold_composition(register.records)),
            },
        )
    elif args.action == "analyse":
        write_json(args.output, analysis(args))
    elif args.action == "review":
        write_json(args.output, review(args))
    elif args.action == "geometry":
        protocol = Settings.read(args.config).protocol
        crops = [
            Examination.open(p).crop(protocol, Condition(args.condition)) for p in args.archive
        ]
        write_json(
            args.output,
            {
                "sequences": sequence_frequency(crops),
                "substituted": sum(c.substituted for c in crops),
                "shape": list(crops[0].channels.shape),
            },
        )
    elif args.action == "lock":
        settings = Settings.read(args.config)
        registers = [SiteRegister.open(site, settings.protocol.folds) for site in args.site]
        pair = ThresholdPair.select(combine_scores(args.scores), args.model, settings, registers)
        sign_pair(pair, args.signer, args.output)
    elif args.action == "verify-lock":
        verify_pair(args.record, args.public)
        logging.getLogger(__name__).info("Threshold signature verified")
    else:
        settings = Settings.read(args.config)
        vocab = WordPieces.read(args.vocabulary, settings.protocol.max_tokens)
        tower = ParagraphTransformer(settings, vocab.index["[PAD]"])
        weights = torch.load(args.input, map_location="cpu", weights_only=True)
        backbone = tower.import_bert(weights)
        with atomic_target(args.output) as temp:
            torch.save({"backbone": backbone, "vocabulary_sha256": vocab.digest}, temp)


if __name__ == "__main__":
    main()
