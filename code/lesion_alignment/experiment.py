from __future__ import annotations

import hashlib
from bisect import bisect_right
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from .artifacts import file_digest, restore_round, save_round, write_csv, write_json
from .cohort_tables import clinical_fold
from .comparators import Arm, ImageComparator, SupervisedLesion, supervised_epochs, training_targets
from .geometry import Examination
from .head import Array, SiteHead
from .language import LocalMatcher, WordPieces
from .optimization import local_epochs, set_seed
from .pairs import AlignmentPairs, Batch, collect_pairs
from .registry import Lesion, SiteRegister, audit_registers, relative_file
from .rounds import Layout, MaskedSum, RoundSpec, local_channels
from .settings import Settings
from .towers import AlignedLesions, VolumeTransformer, axes_features, read_axes


class CombinedPairs:
    def __init__(self, sites: Sequence[AlignmentPairs]):
        self.sites = tuple(sites)
        self.ends = np.cumsum([len(s) for s in sites]).tolist()

    def __len__(self) -> int:
        return int(self.ends[-1]) if self.ends else 0

    def batch(self, indices: Sequence[int]) -> Batch:
        if len(indices) < 2 or len(set(indices)) != len(indices):
            raise ValueError("Pooled contrast needs distinct lesions")
        items = []
        for index in indices:
            if not 0 <= index < len(self):
                raise IndexError("Pooled pair index out of bounds")
            site = bisect_right(self.ends, index)
            offset = self.ends[site - 1] if site else 0
            items.append(self.sites[site][index - offset])
        return Batch(*(torch.stack(x) for x in zip(*items, strict=True)))


@dataclass(frozen=True)
class Inputs:
    roots: tuple[Path, ...]
    vocabulary: Path | None
    clinical_weights: Path | None
    axes: Path | None


def feature_matrix(
    encoder: VolumeTransformer,
    register: SiteRegister,
    records: Sequence[Lesion],
    settings: Settings,
    axes: Tensor | None,
    device: torch.device,
) -> tuple[Array, Array]:
    if not records or any(row.target is None for row in records):
        raise ValueError("Head requires primary histology in each partition")
    vectors = []
    encoder.eval()
    with torch.no_grad():
        for start in range(0, len(records), settings.engineering.batch_size):
            local = records[start : start + settings.engineering.batch_size]
            crops = [
                Examination.open(relative_file(register.root, r.volume)).crop(settings.protocol)
                for r in local
            ]
            volume = torch.stack([x.channels for x in crops]).to(device)
            flags = torch.stack([x.available for x in crops]).to(device)
            image = encoder(volume, flags)
            features = image if axes is None else axes_features(image, axes.to(image))
            vectors.append(features.detach().cpu().double().numpy())
    return np.concatenate(vectors), np.array([r.target for r in records], dtype=float)


def assign_generator(seed: int, site: str, turn: int, fold: int) -> torch.Generator:
    payload = repr((seed, site, turn, fold)).encode()
    number = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return torch.Generator().manual_seed(number)


class FoldExperiment:
    def __init__(
        self, settings: Settings, inputs: Inputs, holdout: int, arm: Arm, device: torch.device
    ):
        self.settings = settings
        self.arm = arm
        self.inputs = inputs
        self.holdout = holdout
        self.device = device
        self.registers = tuple(
            sorted(
                (SiteRegister.open(root, settings.protocol.folds) for root in inputs.roots),
                key=lambda r: r.site,
            )
        )
        self.disposition = audit_registers(self.registers)
        if not self.registers or not 0 <= holdout < settings.protocol.folds:
            raise ValueError("Empty federation or invalid holdout")
        if arm == Arm.LOCAL and len(self.registers) != 1:
            raise ValueError("Local-only training accepts one hospital at a time")
        self.paired: dict[str, AlignmentPairs] = {}
        self.model: AlignedLesions | ImageComparator | None = None
        self.directions: Tensor | None = None
        self.counts: dict[str, int] = {}
        self.update: dict[str, Callable[[nn.Module, torch.Generator], None]] = {}
        self.sites = tuple(r.site for r in self.registers)

    def prepare(self) -> None:
        if self.arm == Arm.CLINICAL:
            return
        set_seed(self.settings.engineering.seed)
        if self.arm.supervised:
            self.model = ImageComparator(self.settings).to(self.device)
            for register in self.registers:
                targets = training_targets(register, self.holdout, self.arm)
                self.counts[register.site] = len(targets)

                def update_supervised(
                    model: nn.Module,
                    order: torch.Generator,
                    root: Path = register.root,
                    rows: tuple[SupervisedLesion, ...] = targets,
                ) -> None:
                    supervised_epochs(
                        cast(ImageComparator, model), root, rows, self.settings, order, self.device
                    )

                self.update[register.site] = update_supervised
            return
        if self.inputs.vocabulary is None or self.inputs.axes is None:
            raise ValueError("Alignment requires the local vocabulary and documented axis vectors")
        tokens = WordPieces.read(self.inputs.vocabulary, self.settings.protocol.max_tokens)
        if len(tokens.index) != self.settings.engineering.vocabulary:
            raise ValueError("Configured vocabulary size differs from supplied vocabulary")
        self.model = AlignedLesions(self.settings, tokens.index["[PAD]"]).to(self.device)
        if self.arm.needs_language:
            if self.inputs.clinical_weights is None:
                raise ValueError("Clinical initialization is required for this arm")
            self.model.report.load_clinical(self.inputs.clinical_weights, tokens.digest)
        self.directions = read_axes(self.inputs.axes, self.settings.protocol.embedding)
        matcher = LocalMatcher()
        for register in self.registers:
            matched = collect_pairs(register, self.holdout, matcher)
            if self.arm == Arm.SHUFFLED:
                matched = matched.shuffled(self.settings.engineering.seed + self.holdout)
            dataset = AlignmentPairs(register.root, matched, tokens, self.settings.protocol)
            self.paired[register.site] = dataset
            self.counts[register.site] = len(dataset)

            def update_paired(
                model: nn.Module, order: torch.Generator, source: AlignmentPairs = dataset
            ) -> None:
                noise = 0.0 if self.arm == Arm.NO_NOISE else self.settings.protocol.noise
                local_epochs(
                    cast(AlignedLesions, model), source, self.settings, order, self.device, noise
                )

            self.update[register.site] = update_paired

    def fingerprint(self) -> str:
        manifest = []
        for register in self.registers:
            files = {"lesions.csv"}
            for row in register.partition(self.holdout, False, True):
                files.add(row.volume)
            for row in register.partition(self.holdout, True):
                if self.arm.supervised or row.target is not None:
                    files.add(row.volume)
                if not self.arm.supervised and row.paragraph:
                    files.add(row.paragraph)
            if register.site in self.paired:
                files.update(r.volume for r in self.paired[register.site].pairs.rows)
            for filename in ("alignment.csv", "extracted_labels.csv", "measurements.csv"):
                if (register.root / filename).is_file():
                    files.add(filename)
            digest = hashlib.sha256()
            digest.update(register.digest().encode())
            for filename in sorted(files):
                digest.update(filename.encode())
                digest.update(file_digest(relative_file(register.root, filename)).encode())
            if register.site in self.paired:
                for pair in self.paired[register.site].pairs.rows:
                    digest.update(repr(pair).encode())
            manifest.append((register.site, digest.hexdigest()))
        assets = [
            file_digest(path) if path else None
            for path in (self.inputs.vocabulary, self.inputs.clinical_weights, self.inputs.axes)
        ]
        return hashlib.sha256(
            repr((manifest, assets, self.arm.value, self.holdout, str(self.device))).encode()
        ).hexdigest()

    def fit_round(self, turn: int) -> None:
        if self.model is None:
            raise ValueError("Initialize image weights before training")
        seed = self.settings.engineering.seed
        if self.arm == Arm.POOLED:
            combined = CombinedPairs(list(self.paired.values()))
            order = assign_generator(seed, "pooled", turn, self.holdout)
            local_epochs(
                cast(AlignedLesions, self.model), combined, self.settings, order, self.device, 0.0
            )
            return
        if self.arm == Arm.LOCAL:
            order = assign_generator(seed, self.sites[0], turn, self.holdout)
            self.update[self.sites[0]](self.model, order)
            return
        reference = self.model.state_dict()
        spec = RoundSpec(self.counts, Layout(reference), turn)
        collector = MaskedSum(spec)
        channels = local_channels(self.sites)
        local_model = deepcopy(self.model)
        for site in self.sites:
            local_model.load_state_dict(reference)
            order = assign_generator(seed, site, turn, self.holdout)
            self.update[site](local_model, order)
            collector.receive(spec.mask(site, local_model.state_dict(), channels[site]))
        shared = collector.finalize(reference)
        self.model.load_state_dict(shared)

    def fit_head(self) -> tuple[SiteHead, list[dict[str, object]]]:
        if self.model is None:
            raise ValueError("Fit the image tower before the head")
        train = {}
        validation = {}
        for register in self.registers:
            training = register.partition(self.holdout, True, True)
            train[register.site] = feature_matrix(
                self.model.image, register, training, self.settings, self.directions, self.device
            )
            heldout = register.partition(self.holdout, False, True)
            x, _ = feature_matrix(
                self.model.image, register, heldout, self.settings, self.directions, self.device
            )
            validation[register.site] = (heldout, x)
        e = self.settings.engineering
        head = SiteHead.train(train, e.head_ridge, e.head_iterations)
        result: list[dict[str, object]] = []
        for site, (records, features) in validation.items():
            probabilities = head.heldout_probabilities(features, site)
            for row, risk in zip(records, probabilities, strict=True):
                result.append(
                    {
                        "site": site,
                        "patient": row.patient,
                        "lesion": row.lesion,
                        "period": row.period.value,
                        "fold": self.holdout,
                        "label": row.target,
                        "risk_" + self.arm.value: float(risk),
                    }
                )
        return head, result

    def run(self, output: Path, resume: bool = False) -> None:
        self.prepare()
        if self.arm == Arm.CLINICAL:
            rows = clinical_fold(
                self.registers,
                self.holdout,
                self.settings.engineering.head_ridge,
                self.settings.engineering.head_iterations,
            )
        else:
            if self.model is None:
                raise RuntimeError("Missing training towers")
            identity = self.fingerprint()
            path = output / "round.pt"
            if path.exists() and not resume:
                raise FileExistsError("Round state exists; choose resume or a new output")
            start = restore_round(path, self.model, self.settings, identity) if resume else 0
            for turn in range(start, self.settings.protocol.rounds):
                self.fit_round(turn)
                save_round(path, self.model, self.settings, turn + 1, identity)
            head, rows = self.fit_head()
            write_json(
                output / "coefficients.json",
                {
                    "sites": head.sites,
                    "width": head.width,
                    "beta": head.fit.beta.tolist(),
                    "iterations": head.fit.iterations,
                    "training_digest": identity,
                },
            )
        write_csv(output / "heldout.csv", tuple(rows[0]), rows)
