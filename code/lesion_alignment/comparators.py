from __future__ import annotations

import csv
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import Examination
from .optimization import clip_and_perturb
from .registry import Lesion, SiteRegister, relative_file, yes_no
from .settings import Settings
from .towers import VolumeTransformer


class Arm(StrEnum):
    ALIGNED = "aligned"
    NO_NOISE = "no_noise"
    RANDOM_TEXT = "random_text"
    SHUFFLED = "shuffled"
    IMAGE = "image_only"
    EXTRACTED = "extracted_label"
    LOCAL = "local_only"
    POOLED = "pooled"
    CLINICAL = "clinical"

    @property
    def supervised(self) -> bool:
        return self in (Arm.IMAGE, Arm.EXTRACTED)

    @property
    def needs_language(self) -> bool:
        return not self.supervised and self not in (Arm.CLINICAL, Arm.RANDOM_TEXT)


@dataclass(frozen=True)
class SupervisedLesion:
    row: Lesion
    target: float


def training_targets(
    register: SiteRegister, holdout: int, arm: Arm
) -> tuple[SupervisedLesion, ...]:
    if arm == Arm.IMAGE:
        return tuple(
            SupervisedLesion(r, float(r.target))
            for r in register.partition(holdout, True, True)
            if r.target is not None
        )
    if arm != Arm.EXTRACTED:
        raise ValueError("Only supervised comparators take a direct image target")
    records = {r.lesion: r for r in register.partition(holdout, True)}
    observed: set[str] = set()
    result = []
    with relative_file(register.root, "extracted_labels.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        for item in csv.DictReader(stream):
            code = item["lesion"]
            if code in observed:
                raise ValueError("Repeated extracted label")
            observed.add(code)
            if code in records:
                result.append(SupervisedLesion(records[code], float(yes_no(item["cancer_target"]))))
    return tuple(result)


class ImageComparator(nn.Module):
    def __init__(self, settings: Settings):
        super().__init__()
        self.image = VolumeTransformer(settings)
        self.decision = nn.Linear(settings.protocol.embedding, 1)

    def forward(self, volumes: Tensor, availability: Tensor) -> Tensor:
        logits: Tensor = self.decision(self.image(volumes, availability))
        return logits.flatten()


def supervised_epochs(
    model: ImageComparator,
    root: Path,
    rows: Sequence[SupervisedLesion],
    settings: Settings,
    order: torch.Generator,
    device: torch.device,
) -> None:
    if not rows:
        raise ValueError("No supervised local examples")
    p, e = settings.protocol, settings.engineering
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=e.learning_rate, weight_decay=e.weight_decay
    )
    model.train()
    for _ in range(p.local_epochs):
        ordered = torch.randperm(len(rows), generator=order).tolist()
        for offset in range(0, len(rows), e.batch_size):
            selected = [rows[i] for i in ordered[offset : offset + e.batch_size]]
            crops = [Examination.open(relative_file(root, r.row.volume)).crop(p) for r in selected]
            x = torch.stack([c.channels for c in crops]).to(device)
            present = torch.stack([c.available for c in crops]).to(device)
            labels = torch.tensor([r.target for r in selected], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, present)
            torch.autograd.backward(F.binary_cross_entropy_with_logits(prediction, labels))
            clip_and_perturb(model.parameters(), p.clip, p.noise)
            optimizer.step()
