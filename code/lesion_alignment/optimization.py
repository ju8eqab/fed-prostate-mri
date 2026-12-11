from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import numpy as np
import torch
from torch import nn

from .pairs import AlignmentPairs, epoch_batches
from .settings import Settings
from .towers import AlignedLesions, symmetric_loss

if TYPE_CHECKING:
    from .experiment import CombinedPairs


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


@dataclass(frozen=True)
class SiteSteps:
    pairs: int
    steps: int
    sum_loss: float
    samples: int
    clipped: int

    @property
    def mean_loss(self) -> float:
        if self.samples == 0:
            raise ValueError("No alignment pairs optimized")
        return self.sum_loss / self.samples


def clip_and_perturb(
    parameters: Iterable[nn.Parameter],
    clip: float,
    noise: float,
    generator: torch.Generator | None = None,
) -> float:
    gradients = [p for p in parameters if p.grad is not None]
    if (
        not gradients
        or not math.isfinite(clip)
        or not math.isfinite(noise)
        or clip <= 0
        or noise < 0
    ):
        raise ValueError("Invalid clipping step")
    norm = nn.utils.clip_grad_norm_(gradients, clip, error_if_nonfinite=True)
    if noise:
        with torch.no_grad():
            for parameter in gradients:
                grad = parameter.grad
                if grad is None:
                    raise RuntimeError("Lost gradient during local update")
                perturbation = torch.randn(
                    grad.shape, device=grad.device, dtype=grad.dtype, generator=generator
                )
                grad.add_(perturbation, alpha=noise * clip)
    return float(norm)


def local_epochs(
    model: AlignedLesions,
    dataset: AlignmentPairs | CombinedPairs,
    settings: Settings,
    order: torch.Generator,
    device: torch.device,
    noise: float,
) -> SiteSteps:
    e, p = settings.engineering, settings.protocol
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=e.learning_rate, weight_decay=e.weight_decay
    )
    steps = samples = clipped = 0
    total = 0.0
    for _ in range(p.local_epochs):
        for indices in epoch_batches(len(dataset), e.batch_size, order):
            batch = dataset.batch(indices).to(device)
            optimizer.zero_grad(set_to_none=True)
            image, report = model(batch)
            loss = symmetric_loss(image, report, p.temperature)
            torch.autograd.backward(loss)
            norm = clip_and_perturb(model.parameters(), p.clip, noise)
            optimizer.step()
            total += float(loss.detach()) * len(indices)
            steps += 1
            samples += len(indices)
            clipped += int(norm > p.clip)
    return SiteSteps(len(dataset), steps, total, samples, clipped)
