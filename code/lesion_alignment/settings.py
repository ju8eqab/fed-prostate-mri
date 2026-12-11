from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml


@dataclass(frozen=True)
class Protocol:
    crop_zyx: tuple[int, int, int]
    spacing_zyx: tuple[float, float, float]
    max_tokens: int
    text_layers: int
    embedding: int
    temperature: float
    rounds: int
    local_epochs: int
    clip: float
    noise: float
    folds: int
    targets: tuple[float, float]
    published_thresholds: tuple[float, float]


@dataclass(frozen=True)
class Engineering:
    patch_zyx: tuple[int, int, int]
    image_width: int
    image_layers: int
    image_heads: int
    image_hidden: int
    text_width: int
    text_heads: int
    text_hidden: int
    vocabulary: int
    dropout: float
    batch_size: int
    learning_rate: float
    weight_decay: float
    seed: int
    head_ridge: float
    head_iterations: int
    precision: str
    optimizer: str
    scheduler: str
    accumulation: int


T = TypeVar("T", Protocol, Engineering)


def section(kind: type[T], data: dict[str, Any]) -> T:
    names = {f.name for f in fields(kind)}
    if names != set(data):
        raise ValueError("Configuration fields do not match the study schema")
    converted: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    return kind(**converted)


@dataclass(frozen=True)
class Settings:
    protocol: Protocol
    engineering: Engineering

    @classmethod
    def read(cls, path: Path) -> Settings:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or set(raw) != {"protocol", "engineering"}:
            raise ValueError("Expected protocol and engineering sections")
        result = cls(section(Protocol, raw["protocol"]), section(Engineering, raw["engineering"]))
        result.validate()
        return result

    @property
    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def validate(self) -> None:
        p, e = self.protocol, self.engineering
        if any(len(t) != 3 for t in (p.crop_zyx, p.spacing_zyx, e.patch_zyx)):
            raise ValueError("Geometry requires depth, height and width")
        if any(type(n) is not int or n < 1 for n in (*p.crop_zyx, *e.patch_zyx)):
            raise ValueError("Voxel counts must be positive integers")
        if any(c % k for c, k in zip(p.crop_zyx, e.patch_zyx, strict=True)):
            raise ValueError("Patches must tile the prescribed crop")
        counts = (
            p.text_layers,
            p.embedding,
            p.rounds,
            p.local_epochs,
            e.image_width,
            e.image_heads,
            e.image_layers,
            e.image_hidden,
            e.text_width,
            e.text_heads,
            e.text_hidden,
            e.head_iterations,
        )
        if any(type(n) is not int or n < 1 for n in counts):
            raise ValueError("Tower dimensions and iteration counts must be positive integers")
        if e.image_width % e.image_heads or e.text_width % e.text_heads:
            raise ValueError("Attention heads must divide the hidden width")
        if min(p.max_tokens, p.folds, e.batch_size) < 2 or e.vocabulary < 5:
            raise ValueError("Insufficient tokens, folds, batch or vocabulary")
        positive = (*p.spacing_zyx, p.temperature, p.clip, e.learning_rate, e.head_ridge)
        if not all(math.isfinite(x) and x > 0 for x in positive):
            raise ValueError("Scales must be finite and positive")
        if not all(math.isfinite(x) and x >= 0 for x in (e.weight_decay, p.noise)):
            raise ValueError("Regularisation and noise must be nonnegative")
        if not 0 <= e.dropout < 1:
            raise ValueError("Dropout must be a probability below one")
        if len(p.targets) != 2 or not 0 < p.targets[0] < p.targets[1] <= 1:
            raise ValueError("Expected increasing sensitivity targets")
        if (
            len(p.published_thresholds) != 2
            or not 0 < p.published_thresholds[1] < p.published_thresholds[0] < 1
        ):
            raise ValueError("Expected two ordered research thresholds")
        if (e.precision, e.optimizer, e.scheduler, e.accumulation) != (
            "float32",
            "AdamW",
            "constant",
            1,
        ):
            raise ValueError("Unsupported optimiser profile")
