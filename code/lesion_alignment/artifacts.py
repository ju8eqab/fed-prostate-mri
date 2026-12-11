from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .settings import Settings


@contextmanager
def atomic_target(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        yield temp
        with temp.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, content: object) -> None:
    with atomic_target(path) as temp:
        temp.write_text(
            json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )


def write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, object]]) -> None:
    with atomic_target(path) as temp:
        with temp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_round(
    path: Path, model: nn.Module, settings: Settings, round_number: int, identity: str
) -> None:
    np_state = np.random.get_state(legacy=False)
    state = {
        "format": 1,
        "parameters": model.state_dict(),
        "protocol": settings.digest,
        "seed": settings.engineering.seed,
        "round": round_number,
        "identity": identity,
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "numpy_rng": {
            **np_state,
            "state": {**np_state["state"], "key": np_state["state"]["key"].tolist()},
        },
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    with atomic_target(path) as temp:
        torch.save(state, temp)


def restore_round(path: Path, model: nn.Module, settings: Settings, identity: str) -> int:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["format"] != 1
        or state["protocol"] != settings.digest
        or state["identity"] != identity
    ):
        raise ValueError("Resume state belongs to a different training run")
    turn = int(state["round"])
    if state["seed"] != settings.engineering.seed or not 0 <= turn <= settings.protocol.rounds:
        raise ValueError("Invalid training stage")
    if bool(state["cuda_rng"]) != torch.cuda.is_available():
        raise ValueError("Resume device topology differs")
    model.load_state_dict(state["parameters"])
    torch.set_rng_state(state["torch_rng"])
    random.setstate(state["python_rng"])
    numpy_rng = state["numpy_rng"]
    numpy_rng["state"]["key"] = np.array(numpy_rng["state"]["key"], dtype=np.uint32)
    np.random.set_state(numpy_rng)
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return turn
