from __future__ import annotations

import csv
import random
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .geometry import Condition, Examination
from .language import LocalMatcher, WordPieces
from .registry import Period, SiteRegister, anonymous_code, relative_file
from .settings import Protocol


@dataclass(frozen=True)
class LocalPair:
    lesion: str
    patient: str
    volume: str
    passage: str


@dataclass(frozen=True)
class MatchedSet:
    rows: tuple[LocalPair, ...]
    considered: int
    unmatched: int

    def shuffled(self, seed: int) -> MatchedSet:
        count = len(self.rows)
        if count < 2:
            raise ValueError("Pair permutation needs two observations")
        sequence = list(range(count))
        random.Random(seed).shuffle(sequence)
        mapping = dict(zip(sequence, sequence[1:] + sequence[:1], strict=True))
        rows = tuple(
            replace(row, passage=self.rows[mapping[i]].passage) for i, row in enumerate(self.rows)
        )
        return MatchedSet(rows, self.considered, self.unmatched)


def collect_pairs(register: SiteRegister, held_out: int, matcher: LocalMatcher) -> MatchedSet:
    allowed = register.partition(held_out, True)
    records = [(r.lesion, r.patient, r.volume, r.paragraph, r.side, r.zone) for r in allowed]
    extra = register.root / "alignment.csv"
    reserved = {
        r.patient for r in register.records if r.period != Period.DEVELOPMENT or r.fold == held_out
    }
    memberships = {r.patient: r.fold for r in register.records}
    seen = {r.lesion for r in register.records}
    if extra.exists():
        with relative_file(register.root, "alignment.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            reader = csv.DictReader(stream)
            expected = {"lesion", "patient", "volume", "paragraph", "side", "zone", "fold", "year"}
            if set(reader.fieldnames or ()) != expected:
                raise ValueError("Unexpected alignment manifest")
            for row in reader:
                lesion = anonymous_code(row["lesion"])
                patient = anonymous_code(row["patient"])
                fold = int(row["fold"])
                if lesion in seen or not 0 <= fold < register.folds:
                    raise ValueError("Duplicate alignment lesion or invalid fold")
                seen.add(lesion)
                if patient in reserved:
                    continue
                if memberships.setdefault(patient, fold) != fold:
                    raise ValueError("Alignment patient split conflicts with registry")
                if fold == held_out or not 2019 <= int(row["year"]) <= 2024:
                    continue
                records.append(
                    (lesion, patient, row["volume"], row["paragraph"], row["side"], row["zone"])
                )
    location_counts = Counter(
        (patient, paragraph, side, zone) for _, patient, _, paragraph, side, zone in records
    )
    pairs: list[LocalPair] = []
    for lesion, patient, volume, paragraph, side, zone in records:
        if paragraph and location_counts[patient, paragraph, side, zone] == 1:
            report = relative_file(register.root, paragraph).read_text(encoding="utf-8")
            match = matcher.match(report, side, zone)
            if match.matched:
                pairs.append(LocalPair(lesion, patient, volume, match.text))
    return MatchedSet(tuple(pairs), len(records), len(records) - len(pairs))


@dataclass(frozen=True)
class Batch:
    image: Tensor
    available: Tensor
    ids: Tensor
    attention: Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(
            self.image.to(device),
            self.available.to(device),
            self.ids.to(device),
            self.attention.to(device),
        )


class AlignmentPairs(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    def __init__(self, root: Path, pairs: MatchedSet, tokens: WordPieces, protocol: Protocol):
        self.root = root
        self.pairs = pairs
        self.tokens = tokens
        self.protocol = protocol

    def __len__(self) -> int:
        return len(self.pairs.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        row = self.pairs.rows[index]
        exam = Examination.open(relative_file(self.root, row.volume))
        crop = exam.crop(self.protocol, Condition.STANDARD)
        text = self.tokens.encode(row.passage)
        return crop.channels, crop.available, text.ids, text.mask

    def batch(self, indices: Sequence[int]) -> Batch:
        if len(indices) < 2 or len(set(indices)) != len(indices):
            raise ValueError("Contrastive batch needs distinct lesions and in-batch negatives")
        rows = [self[index] for index in indices]
        return Batch(*(torch.stack(column) for column in zip(*rows, strict=True)))


def epoch_batches(count: int, size: int, generator: torch.Generator) -> Iterator[list[int]]:
    if min(count, size) < 2:
        raise ValueError("Alignment requires at least two pairs per site and batch")
    order = torch.randperm(count, generator=generator).tolist()
    batches = [order[i : i + size] for i in range(0, count, size)]
    if len(batches[-1]) == 1:
        if len(batches[-2]) >= 3:
            batches[-1].insert(0, batches[-2].pop())
        else:
            batches[-2].extend(batches.pop())
    yield from batches
