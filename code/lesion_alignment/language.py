from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import torch
from torch import Tensor

DEFAULT_ZONES = {
    "peripheral": ("peripheral zone", "peripheral gland", "pz"),
    "transition": ("transition zone", "transitional zone", "tz"),
    "central": ("central zone", "cz"),
}
DEFAULT_SIDES = {"left": ("left", "lt"), "right": ("right", "rt"), "midline": ("midline", "median")}
DEFAULT_FINDINGS = (
    "restricted diffusion",
    "restriction",
    "low signal",
    "low t2",
    "hypointense",
    "hypointensity",
    "inflammation",
    "inflammatory",
    "granulomatous",
    "oedema",
    "edema",
    "distorted architecture",
    "enhancement",
    "malakoplakia",
    "prostatitis",
)
LEVELS = ("apex", "apical", "base", "basal", "midgland", "mid gland")
SENTENCES = re.compile(r"(?<!\d)[.!?]+(?=\s|$)|(?<=\d)\.(?!\d)(?=\s|$)|[;\n]+")
LEXEMES = re.compile(r"[^\W_]+|[^\w\s]", re.UNICODE)


def normal_words(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", folded))


def phrase_pattern(phrases: Iterable[str]) -> re.Pattern[str]:
    values = sorted({normal_words(p) for p in phrases}, key=len, reverse=True)
    if not values or "" in values:
        raise ValueError("Empty finding dictionary entry")
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(p) for p in values) + r")(?!\w)")


@dataclass(frozen=True)
class Passage:
    text: str
    indices: tuple[int, ...]

    @property
    def matched(self) -> bool:
        return bool(self.indices)


class LocalMatcher:
    def __init__(
        self,
        zones: Mapping[str, tuple[str, ...]] = DEFAULT_ZONES,
        sides: Mapping[str, tuple[str, ...]] = DEFAULT_SIDES,
        findings: Iterable[str] = DEFAULT_FINDINGS,
    ):
        self.zones = {k: phrase_pattern(v) for k, v in zones.items()}
        self.sides = {k: phrase_pattern(v) for k, v in sides.items()}
        self.findings = phrase_pattern(findings)
        self.level = phrase_pattern(LEVELS)

    def match(self, report: str, side: str, zone: str) -> Passage:
        if side not in self.sides or zone not in self.zones:
            raise ValueError("Unsupported anatomical term")
        selected: list[str] = []
        indices: list[int] = []
        sentences = [x.strip() for x in SENTENCES.split(report) if x.strip()]
        for i, sentence in enumerate(sentences):
            words = normal_words(sentence)
            if not self.findings.search(words):
                continue
            side_hits = [k for k, p in self.sides.items() for _ in p.finditer(words)]
            zone_hits = [k for k, p in self.zones.items() for _ in p.finditer(words)]
            if side_hits != [side] or zone_hits != [zone]:
                continue
            if len(self.level.findall(words)) > 1 or re.search(
                r"\b(bilateral|multifocal|another|second)\b", words
            ):
                continue
            selected.append(sentence)
            indices.append(i)
        return Passage(" ".join(" ".join(selected).split()[:256]), tuple(indices))


@dataclass(frozen=True)
class Tokens:
    ids: Tensor
    mask: Tensor


class WordPieces:
    required = ("[PAD]", "[UNK]", "[CLS]", "[SEP]")

    def __init__(self, vocabulary: list[str], limit: int):
        if len(vocabulary) != len(set(vocabulary)) or "" in vocabulary:
            raise ValueError("Vocabulary contains duplicate or empty pieces")
        self.index = {word: i for i, word in enumerate(vocabulary)}
        if not all(s in self.index for s in self.required):
            raise ValueError("Vocabulary lacks boundary or padding pieces")
        if limit < 2:
            raise ValueError("Token limit cannot hold both boundaries")
        self.limit = limit
        self.digest = hashlib.sha256("\n".join(vocabulary).encode()).hexdigest()

    @classmethod
    def read(cls, path: Path, limit: int) -> WordPieces:
        return cls(path.read_text(encoding="utf-8").splitlines(), limit)

    def segment(self, token: str) -> list[int]:
        unknown = self.index["[UNK]"]
        if len(token) > 100:
            return [unknown]
        pieces: list[int] = []
        start = 0
        while start < len(token):
            for end in range(len(token), start, -1):
                part = token[start:end] if start == 0 else "##" + token[start:end]
                if part in self.index:
                    pieces.append(self.index[part])
                    start = end
                    break
            else:
                return [unknown]
        return pieces

    def encode(self, text: str) -> Tokens:
        normalized = unicodedata.normalize("NFKC", text).casefold()
        body: list[int] = []
        for token in LEXEMES.findall(normalized):
            body.extend(self.segment(token))
            if len(body) >= self.limit - 2:
                break
        ids = [self.index["[CLS]"], *body[: self.limit - 2], self.index["[SEP]"]]
        used = len(ids)
        ids.extend([self.index["[PAD]"]] * (self.limit - used))
        return Tokens(torch.tensor(ids, dtype=torch.long), torch.arange(self.limit) < used)
