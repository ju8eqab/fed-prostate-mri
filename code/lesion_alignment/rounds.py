from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

Ring = NDArray[np.uint32]


@dataclass(frozen=True)
class Field:
    name: str
    shape: tuple[int, ...]
    offset: int
    size: int


class Layout:
    def __init__(self, state: Mapping[str, Tensor]):
        if not state:
            raise ValueError("Empty shared state")
        fields: list[Field] = []
        offset = 0
        for name, value in sorted(state.items()):
            if not value.is_floating_point() or value.numel() == 0:
                raise ValueError("Only nonempty floating parameters may be aggregated")
            fields.append(Field(name, tuple(value.shape), offset, value.numel()))
            offset += value.numel()
        self.fields = tuple(fields)
        self.size = offset
        self.signature = hashlib.sha256(repr(self.fields).encode()).digest()

    def pack(self, state: Mapping[str, Tensor]) -> NDArray[np.float64]:
        if set(state) != {field.name for field in self.fields}:
            raise ValueError("Different state fields in this round")
        vector = np.empty(self.size, dtype=np.float64)
        for field in self.fields:
            tensor = state[field.name]
            if tuple(tensor.shape) != field.shape:
                raise ValueError("Round parameters have inconsistent dimensions")
            flat = tensor.detach().cpu().reshape(-1).double().numpy()
            vector[field.offset : field.offset + field.size] = flat
        if not np.isfinite(vector).all():
            raise ValueError("Nonfinite local parameters")
        return vector

    def unpack(
        self, vector: NDArray[np.float64], reference: Mapping[str, Tensor]
    ) -> dict[str, Tensor]:
        if vector.shape != (self.size,):
            raise ValueError("Aggregate size differs from round layout")
        state: dict[str, Tensor] = {}
        for item in self.fields:
            segment = vector[item.offset : item.offset + item.size].reshape(item.shape)
            state[item.name] = torch.from_numpy(segment).to(reference[item.name]).clone()
        return state


@dataclass(frozen=True)
class Packet:
    site: str
    epoch: int
    context: bytes
    addend: Ring


class RoundSpec:
    def __init__(self, counts: Mapping[str, int], layout: Layout, epoch: int, bits: int = 22):
        if len(counts) < 2 or any(type(v) is not int or v <= 0 for v in counts.values()):
            raise ValueError("At least two contributing hospitals with positive counts required")
        if not 1 <= bits <= 28 or epoch < 0:
            raise ValueError("Invalid fixed point or round index")
        self.sites = tuple(sorted(counts))
        total = sum(counts.values())
        self.weights = {s: counts[s] / total for s in self.sites}
        self.counts = dict(counts)
        self.scale = 1 << bits
        self.layout = layout
        self.epoch = epoch
        description = repr((sorted(counts.items()), epoch, bits)).encode() + layout.signature
        self.context = hashlib.sha256(description).digest()

    @property
    def quantization_bound(self) -> float:
        return len(self.sites) * 0.5 / self.scale

    def mask(
        self, site: str, parameters: Mapping[str, Tensor], pairs: Mapping[str, bytes]
    ) -> Packet:
        if site not in self.weights or set(pairs) != set(self.sites) - {site}:
            raise ValueError("Pairwise state must cover all other round participants")
        scaled = self.layout.pack(parameters) * (self.scale * self.weights[site])
        limit = (2**31 - 1) // len(self.sites)
        if np.max(np.abs(scaled)) > limit - 1:
            raise OverflowError("Weighted addend exceeds the supported signed sum range")
        addend = np.rint(scaled).astype(np.int32).view(np.uint32)
        for peer, material in pairs.items():
            if len(material) < 32:
                raise ValueError("Insufficient pairwise randomness")
            pair = repr(tuple(sorted((site, peer)))).encode()
            digest = hashlib.shake_256(material + self.context + pair)
            mask = np.frombuffer(digest.digest(4 * addend.size), dtype="<u4")
            if site < peer:
                np.add(addend, mask, out=addend)
            else:
                np.subtract(addend, mask, out=addend)
        return Packet(site, self.epoch, self.context, addend)


def local_channels(sites: Sequence[str]) -> dict[str, dict[str, bytes]]:
    if len(set(sites)) != len(sites):
        raise ValueError("Duplicate hospital code")
    result: dict[str, dict[str, bytes]] = {s: {} for s in sites}
    for i, left in enumerate(sites):
        for right in sites[i + 1 :]:
            material = secrets.token_bytes(32)
            result[left][right] = material
            result[right][left] = material
    return result


class MaskedSum:
    def __init__(self, spec: RoundSpec):
        self.spec = spec
        self.seen: set[str] = set()
        self.ring = np.zeros(spec.layout.size, dtype=np.uint32)

    def receive(self, packet: Packet) -> None:
        if packet.context != self.spec.context or packet.epoch != self.spec.epoch:
            raise ValueError("Stale or mismatched round")
        if packet.site not in self.spec.sites or packet.site in self.seen:
            raise ValueError("Unknown or duplicate round contribution")
        if packet.addend.shape != self.ring.shape or packet.addend.dtype != np.uint32:
            raise ValueError("Malformed masked contribution")
        np.add(self.ring, packet.addend, out=self.ring)
        self.seen.add(packet.site)

    def finalize(self, reference: Mapping[str, Tensor]) -> dict[str, Tensor]:
        if self.seen != set(self.spec.sites):
            raise ValueError("Cannot unmask an incomplete round")
        values = self.ring.view(np.int32).astype(np.float64) / self.spec.scale
        return self.spec.layout.unpack(values, reference)
