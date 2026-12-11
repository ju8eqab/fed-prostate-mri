from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pairs import Batch
from .settings import Settings


class VolumeTransformer(nn.Module):
    def __init__(self, settings: Settings):
        super().__init__()
        p, e = settings.protocol, settings.engineering
        self.shape = p.crop_zyx
        self.patches = nn.Conv3d(4, e.image_width, e.patch_zyx, stride=e.patch_zyx)
        count = math.prod(c // s for c, s in zip(p.crop_zyx, e.patch_zyx, strict=True))
        self.position = nn.Parameter(torch.empty(1, count + 1, e.image_width))
        self.cls = nn.Parameter(torch.zeros(1, 1, e.image_width))
        self.sequence_flags = nn.Linear(4, e.image_width, bias=False)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                e.image_width,
                e.image_heads,
                e.image_hidden,
                e.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(e.image_layers)
        )
        self.norm = nn.LayerNorm(e.image_width)
        self.embedding = nn.Linear(e.image_width, p.embedding, bias=False)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, image: Tensor, available: Tensor) -> Tensor:
        if image.ndim != 5 or image.shape[1] != 4 or tuple(image.shape[2:]) != self.shape:
            raise ValueError("Unexpected volume shape")
        if available.dtype != torch.bool or available.shape != image.shape[:2]:
            raise ValueError("Expected sequence presence indicators")
        masked = image * available[:, :, None, None, None].to(image.dtype)
        patches = self.patches(masked).flatten(2).transpose(1, 2)
        first = (
            self.cls.expand(image.shape[0], -1, -1)
            + self.sequence_flags(available.float())[:, None]
        )
        tokens = torch.cat((first, patches), dim=1) + self.position
        for layer in self.layers:
            tokens = layer(tokens)
        return F.normalize(self.embedding(self.norm(tokens[:, 0])), dim=-1)


class ParagraphTransformer(nn.Module):
    def __init__(self, settings: Settings, padding: int):
        super().__init__()
        p, e = settings.protocol, settings.engineering
        self.words = nn.Embedding(e.vocabulary, e.text_width, padding_idx=padding)
        self.positions = nn.Embedding(p.max_tokens, e.text_width)
        self.segments = nn.Embedding(2, e.text_width)
        self.norm = nn.LayerNorm(e.text_width, eps=1e-12)
        self.dropout = nn.Dropout(e.dropout)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                e.text_width,
                e.text_heads,
                e.text_hidden,
                e.dropout,
                activation="gelu",
                layer_norm_eps=1e-12,
                batch_first=True,
            )
            for _ in range(p.text_layers)
        )
        self.projection = nn.Linear(e.text_width, p.embedding, bias=False)

    def forward(self, ids: Tensor, attention: Tensor) -> Tensor:
        if ids.ndim != 2 or attention.shape != ids.shape or attention.dtype != torch.bool:
            raise ValueError("Expected aligned token and attention matrices")
        if ids.shape[1] > self.positions.num_embeddings or not attention[:, 0].all():
            raise ValueError("Invalid clinical paragraph boundaries")
        positions = torch.arange(ids.shape[1], device=ids.device)
        tokens = self.words(ids) + self.positions(positions)[None] + self.segments.weight[0]
        tokens = self.dropout(self.norm(tokens))
        for layer in self.layers:
            tokens = layer(tokens, src_key_padding_mask=~attention)
        return F.normalize(self.projection(tokens[:, 0]), dim=-1)

    def load_clinical(self, path: Path, vocab_digest: str) -> None:
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if bundle.get("vocabulary_sha256") != vocab_digest:
            raise ValueError("Language initialization belongs to a different vocabulary")
        weights = bundle["backbone"]
        template = self.state_dict()
        needed = set(template) - {"projection.weight"}
        if set(weights) != needed or not all(weights[k].shape == template[k].shape for k in needed):
            raise ValueError("Language backbone structure mismatch")
        if not all(torch.isfinite(v).all() for v in weights.values()):
            raise ValueError("Nonfinite language weights")
        self.load_state_dict({**template, **weights}, strict=True)

    def import_bert(self, state: Mapping[str, Tensor]) -> dict[str, Tensor]:
        result: dict[str, Tensor] = {}
        prefix = "bert." if "bert.embeddings.word_embeddings.weight" in state else ""

        def get(key: str) -> Tensor:
            return state[prefix + key].detach().cpu()

        result["words.weight"] = get("embeddings.word_embeddings.weight")
        result["positions.weight"] = get("embeddings.position_embeddings.weight")[
            : self.positions.num_embeddings
        ]
        result["segments.weight"] = get("embeddings.token_type_embeddings.weight")
        for field in ("weight", "bias"):
            result["norm." + field] = get("embeddings.LayerNorm." + field)
        correspondence = {
            "self_attn.out_proj": "attention.output.dense",
            "norm1": "attention.output.LayerNorm",
            "linear1": "intermediate.dense",
            "linear2": "output.dense",
            "norm2": "output.LayerNorm",
        }
        for index in range(len(self.layers)):
            target = f"layers.{index}."
            source = f"encoder.layer.{index}."
            for field in ("weight", "bias"):
                qkv = [
                    get(source + "attention.self." + part + "." + field)
                    for part in ("query", "key", "value")
                ]
                result[target + "self_attn.in_proj_" + field] = torch.cat(qkv)
                for key, old in correspondence.items():
                    result[target + key + "." + field] = get(source + old + "." + field)
        expected = self.state_dict()
        if any(value.shape != expected[key].shape for key, value in result.items()):
            raise ValueError("Incompatible BERT dimensions")
        return result


class AlignedLesions(nn.Module):
    def __init__(self, settings: Settings, padding: int):
        super().__init__()
        self.image = VolumeTransformer(settings)
        self.report = ParagraphTransformer(settings, padding)

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        return self.image(batch.image, batch.available), self.report(batch.ids, batch.attention)

    def counts(self) -> dict[str, int]:
        return {
            name: sum(p.numel() for p in tower.parameters())
            for name, tower in self.named_children()
        }


def symmetric_loss(image: Tensor, report: Tensor, temperature: float) -> Tensor:
    if image.ndim != 2 or image.shape != report.shape or image.shape[0] < 2:
        raise ValueError("InfoNCE needs at least two matched pairs of equal dimension")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive")
    logits = F.normalize(image, dim=-1) @ F.normalize(report, dim=-1).T / temperature
    diagonal = torch.arange(image.shape[0], device=image.device)
    return F.cross_entropy(logits, diagonal) + F.cross_entropy(logits.T, diagonal)


def axes_features(image: Tensor, directions: Tensor) -> Tensor:
    if image.ndim != 2 or directions.shape != (3, image.shape[1]):
        raise ValueError("Three axis vectors must share the image embedding dimension")
    if not torch.isfinite(directions).all() or (directions.norm(dim=1) <= 1e-8).any():
        raise ValueError("Undefined alignment axes")
    unit = F.normalize(image, dim=1)
    return torch.cat((unit, unit @ F.normalize(directions, dim=1).T), dim=1)


def read_axes(path: Path, width: int) -> Tensor:
    axes = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(axes, Tensor) or axes.shape != (3, width):
        raise ValueError("Expected a tensor containing three study axes")
    return axes.to(dtype=torch.float32)
