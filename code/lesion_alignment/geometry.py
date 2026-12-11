from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.ndimage import affine_transform, gaussian_filter, shift
from torch import Tensor

from .settings import Protocol

FloatArray = NDArray[np.float64]
Volume = NDArray[np.float32]


class Condition(StrEnum):
    STANDARD = "reference"
    NO_DIFFUSION = "missing_diffusion"
    NO_CONTRAST = "missing_contrast"
    MOTION = "motion_2mm"
    COARSE = "inplane_20pct"
    RAW = "without_normalization"


@dataclass(frozen=True)
class Grid:
    affine: FloatArray
    shape: tuple[int, int, int]

    def __post_init__(self) -> None:
        if self.affine.shape != (4, 4) or not np.isfinite(self.affine).all():
            raise ValueError("Invalid voxel-to-world matrix")
        if not np.allclose(self.affine[3], [0, 0, 0, 1]):
            raise ValueError("Expected affine coordinates")
        if abs(np.linalg.det(self.affine[:3, :3])) <= 1e-9:
            raise ValueError("Degenerate voxel coordinates")
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError("Expected a nonempty three-dimensional grid")

    @classmethod
    def centered(cls, center: FloatArray, protocol: Protocol) -> Grid:
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Expected a physical lesion centre")
        axes = np.diag(protocol.spacing_zyx[::-1])[:, ::-1]
        affine = np.eye(4)
        affine[:3, :3] = axes
        affine[:3, 3] = center - axes @ ((np.asarray(protocol.crop_zyx) - 1) / 2)
        return cls(affine, protocol.crop_zyx)

    def sample(self, values: Volume, target: Grid, order: int) -> Volume:
        if values.shape != self.shape:
            raise ValueError("Volume shape differs from its grid")
        target_to_source = np.linalg.solve(self.affine, target.affine)
        return np.asarray(
            affine_transform(
                values,
                target_to_source[:3, :3],
                offset=target_to_source[:3, 3],
                output_shape=target.shape,
                order=order,
                mode="constant",
                cval=0.0,
                prefilter=False,
            ),
            dtype=np.float32,
        )


@dataclass(frozen=True)
class Image:
    values: Volume
    grid: Grid

    @classmethod
    def from_arrays(cls, values: NDArray[np.generic], affine: NDArray[np.generic]) -> Image:
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim != 3 or not np.isfinite(arr).all():
            raise ValueError("Sequence requires a finite three-dimensional array")
        grid = Grid(
            np.asarray(affine, dtype=np.float64), (arr.shape[0], arr.shape[1], arr.shape[2])
        )
        return cls(arr, grid)

    def normalize(self, mask: Image) -> Image:
        local = mask.grid.sample(mask.values, self.grid, 0) > 0.5
        if local.sum() < 2:
            raise ValueError("Prostate mask has insufficient overlap with sequence")
        voxels = self.values[local]
        dev = float(voxels.std(dtype=np.float64))
        mean = float(voxels.mean(dtype=np.float64))
        if dev < 1e-8:
            raise ValueError("Constant intensity inside prostate")
        return Image(np.asarray((self.values - mean) / dev, dtype=np.float32), self.grid)


@dataclass(frozen=True)
class Crop:
    channels: Tensor
    available: Tensor
    substituted: bool


class Examination:
    sequences = ("t2", "dwi", "adc", "dce")

    def __init__(self, images: dict[str, Image], mask: Image, center: FloatArray):
        if "t2" not in images:
            raise ValueError("T2 is required")
        if not np.isin(mask.values, (0, 1)).all() or not mask.values.any():
            raise ValueError("Expected a nonempty binary prostate mask")
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Invalid lesion centre")
        index = np.rint(np.linalg.solve(mask.grid.affine, np.append(center, 1))[:3]).astype(int)
        if (
            np.any(index < 0)
            or np.any(index >= np.array(mask.grid.shape))
            or not mask.values[tuple(index)]
        ):
            raise ValueError("Lesion centre is outside the prostate mask")
        self.images = images
        self.mask = mask
        self.center = center

    @classmethod
    def open(cls, path: Path) -> Examination:
        with np.load(path, allow_pickle=False) as archive:
            names = set(archive.files)
            mandatory = {"t2", "t2_affine", "mask", "mask_affine", "center_xyz_mm"}
            allowed = (
                mandatory | {"b_value"} | {k for s in cls.sequences for k in (s, s + "_affine")}
            )
            if not mandatory <= names or names - allowed:
                raise ValueError("Unexpected fields in local examination")
            if ("dwi" in names) != ("b_value" in names):
                raise ValueError("DWI must carry its acquisition b value")
            if "dwi" in names and float(archive["b_value"].item()) != 800:
                raise ValueError("Expected the b=800 diffusion series")
            images: dict[str, Image] = {}
            for key in cls.sequences:
                if (key in names) != (key + "_affine" in names):
                    raise ValueError("A sequence is missing its geometry")
                if key in names:
                    images[key] = Image.from_arrays(archive[key], archive[key + "_affine"])
            mask = Image.from_arrays(archive["mask"], archive["mask_affine"])
            center = np.asarray(archive["center_xyz_mm"], dtype=np.float64)
        return cls(images, mask, center)

    def crop(self, protocol: Protocol, condition: Condition = Condition.STANDARD) -> Crop:
        target = Grid.centered(self.center, protocol)
        sources = set(self.images)
        diffusion = {"dwi", "adc"}
        if not diffusion <= sources or condition == Condition.NO_DIFFUSION:
            sources -= diffusion
        if condition == Condition.NO_CONTRAST:
            sources.discard("dce")
        if not diffusion <= sources and "dce" not in sources:
            raise ValueError("Missing both diffusion and contrast substitute")
        channels: list[Volume] = []
        for key in self.sequences:
            if key not in sources:
                channels.append(np.zeros(target.shape, dtype=np.float32))
                continue
            image = self.images[key]
            if condition != Condition.RAW:
                image = image.normalize(self.mask)
            volume = image.grid.sample(image.values, target, 1)
            if condition == Condition.MOTION and key in diffusion:
                volume = shift(
                    volume, (0, 0, 2 / protocol.spacing_zyx[2]), order=1, prefilter=False
                )
            if condition == Condition.COARSE:
                volume = coarsen_inplane(volume, 0.8)
            channels.append(volume)
        return Crop(
            torch.from_numpy(np.stack(channels)),
            torch.tensor([s in sources for s in self.sequences]),
            not diffusion <= sources,
        )


def coarsen_inplane(volume: Volume, fraction: float) -> Volume:
    if not 0 < fraction < 1 or volume.ndim != 3:
        raise ValueError("Invalid in-plane sampling fraction")
    depth, height, width = volume.shape
    coarse = (depth, max(1, round(height * fraction)), max(1, round(width * fraction)))
    if min(coarse[1:]) < 2:
        raise ValueError("In-plane field too small to reduce sampling")
    scale = np.array([1, (height - 1) / (coarse[1] - 1), (width - 1) / (coarse[2] - 1)])
    smooth = gaussian_filter(volume, (0, (scale[1] - 1) / 2, (scale[2] - 1) / 2))
    low = affine_transform(smooth, np.diag(scale), output_shape=coarse, order=1, mode="nearest")
    return np.asarray(
        affine_transform(
            low, np.diag(1 / scale), output_shape=volume.shape, order=1, mode="nearest"
        ),
        dtype=np.float32,
    )


def sequence_frequency(crops: Sequence[Crop]) -> dict[str, int]:
    if not crops:
        raise ValueError("At least one crop is required")
    available = torch.stack([x.available for x in crops]).sum(0)
    return {s: int(available[i]) for i, s in enumerate(Examination.sequences)}
