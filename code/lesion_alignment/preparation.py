from __future__ import annotations

import argparse
import json
import math
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .artifacts import atomic_target
from .geometry import Examination, Image
from .registry import relative_file

PIXEL_TYPES = {
    "MET_CHAR": "i1",
    "MET_UCHAR": "u1",
    "MET_SHORT": "i2",
    "MET_USHORT": "u2",
    "MET_INT": "i4",
    "MET_UINT": "u4",
    "MET_FLOAT": "f4",
    "MET_DOUBLE": "f8",
}


def read_header(stream: BinaryIO) -> dict[str, str]:
    fields: dict[str, str] = {}
    consumed = 0
    while True:
        line = stream.readline(65537)
        consumed += len(line)
        if not line or len(line) > 65536 or consumed > 1048576:
            raise ValueError("Incomplete or oversized MetaImage header")
        decoded = line.decode("ascii").strip()
        if not decoded or decoded.startswith(chr(35)):
            continue
        name, separator, value = decoded.partition("=")
        if not separator:
            raise ValueError("Malformed MetaImage field")
        name, value = name.strip(), value.strip()
        if name in fields or not name or not value:
            raise ValueError("Empty or repeated MetaImage field")
        fields[name] = value
        if name == "ElementDataFile":
            return fields


def array_field(
    header: Mapping[str, str], keys: Sequence[str], fallback: Sequence[float]
) -> NDArray[np.float64]:
    matches = [k for k in keys if k in header]
    if len(matches) > 1:
        raise ValueError("Ambiguous image geometry")
    result = np.asarray([float(v) for v in header[matches[0]].split()] if matches else fallback)
    if len(result) != len(fallback) or not np.isfinite(result).all():
        raise ValueError("Invalid image geometry values")
    return result.astype(np.float64)


def bool_field(header: Mapping[str, str], key: str, default: bool) -> bool:
    if key not in header:
        return default
    value = header[key].lower()
    if value not in ("true", "false"):
        raise ValueError("Invalid MetaImage binary flag")
    return value == "true"


@dataclass(frozen=True)
class MetaVolume:
    fields: Mapping[str, str]
    shape: tuple[int, int, int]
    dtype: np.dtype[np.generic]
    affine: NDArray[np.float64]

    @classmethod
    def parse(cls, header: dict[str, str]) -> MetaVolume:
        if header.get("ObjectType", "Image") != "Image" or header.get("NDims") != "3":
            raise ValueError("Expected a three-dimensional MetaImage")
        if header.get("ElementNumberOfChannels", "1") != "1" or not bool_field(
            header, "BinaryData", True
        ):
            raise ValueError("Expected binary scalar sequence data")
        dims = tuple(int(v) for v in header["DimSize"].split())
        if len(dims) != 3 or min(dims) < 1:
            raise ValueError("Invalid native voxel counts")
        kind = PIXEL_TYPES.get(header["ElementType"])
        if kind is None:
            raise ValueError("Unsupported native voxel type")
        big = bool_field(
            header, "BinaryDataByteOrderMSB", bool_field(header, "ElementByteOrderMSB", False)
        )
        dtype = np.dtype((">" if big else "<") + kind)
        if "ElementSpacing" in header:
            spacing = array_field(header, ["ElementSpacing"], [1, 1, 1])
        else:
            spacing = array_field(header, ["ElementSize"], [1, 1, 1])
        if np.any(spacing <= 0):
            raise ValueError("Voxel spacing must be positive")
        origin = array_field(header, ["Offset", "Origin", "Position"], [0, 0, 0])
        entries = array_field(
            header, ["TransformMatrix", "Orientation", "Rotation"], np.eye(3).ravel().tolist()
        )
        direction = entries.reshape(3, 3, order="F")
        if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5):
            raise ValueError("Invalid direction cosines")
        affine = np.eye(4)
        affine[:3, :3] = (direction @ np.diag(spacing))[:, ::-1]
        affine[:3, 3] = origin
        return cls(header, (dims[2], dims[1], dims[0]), dtype, affine)

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize

    def payload(self, stream: BinaryIO, local: bool) -> Image:
        offset = int(self.fields.get("HeaderSize", "0"))
        compressed = bool_field(self.fields, "CompressedData", False)
        start = stream.tell()
        stream.seek(0, 2)
        stop = stream.tell()
        if offset == -1 and not local and not compressed:
            start = stop - self.nbytes
        elif offset >= 0:
            start += offset
        else:
            raise ValueError("Unsupported binary offset")
        if start < 0 or start > stop:
            raise ValueError("Invalid binary offset")
        stream.seek(start)
        if compressed:
            count = int(self.fields.get("CompressedDataSize", str(stop - start)))
            if count != stop - start or count <= 0:
                raise ValueError("Invalid compressed payload length")
            decoder = zlib.decompressobj()
            raw = decoder.decompress(stream.read(count), self.nbytes + 1)
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise ValueError("Incomplete or concatenated compression stream")
        else:
            if stop - start != self.nbytes:
                raise ValueError("Image size differs from native dimensions")
            raw = stream.read(self.nbytes)
        if len(raw) != self.nbytes:
            raise ValueError("Unexpected number of native voxels")
        voxels = np.frombuffer(raw, dtype=self.dtype).reshape(self.shape)
        return Image.from_arrays(voxels, self.affine)


def read_volume(path: Path) -> Image:
    with path.open("rb") as stream:
        meta = MetaVolume.parse(read_header(stream))
        target = meta.fields["ElementDataFile"]
        if target == "LOCAL":
            return meta.payload(stream, True)
        external = relative_file(path.parent, target)
    with external.open("rb") as stream:
        return meta.payload(stream, False)


def build_examination(specification: Path, output: Path) -> None:
    raw = json.loads(specification.read_text(encoding="utf-8"))
    if not {"mask", "center_xyz_mm", "t2"} <= set(raw) or set(raw) - {
        "mask",
        "center_xyz_mm",
        "b_value",
        *Examination.sequences,
    }:
        raise ValueError("Unexpected native series manifest fields")
    if ("dwi" in raw) != ("b_value" in raw) or ("dwi" in raw and raw["b_value"] != 800):
        raise ValueError("Native DWI requires its measured b=800 value")
    images = {}
    for key in Examination.sequences:
        if key in raw:
            images[key] = read_volume(relative_file(specification.parent, raw[key]))
    mask = read_volume(relative_file(specification.parent, raw["mask"]))
    centre = np.asarray(raw["center_xyz_mm"], dtype=np.float64)
    exam = Examination(images, mask, centre)
    arrays: dict[str, NDArray[np.generic]] = {
        "mask": exam.mask.values.astype(np.uint8),
        "mask_affine": exam.mask.grid.affine,
        "center_xyz_mm": exam.center,
    }
    for name, img in exam.images.items():
        arrays[name] = img.values
        arrays[name + "_affine"] = img.grid.affine
    if "dwi" in raw:
        arrays["b_value"] = np.array(raw["b_value"], dtype=np.int32)
    with atomic_target(output) as tmp:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, allow_pickle=False, **arrays)
        Examination.open(tmp)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="prepare-lesion")
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    build_examination(args.series, args.output)


if __name__ == "__main__":
    main()
