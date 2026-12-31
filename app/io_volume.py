"""Read a CT (or any scalar volume) as a voxel array in physical millimeters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk


@dataclass
class Volume:
    """Scalar volume.

    ``array`` is indexed [k, j, i] = [z, y, x], which is what SimpleITK returns.
    ``spacing`` and ``origin`` are (x, y, z) in millimeters.
    ``direction`` maps index offsets into physical space:
    physical = origin + direction @ (index * spacing).
    """

    array: np.ndarray
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]
    direction: np.ndarray

    @property
    def size_xyz(self) -> tuple[int, int, int]:
        depth, height, width = self.array.shape
        return width, height, depth


def load_volume(path: str) -> Volume:
    source = Path(path)
    if source.is_dir():
        image = _read_dicom_directory(source)
    else:
        image = sitk.ReadImage(str(source))
    array = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
    if array.ndim != 3:
        raise ValueError(f"{source} is not a 3D volume (dimensions: {array.ndim}).")
    direction = np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    return Volume(
        array=array,
        spacing=tuple(float(value) for value in image.GetSpacing()),
        origin=tuple(float(value) for value in image.GetOrigin()),
        direction=direction,
    )


def downsample_volume(volume: Volume, max_edge: int = 256) -> tuple[Volume, int]:
    """Stride the grid so the longest side is at most ``max_edge`` voxels.

    Voxel (0, 0, 0) stays on the same physical point. Spacing grows by the
    stride. The thesis downsampled 512³ scans toward 256³ before surface
    extraction so ICP stayed interactive.
    """

    depth, height, width = volume.array.shape
    factor = max(1, int(np.ceil(max(width, height, depth) / max_edge)))
    if factor == 1:
        return volume, 1
    reduced = Volume(
        array=np.ascontiguousarray(volume.array[::factor, ::factor, ::factor]),
        spacing=tuple(float(value) * factor for value in volume.spacing),
        origin=volume.origin,
        direction=volume.direction.copy(),
    )
    return reduced, factor


def default_isovalue(array: np.ndarray) -> float:
    low = float(np.min(array))
    high = float(np.max(array))
    if low <= -300.0 <= high and low < -500.0 and high > 0.0:
        return -300.0
    return float(np.quantile(array, 0.35))


def default_window_level(array: np.ndarray) -> tuple[float, float]:
    low = float(np.min(array))
    high = float(np.max(array))
    if low < -500.0 and high > 200.0:
        return 90.0, 40.0
    return max(high - low, 1.0), (high + low) / 2.0


def _read_dicom_directory(folder: Path) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    series_ids = list(reader.GetGDCMSeriesIDs(str(folder)) or [])
    if not series_ids:
        raise ValueError(f"No DICOM series found in {folder}.")
    series_ids.sort(key=lambda series_id: len(reader.GetGDCMSeriesFileNames(str(folder), series_id)), reverse=True)
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(folder), series_ids[0]))
    return reader.Execute()
