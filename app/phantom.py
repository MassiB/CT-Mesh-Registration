"""Synthetic CT and a rigidly moved copy of its skin, so the app can be tried with no files."""

from __future__ import annotations

import numpy as np

from app.io_volume import Volume
from app.io_mesh import transform_polydata
from app.surface import extract_isosurface


def ground_truth_matrix() -> np.ndarray:
    """Moves the CT skin onto the phantom mesh."""

    rotation = _rotation(20.0, -35.0, 50.0)
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.array([22.0, -14.0, 9.0])
    return matrix


def make_phantom(isovalue: float = -300.0):
    volume = _ellipsoid_volume()
    surface = extract_isosurface(volume, isovalue)
    if surface.GetNumberOfPoints() == 0:
        raise RuntimeError("Phantom isosurface is empty.")
    mesh = transform_polydata(surface, ground_truth_matrix())
    return volume, mesh, ground_truth_matrix(), surface


def _ellipsoid_volume() -> Volume:
    spacing = 1.0
    radii = np.array([40.0, 25.0, 18.0])
    margin = 6.0
    axes = [
        np.arange(-radius - margin, radius + margin + spacing * 0.5, spacing, dtype=np.float64)
        for radius in radii
    ]
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    body = (xx / radii[0]) ** 2 + (yy / radii[1]) ** 2 + (zz / radii[2]) ** 2 <= 1.0
    # Off-axis bump so a 180° flip is not an equally good match.
    bump = (xx - 28.0) ** 2 + (yy - 14.0) ** 2 + (zz - 8.0) ** 2 <= 8.0 ** 2
    core = (xx / 12.0) ** 2 + (yy / 8.0) ** 2 + (zz / 8.0) ** 2 <= 1.0
    array = np.full(xx.shape, -1000.0, dtype=np.float32)
    array[body | bump] = 40.0
    array[core] = 700.0
    origin = (float(axes[0][0]), float(axes[1][0]), float(axes[2][0]))
    return Volume(
        array=array,
        spacing=(spacing, spacing, spacing),
        origin=origin,
        direction=np.eye(3),
    )


def _rotation(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx_deg, ry_deg, rz_deg])
    rotation_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(rx), -np.sin(rx)], [0.0, np.sin(rx), np.cos(rx)]]
    )
    rotation_y = np.array(
        [[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]]
    )
    rotation_z = np.array(
        [[np.cos(rz), -np.sin(rz), 0.0], [np.sin(rz), np.cos(rz), 0.0], [0.0, 0.0, 1.0]]
    )
    return rotation_z @ rotation_y @ rotation_x
