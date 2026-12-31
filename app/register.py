"""Rigid surface registration: landmark or PCA initialization, then trimmed point-to-plane ICP.

A mesh has no Hounsfield intensities, so mutual information (the thesis method
for PET against CT) does not apply. The 2014 program extracted a Marching
Cubes surface and ran Iterative Closest Point. This is that pipeline, with a
point-to-plane residual and a trim on distant pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import open3d as o3d

SAMPLE_COUNT = 12000


@dataclass
class RegistrationResult:
    matrix: np.ndarray
    residuals: list[float]
    fitness: float
    inlier_rmse: float


def apply_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    flat = np.atleast_2d(values)
    moved = flat @ matrix[:3, :3].T + matrix[:3, 3]
    if values.ndim == 1:
        return moved[0]
    return moved


def rms_radius(points: np.ndarray) -> float:
    centered = points - points.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))


def umeyama(source: np.ndarray, target: np.ndarray, with_scale: bool = False) -> np.ndarray:
    """Least-squares rigid (or similarity) map from ``source`` points onto ``target``."""

    if len(source) < 3 or len(source) != len(target):
        raise ValueError("A landmark initialization needs at least 3 corresponding points.")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    left, singular_values, right_t = np.linalg.svd(covariance)
    sign = np.eye(3)
    if np.linalg.det(left) * np.linalg.det(right_t) < 0:
        sign[2, 2] = -1.0
    rotation = left @ sign @ right_t
    if with_scale:
        variance = float(np.sum(source_centered * source_centered) / len(source))
        scale = float(np.sum(singular_values * np.diag(sign)) / variance) if variance > 0 else 1.0
    else:
        scale = 1.0
    translation = target_mean - scale * rotation @ source_mean
    matrix = np.eye(4)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = translation
    return matrix


def composition_error(estimated: np.ndarray, mesh_from_ct: np.ndarray) -> tuple[float, float]:
    """Rotation (degrees) and translation (mm) of ``estimated @ mesh_from_ct`` away from identity.

    ``mesh_from_ct`` moves the CT surface onto the mesh.
    ``estimated`` should move that mesh back onto the CT.
    """

    composed = estimated @ mesh_from_ct
    return _rotation_degrees(composed[:3, :3]), float(np.linalg.norm(composed[:3, 3]))


def mean_nearest_distance(source: np.ndarray, target: np.ndarray) -> float:
    if len(source) == 0 or len(target) == 0:
        return float("inf")
    tree = o3d.geometry.KDTreeFlann(_cloud(np.ascontiguousarray(target, dtype=np.float64), None))
    total = 0.0
    for point in np.ascontiguousarray(source, dtype=np.float64):
        _count, _index, dist2 = tree.search_knn_vector_3d(point, 1)
        if dist2:
            total += float(dist2[0]) ** 0.5
    return total / len(source)


def register_points(
    source: np.ndarray,
    target: np.ndarray,
    source_normals: np.ndarray | None = None,
    target_normals: np.ndarray | None = None,
    init: np.ndarray | None = None,
    max_iteration: int = 40,
    max_distance: float = 20.0,
    with_scale: bool = False,
    sample_count: int = SAMPLE_COUNT,
    on_iteration: Callable[[int, float], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> RegistrationResult:
    if len(source) < 6 or len(target) < 6:
        raise ValueError("Both the mesh and the CT surface need at least 6 points.")
    if max_distance <= 0:
        raise ValueError("Trim distance must be positive.")

    generator = np.random.default_rng(0)
    source_points, _source_normals = _sample(source, source_normals, sample_count, generator)
    target_points, target_normals = _sample(target, target_normals, sample_count, generator)
    if target_normals is None:
        target_normals = _estimate_normals(target_points)
    else:
        target_normals = _orient_outward(target_points, target_normals)

    if init is None:
        init = _automatic_init(source_points, target_points, with_scale=with_scale)
    else:
        init = np.array(init, dtype=np.float64, copy=True)

    probe_source = source_points[:: max(1, len(source_points) // 800)][:800]
    probe_target = target_points[:: max(1, len(target_points) // 5000)][:5000]

    def distance_of(matrix: np.ndarray) -> float:
        return mean_nearest_distance(apply_points(matrix, probe_source), probe_target)

    current = init
    initial_distance = distance_of(current)
    residuals = [initial_distance]
    history = [(current.copy(), initial_distance)]
    if on_iteration is not None:
        on_iteration(0, initial_distance)

    stages = _distance_stages(initial_distance, max_distance, max_iteration)
    target_cloud = _cloud(target_points, target_normals)
    source_cloud = _cloud(source_points, None)

    for stage_distance, iterations in stages:
        if should_stop is not None and should_stop():
            break
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane(
            o3d.pipelines.registration.TukeyLoss(k=float(stage_distance))
        )
        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-6,
            relative_rmse=1e-6,
            max_iteration=int(iterations),
        )
        result = o3d.pipelines.registration.registration_icp(
            source_cloud,
            target_cloud,
            float(stage_distance),
            current,
            estimation,
            criteria,
        )
        updated = np.asarray(result.transformation, dtype=np.float64)
        if result.fitness <= 0.0 or not np.isfinite(updated).all():
            break
        current = updated
        step_distance = distance_of(current)
        residuals.append(step_distance)
        history.append((current.copy(), step_distance))
        if on_iteration is not None:
            on_iteration(len(residuals) - 1, step_distance)

    best_index = min(range(len(history)), key=lambda index: history[index][1])
    best_matrix, best_distance = history[best_index]
    residuals = residuals[: best_index + 1]
    fitness, inlier_rmse = _inlier_stats(
        source_cloud, target_cloud, best_matrix, max_distance
    )
    return RegistrationResult(
        matrix=best_matrix,
        residuals=residuals,
        fitness=fitness,
        inlier_rmse=inlier_rmse if fitness > 0 else best_distance,
    )


def _automatic_init(source: np.ndarray, target: np.ndarray, with_scale: bool) -> np.ndarray:
    if not with_scale:
        return _pca_rigid(source, target)
    source_radius = rms_radius(source)
    target_radius = rms_radius(target)
    scale = 1.0 if source_radius == 0 else target_radius / source_radius
    center = source.mean(axis=0)
    scale_matrix = np.eye(4)
    scale_matrix[:3, :3] = scale * np.eye(3)
    scale_matrix[:3, 3] = center - scale * center
    scaled = apply_points(scale_matrix, source)
    return _pca_rigid(scaled, target) @ scale_matrix


def _pca_rigid(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_center, source_axes = _principal_axes(source)
    target_center, target_axes = _principal_axes(target)
    best_matrix = np.eye(4)
    best_score = float("inf")
    probe_source = source[:: max(1, len(source) // 1500)][:1500]
    probe_target = target[:: max(1, len(target) // 4000)][:4000]
    for signs in ((1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)):
        rotation = target_axes @ np.diag(signs) @ source_axes.T
        if np.linalg.det(rotation) < 0:
            continue
        translation = target_center - rotation @ source_center
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = translation
        score = mean_nearest_distance(apply_points(matrix, probe_source), probe_target)
        if score < best_score:
            best_score = score
            best_matrix = matrix
    return best_matrix


def _principal_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    centered = points - center
    _eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
    order = np.argsort(_eigenvalues)[::-1]
    axes = eigenvectors[:, order]
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1.0
    return center, axes


def _distance_stages(initial_distance: float, max_distance: float, max_iteration: int) -> list[tuple[float, int]]:
    iterations = max(1, int(max_iteration))
    if initial_distance <= max_distance * 1.5:
        return [(float(max_distance), iterations)]
    coarse = max(float(initial_distance) * 1.25, float(max_distance) * 3.0)
    coarse_steps = max(5, iterations // 3)
    fine_steps = max(1, iterations - coarse_steps)
    return [(coarse, coarse_steps), (float(max_distance), fine_steps)]


def _inlier_stats(source, target, matrix: np.ndarray, max_distance: float) -> tuple[float, float]:
    evaluation = o3d.pipelines.registration.evaluate_registration(
        source, target, float(max_distance), matrix
    )
    return float(evaluation.fitness), float(evaluation.inlier_rmse)


def _sample(points, normals, count, generator):
    if len(points) <= count:
        return points, normals
    chosen = generator.choice(len(points), size=count, replace=False)
    sampled_normals = None if normals is None else normals[chosen]
    return points[chosen], sampled_normals


def _cloud(points: np.ndarray, normals: np.ndarray | None) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.ascontiguousarray(points, dtype=np.float64))
    if normals is not None:
        cloud.normals = o3d.utility.Vector3dVector(np.ascontiguousarray(normals, dtype=np.float64))
    return cloud


def _estimate_normals(points: np.ndarray) -> np.ndarray:
    cloud = _cloud(points, None)
    diagonal = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    radius = max(diagonal * 0.05, 1.0)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    return _orient_outward(points, np.asarray(cloud.normals))


def _orient_outward(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    oriented = np.array(normals, dtype=np.float64, copy=True)
    outward = np.sum((points - points.mean(axis=0)) * oriented, axis=1) < 0
    oriented[outward] *= -1.0
    length = np.linalg.norm(oriented, axis=1, keepdims=True)
    length[length == 0] = 1.0
    return oriented / length


def _rotation_degrees(rotation: np.ndarray) -> float:
    # Strip a uniform scale so a similarity matrix still reports its rotation.
    scale = np.cbrt(np.linalg.det(rotation))
    if not np.isfinite(scale) or abs(scale) < 1e-8:
        return 180.0
    pure = rotation / scale
    cosine = float(np.clip((np.trace(pure) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))
