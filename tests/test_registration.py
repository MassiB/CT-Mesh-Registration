"""The phantom mesh is the CT skin after a known rigid move. Registration must undo it."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.io_mesh import points_and_normals
from app.phantom import make_phantom
from app.register import apply_points, composition_error, mean_nearest_distance, register_points, umeyama


class RegistrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.volume, cls.mesh, cls.truth, cls.surface = make_phantom()

    def test_surface_is_in_millimeters(self):
        points, normals = points_and_normals(self.surface)
        self.assertGreater(len(points), 100)
        self.assertIsNotNone(normals)
        self.assertLess(np.linalg.norm(points.mean(axis=0)), 5.0)

    def test_umeyama_recovers_a_random_rigid_move(self):
        generator = np.random.default_rng(2)
        source = generator.normal(size=(10, 3))
        matrix = self.truth.copy()
        target = apply_points(matrix, source)
        estimated = umeyama(source, target)
        self.assertTrue(np.allclose(estimated, matrix, atol=1e-6))

    def test_three_landmarks_recover_the_phantom(self):
        points, _normals = points_and_normals(self.surface)
        chosen = _spread_triangle(points)
        moved = apply_points(self.truth, chosen)
        estimated = umeyama(moved, chosen)
        angle, shift = composition_error(estimated, self.truth)
        self.assertLess(angle, 1e-4)
        self.assertLess(shift, 1e-4)

    def test_icp_recovers_the_known_transform(self):
        source, source_normals = points_and_normals(self.mesh)
        target, target_normals = points_and_normals(self.surface)
        before = mean_nearest_distance(source[::20], target[::20])
        result = register_points(
            source,
            target,
            source_normals,
            target_normals,
            max_iteration=25,
            max_distance=15.0,
        )
        angle, shift = composition_error(result.matrix, self.truth)
        detail = (
            f"rotation {angle:.3f} deg, translation {shift:.3f} mm, "
            f"residual {result.residuals[-1]:.3f} mm"
        )
        self.assertLess(angle, 2.0, detail)
        self.assertLess(shift, 2.0, detail)
        self.assertGreater(before, 5.0)
        self.assertLess(result.residuals[-1], 1.0)
        self.assertLessEqual(result.residuals[-1], result.residuals[0] + 1e-6)
        self.assertLess(result.residuals[-1], before)

    def test_volume_and_mesh_roundtrip(self):
        import tempfile

        import SimpleITK as sitk

        from app.io_mesh import load_mesh, save_mesh
        from app.io_volume import load_volume

        image = sitk.GetImageFromArray(self.volume.array)
        image.SetSpacing(self.volume.spacing)
        image.SetOrigin(self.volume.origin)
        with tempfile.TemporaryDirectory() as folder:
            volume_path = str(Path(folder) / "phantom.nii.gz")
            mesh_path = str(Path(folder) / "skin.ply")
            sitk.WriteImage(image, volume_path)
            loaded = load_volume(volume_path)
            self.assertEqual(loaded.array.shape, self.volume.array.shape)
            self.assertAlmostEqual(loaded.spacing[0], self.volume.spacing[0])
            self.assertAlmostEqual(loaded.origin[0], self.volume.origin[0])
            save_mesh(self.mesh, mesh_path)
            restored = load_mesh(mesh_path)
        self.assertEqual(restored.GetNumberOfPoints(), self.mesh.GetNumberOfPoints())


def _spread_triangle(points: np.ndarray) -> np.ndarray:
    start = points[0]
    far = points[int(np.argmax(np.linalg.norm(points - start, axis=1)))]
    edge = far - start
    area = np.linalg.norm(np.cross(points - start, edge), axis=1)
    third = points[int(np.argmax(area))]
    return np.vstack([start, far, third])


if __name__ == "__main__":
    unittest.main()
