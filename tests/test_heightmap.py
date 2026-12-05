import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import laspy
import numpy as np
import torch

from laz_to_2dgs_heightmap import load_crop, render_height_map


class HeightMapTests(unittest.TestCase):
    def test_streamed_crop_includes_boundaries_and_recenters(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "points.laz"
            las = laspy.LasData(laspy.LasHeader(point_format=3, version="1.2"))
            las.x = np.array([950, 1000, 1250, 1500, 1550])
            las.y = np.array([1750, 2000, 2000, 2000, 2250])
            las.z = np.arange(5)
            las.write(path)
            with patch("laz_to_2dgs_heightmap.np.random.default_rng") as rng:
                rng.return_value.uniform.return_value = np.array([1250, 2000])
                points, center = load_crop(path, crop_size=500, chunk_size=2)
        np.testing.assert_array_equal(center, [1250, 2000])
        np.testing.assert_array_equal(points, [[-250, 0, 1], [0, 0, 2], [250, 0, 3]])

    def test_random_crop_is_bounded_reproducible_and_independent_of_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "points.laz"
            las = laspy.LasData(laspy.LasHeader(point_format=3, version="1.2"))
            x, y = np.meshgrid(np.arange(0, 1001, 100), np.arange(0, 1001, 100))
            las.x, las.y, las.z = x.flatten(), y.flatten(), np.zeros(x.size)
            las.write(path)
            points, center = load_crop(path, chunk_size=7, seed=42)
            repeated, repeated_center = load_crop(path, chunk_size=100, seed=42)
            _, other_center = load_crop(path, seed=43)
            with self.assertRaisesRegex(ValueError, "does not fit"):
                load_crop(path, crop_size=1001)
        np.testing.assert_array_equal(points, repeated)
        np.testing.assert_array_equal(center, repeated_center)
        self.assertFalse(np.array_equal(center, other_center))
        self.assertFalse(np.array_equal(center, [500, 500]))
        self.assertTrue(np.all(center - 250 >= 0))
        self.assertTrue(np.all(center + 250 <= 1000))
        self.assertTrue(np.all(np.abs(points[:, :2]) <= 250))

    def test_empty_random_roi_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "points.laz"
            las = laspy.LasData(laspy.LasHeader(point_format=3, version="1.2"))
            las.x, las.y, las.z = [0, 1000], [0, 1000], [0, 0]
            las.write(path)
            with self.assertRaisesRegex(ValueError, "contains no points"):
                load_crop(path, seed=42)

    def test_plane_has_correct_elevation_and_masks_background(self):
        height, coverage = render_height_map(
            [[-1.5, 1.5, 1200]], crop_size=4, resolution=4, radius=0.1,
        )
        self.assertEqual(height[0, 0], 1200)
        self.assertAlmostEqual(float(coverage[0, 0]), 0.95, places=6)
        self.assertTrue(np.isnan(height[-1, -1]))

    def test_overlapping_surfels_are_depth_sorted_not_averaged(self):
        height, coverage = render_height_map(
            [[0, 0, 10], [0, 0, 20]], crop_size=1, resolution=1,
            batch_size=1,
        )
        expected_coverage = 0.95 + 0.05 * 0.95
        expected_height = (0.95 * 20 + 0.05 * 0.95 * 10) / expected_coverage
        self.assertAlmostEqual(float(height[0, 0]), expected_height, places=5)
        self.assertAlmostEqual(float(coverage[0, 0]), expected_coverage, places=6)

    def test_tiling_and_batches_match_dense_reference(self):
        points = np.array([[0, 0, 15], [-0.5, 0.5, 20], [0.8, -0.5, 10]])
        axis = (np.arange(5) + 0.5) * 2 / 5 - 1
        xx, yy = np.meshgrid(axis, -axis)
        ordered = points[np.argsort(-points[:, 2])]
        sigma = max(0.35, (2 / 5) / np.sqrt(2))
        distance = (
            (xx[None] - ordered[:, 0, None, None]) ** 2
            + (yy[None] - ordered[:, 1, None, None]) ** 2
        ) / sigma**2
        alpha = 0.95 * np.exp(-distance / 2) * (distance < 9)
        before = np.concatenate((np.ones_like(alpha[:1]), np.cumprod(1 - alpha, axis=0)[:-1]))
        weights = before * alpha
        expected_coverage = weights.sum(0)
        expected_height = (
            (weights * ordered[:, 2, None, None]).sum(0)
            / np.maximum(expected_coverage, 1e-8)
        )
        expected_height[expected_coverage < 0.1] = np.nan
        for tile_size, batch_size in [(5, 3), (2, 1)]:
            height, coverage = render_height_map(
                points, crop_size=2, resolution=5, radius=0.35,
                tile_size=tile_size, batch_size=batch_size,
            )
            np.testing.assert_allclose(height, expected_height, atol=3e-5, equal_nan=True)
            np.testing.assert_allclose(coverage, expected_coverage, atol=2e-6)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple MPS unavailable")
    def test_mps_matches_cpu(self):
        points = [[0, 0, 100], [0.25, 0.25, 110], [-0.75, -0.75, 90]]
        options = dict(crop_size=4, resolution=8, radius=0.3, tile_size=3, batch_size=1)
        cpu = render_height_map(points, device="cpu", **options)
        mps = render_height_map(points, device="mps", **options)
        for expected, actual in zip(cpu, mps):
            np.testing.assert_allclose(actual, expected, atol=3e-5, equal_nan=True)

    def test_empty_or_invalid_inputs_fail_explicitly(self):
        for points in [[], [[0, 0]], [[0, 0, np.nan]]]:
            with self.assertRaises(ValueError):
                render_height_map(points)


if __name__ == "__main__":
    unittest.main()
