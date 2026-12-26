"""Unit tests for stateless pure-NumPy RGB-D geometry helpers."""
from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("geometry_helpers_under_test", HERE / "geometry_helpers.py")
geometry_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(geometry_helpers)

depth_to_odom = geometry_helpers.depth_to_odom
mask_points_3d = geometry_helpers.mask_points_3d


class TestDepthToOdom(unittest.TestCase):
    """Tests for depth_to_odom backprojection, transforms, invalid depth, and validation."""

    def test_identity_transform_backprojection(self):
        # 2x3 image, fx=100, fy=200, cx=1.0, cy=0.5
        K = np.array([
            [100.0, 0.0, 1.0],
            [0.0, 200.0, 0.5],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        depth_mm = np.array([
            [1000, 2000, 1500],
            [500, 1000, 2000],
        ], dtype=np.uint16)

        pts = depth_to_odom(depth_mm, K, T)
        self.assertEqual(pts.shape, (2, 3, 3))
        self.assertEqual(pts.dtype, np.float64)

        # (v=0, u=0): z=1.0, x=(0-1)*1/100=-0.01, y=(0-0.5)*1/200=-0.0025
        np.testing.assert_allclose(pts[0, 0], [-0.01, -0.0025, 1.0], atol=1e-12)
        # (v=0, u=1): z=2.0, x=(1-1)*2/100=0.0, y=(0-0.5)*2/200=-0.005
        np.testing.assert_allclose(pts[0, 1], [0.0, -0.005, 2.0], atol=1e-12)
        # (v=1, u=2): z=2.0, x=(2-1)*2/100=0.02, y=(1-0.5)*2/200=0.005
        np.testing.assert_allclose(pts[1, 2], [0.02, 0.005, 2.0], atol=1e-12)

    def test_non_identity_rigid_transform(self):
        # Standard optical-to-robot-base rotation (OpenCV +Z forward -> odom +X, +X right -> odom -Y, +Y down -> odom -Z)
        # combined with a yaw rotation and translation.
        K = np.array([
            [400.0, 0.0, 2.0],
            [0.0, 400.0, 1.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        optical = np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ], dtype=np.float64)
        yaw = math.radians(35.0)
        rz = np.array([
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rz @ optical
        T[:3, 3] = [1.25, -0.45, 0.92]

        depth_mm = np.array([
            [1200.0, 1500.0, 1000.0, 800.0],
            [900.0, 1100.0, 2000.0, 1300.0],
            [700.0, 1600.0, 1400.0, 1800.0],
        ], dtype=np.float64)

        pts = depth_to_odom(depth_mm, K, T)
        self.assertEqual(pts.shape, (3, 4, 3))

        # Verify every pixel independently against homogeneous transform.
        for v in range(3):
            for u in range(4):
                z = depth_mm[v, u] * 0.001
                p_cam = np.array([(u - 2.0) * z / 400.0, (v - 1.0) * z / 400.0, z, 1.0])
                expected = (T @ p_cam)[:3]
                np.testing.assert_allclose(pts[v, u], expected, atol=1e-12)

    def test_invalid_depths_produce_nan(self):
        K = np.array([
            [250.0, 0.0, 1.0],
            [0.0, 250.0, 1.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [0.5, -0.2, 1.1]
        depth_mm = np.array([
            [0.0, -100.0, np.nan],
            [np.inf, -np.inf, 1000.0],
        ], dtype=np.float64)

        pts = depth_to_odom(depth_mm, K, T)
        for v, u in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1)):
            self.assertTrue(np.isnan(pts[v, u]).all(), f"expected all-NaN at ({v}, {u})")
        # Valid pixel (v=1, u=2): x=(2-1)*1/250=0.004, y=0, z=1.0 -> shifted by T[:3, 3]
        np.testing.assert_allclose(pts[1, 2], [0.504, -0.2, 2.1], atol=1e-12)

    def test_invalid_inputs_raise_value_error(self):
        K = np.eye(3)
        T = np.eye(4)
        valid_depth = np.full((4, 5), 1000.0)

        with self.assertRaises(ValueError):
            depth_to_odom(np.ones((4, 5, 1)), K, T)
        with self.assertRaises(ValueError):
            depth_to_odom(np.ones((4,)), K, T)
        with self.assertRaises(ValueError):
            depth_to_odom(valid_depth, np.eye(4), T)
        with self.assertRaises(ValueError):
            depth_to_odom(valid_depth, np.array([[0.0, 0.0, 1.0], [0.0, 100.0, 1.0], [0.0, 0.0, 1.0]]), T)
        with self.assertRaises(ValueError):
            depth_to_odom(valid_depth, np.array([[np.nan, 0.0, 1.0], [0.0, 100.0, 1.0], [0.0, 0.0, 1.0]]), T)
        with self.assertRaises(ValueError):
            depth_to_odom(valid_depth, K, np.eye(3))
        bad_T = np.eye(4)
        bad_T[0, 3] = np.inf
        with self.assertRaises(ValueError):
            depth_to_odom(valid_depth, K, bad_T)


class TestMaskPoints3d(unittest.TestCase):
    """Tests for mask_points_3d filtering, empty masks, and dimension validation."""

    def test_filters_non_finite_and_supports_boolean_and_binary_masks(self):
        cloud = np.array([
            [[1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]],
            [[4.0, np.inf, 6.0], [7.0, 8.0, 9.0]],
        ], dtype=np.float64)

        bool_mask = np.array([[True, True], [True, False]], dtype=bool)
        pts = mask_points_3d(cloud, bool_mask)
        self.assertEqual(pts.shape, (1, 3))
        self.assertEqual(pts.dtype, np.float64)
        np.testing.assert_allclose(pts, [[1.0, 2.0, 3.0]])

        bin_mask = np.array([[1, 0], [0, 1]], dtype=np.uint8)
        pts_bin = mask_points_3d(cloud, bin_mask)
        self.assertEqual(pts_bin.shape, (2, 3))
        np.testing.assert_allclose(pts_bin, [[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]])

    def test_empty_mask_and_all_invalid_selection_return_empty_float64(self):
        cloud = np.array([
            [[np.nan, np.nan, np.nan], [1.0, 2.0, 3.0]],
            [[4.0, 5.0, 6.0], [np.inf, 0.0, 0.0]],
        ], dtype=np.float64)

        empty_mask = np.zeros((2, 2), dtype=bool)
        out_empty = mask_points_3d(cloud, empty_mask)
        self.assertEqual(out_empty.shape, (0, 3))
        self.assertEqual(out_empty.dtype, np.float64)

        invalid_only_mask = np.array([[True, False], [False, True]], dtype=bool)
        out_invalid = mask_points_3d(cloud, invalid_only_mask)
        self.assertEqual(out_invalid.shape, (0, 3))
        self.assertEqual(out_invalid.dtype, np.float64)

    def test_mismatched_dimensions_raise_value_error(self):
        cloud = np.zeros((4, 6, 3), dtype=np.float64)

        with self.assertRaises(ValueError):
            mask_points_3d(cloud, np.ones((6, 4), dtype=bool))
        with self.assertRaises(ValueError):
            mask_points_3d(cloud, np.ones((4, 6, 1), dtype=bool))
        with self.assertRaises(ValueError):
            mask_points_3d(np.zeros((4, 6, 2), dtype=np.float64), np.ones((4, 6), dtype=bool))
        with self.assertRaises(ValueError):
            mask_points_3d(np.zeros((4, 6), dtype=np.float64), np.ones((4, 6), dtype=bool))


if __name__ == "__main__":
    unittest.main()
