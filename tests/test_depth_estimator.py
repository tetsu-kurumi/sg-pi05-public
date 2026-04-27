"""Tests for depth estimator (synthetic data, no GPU required)."""

from __future__ import annotations

import numpy as np
import pytest

from sg_pi05.perception.depth_estimator import DepthEstimator


class TestBackprojection:
    """Tests for 3D backprojection (pure geometry, no model needed)."""

    @pytest.fixture
    def camera_intrinsics(self) -> np.ndarray:
        """Simple pinhole camera: fx=fy=500, cx=320, cy=240."""
        return np.array([
            [500.0, 0.0, 320.0],
            [0.0, 500.0, 240.0],
            [0.0, 0.0, 1.0],
        ])

    @pytest.fixture
    def identity_extrinsic(self) -> np.ndarray:
        """Identity transform (camera = base frame)."""
        return np.eye(4)

    def test_backproject_known_point(self, camera_intrinsics: np.ndarray) -> None:
        """Known pixel + depth should map to expected 3D point."""
        H, W = 480, 640
        depth = np.ones((H, W), dtype=np.float32) * 2.0  # 2 meters everywhere
        mask = np.zeros((H, W), dtype=bool)
        # Single pixel at image center (320, 240)
        mask[240, 320] = True

        points = DepthEstimator.backproject_to_3d(depth, camera_intrinsics, mask)
        assert points.shape == (1, 3)
        # At image center with fx=fy=500: x = (320-320)*2/500 = 0, y = (240-240)*2/500 = 0, z = 2
        np.testing.assert_allclose(points[0], [0.0, 0.0, 2.0], atol=1e-6)

    def test_backproject_off_center(self, camera_intrinsics: np.ndarray) -> None:
        """Off-center pixel should have non-zero x, y."""
        H, W = 480, 640
        depth = np.ones((H, W), dtype=np.float32) * 1.0
        mask = np.zeros((H, W), dtype=bool)
        mask[240, 420] = True  # 100 pixels right of center

        points = DepthEstimator.backproject_to_3d(depth, camera_intrinsics, mask)
        # x = (420-320)*1/500 = 0.2, y = 0, z = 1
        np.testing.assert_allclose(points[0], [0.2, 0.0, 1.0], atol=1e-6)

    def test_backproject_multiple_points(self, camera_intrinsics: np.ndarray) -> None:
        """Multiple masked pixels should produce correct number of points."""
        H, W = 480, 640
        depth = np.ones((H, W), dtype=np.float32) * 1.0
        mask = np.zeros((H, W), dtype=bool)
        mask[240, 320] = True
        mask[240, 420] = True
        mask[340, 320] = True

        points = DepthEstimator.backproject_to_3d(depth, camera_intrinsics, mask)
        assert points.shape == (3, 3)

    def test_backproject_empty_mask(self, camera_intrinsics: np.ndarray) -> None:
        """Empty mask should return (0, 3) array."""
        H, W = 480, 640
        depth = np.ones((H, W), dtype=np.float32)
        mask = np.zeros((H, W), dtype=bool)

        points = DepthEstimator.backproject_to_3d(depth, camera_intrinsics, mask)
        assert points.shape == (0, 3)

    def test_centroid_of_uniform_mask(
        self, camera_intrinsics: np.ndarray, identity_extrinsic: np.ndarray
    ) -> None:
        """Centered rectangular mask at uniform depth -> centroid at (0, 0, depth)."""
        H, W = 480, 640
        depth = np.ones((H, W), dtype=np.float32) * 1.5
        mask = np.zeros((H, W), dtype=bool)
        # Symmetric mask around center
        mask[220:260, 300:340] = True

        centroid, bbox_dims = DepthEstimator.compute_object_geometry(
            depth, camera_intrinsics, mask, identity_extrinsic
        )
        assert centroid.shape == (3,)
        assert bbox_dims.shape == (3,)
        # Centroid should be near (0, 0, 1.5)
        np.testing.assert_allclose(centroid[2], 1.5, atol=0.1)
        np.testing.assert_allclose(centroid[0], 0.0, atol=0.15)
        # Bbox dims should be non-negative; z-extent can be 0 at uniform depth
        assert all(d >= 0 for d in bbox_dims)
        # x and y extents should be positive (mask spans multiple pixels)
        assert bbox_dims[0] > 0
        assert bbox_dims[1] > 0

    def test_empty_mask_returns_zeros(
        self, camera_intrinsics: np.ndarray, identity_extrinsic: np.ndarray
    ) -> None:
        """Empty mask should return zero centroid and bbox."""
        H, W = 480, 640
        depth = np.ones((H, W), dtype=np.float32)
        mask = np.zeros((H, W), dtype=bool)

        centroid, bbox_dims = DepthEstimator.compute_object_geometry(
            depth, camera_intrinsics, mask, identity_extrinsic
        )
        np.testing.assert_array_equal(centroid, np.zeros(3))
        np.testing.assert_array_equal(bbox_dims, np.zeros(3))

    def test_bbox_dims_from_known_geometry(
        self, camera_intrinsics: np.ndarray, identity_extrinsic: np.ndarray
    ) -> None:
        """A mask spanning a known pixel region at known depth -> predictable bbox."""
        H, W = 480, 640
        depth = np.ones((H, W), dtype=np.float32) * 1.0
        mask = np.zeros((H, W), dtype=bool)
        # 100x100 pixel region at center at depth 1m
        mask[190:290, 270:370] = True

        centroid, bbox_dims = DepthEstimator.compute_object_geometry(
            depth, camera_intrinsics, mask, identity_extrinsic
        )
        # 100 pixels at fx=500, depth=1: width = 100/500 = 0.2m
        assert bbox_dims[0] > 0.15  # x width
        assert bbox_dims[1] > 0.15  # y height

    def test_extrinsic_transform_applied(self, camera_intrinsics: np.ndarray) -> None:
        """Non-identity extrinsic should transform points to base frame."""
        H, W = 480, 640
        depth = np.ones((H, W), dtype=np.float32) * 1.0
        mask = np.zeros((H, W), dtype=bool)
        mask[240, 320] = True  # center pixel -> (0, 0, 1) in camera frame

        # Translation-only extrinsic: shift 1m in x
        T = np.eye(4)
        T[0, 3] = 1.0

        centroid, _ = DepthEstimator.compute_object_geometry(depth, camera_intrinsics, mask, T)
        # Camera frame point (0, 0, 1) -> base frame (1, 0, 1)
        np.testing.assert_allclose(centroid, [1.0, 0.0, 1.0], atol=1e-6)


class TestMetricScaling:
    """Tests for relative-to-metric depth conversion."""

    def test_metric_scaling_at_anchor(self) -> None:
        """Anchor point should map to exact known depth."""
        relative_depth = np.random.rand(480, 640).astype(np.float32) + 0.1
        anchor_pixel = (320, 240)
        anchor_depth = 0.8  # 80cm

        metric = DepthEstimator.to_metric_depth(relative_depth, anchor_depth, anchor_pixel)
        np.testing.assert_allclose(metric[240, 320], anchor_depth, rtol=1e-5)

    def test_metric_depth_positive(self) -> None:
        """All metric depth values should be positive."""
        relative_depth = np.random.rand(100, 100).astype(np.float32) + 0.01
        metric = DepthEstimator.to_metric_depth(relative_depth, 1.0, (50, 50))
        assert np.all(metric > 0)

    def test_metric_scaling_inverse_relationship(self) -> None:
        """Higher relative depth (closer) should yield smaller metric depth."""
        relative_depth = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        metric = DepthEstimator.to_metric_depth(relative_depth, 1.0, (0, 0))
        # relative_depth[0,0] = 1.0 -> anchor -> metric = 1.0
        # relative_depth[0,1] = 2.0 -> metric = 1.0 * 1.0 / 2.0 = 0.5
        np.testing.assert_allclose(metric[0, 0], 1.0, rtol=1e-5)
        np.testing.assert_allclose(metric[0, 1], 0.5, rtol=1e-5)

    def test_metric_uniform_depth(self) -> None:
        """Uniform relative depth should yield uniform metric depth."""
        relative_depth = np.ones((50, 50), dtype=np.float32) * 5.0
        metric = DepthEstimator.to_metric_depth(relative_depth, 2.0, (25, 25))
        np.testing.assert_allclose(metric, 2.0, rtol=1e-5)
