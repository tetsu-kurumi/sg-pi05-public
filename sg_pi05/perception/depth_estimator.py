"""Depth Anything v2 wrapper for monocular depth estimation and 3D backprojection.

Provides metric depth estimation from RGB images and backprojects masked
regions to 3D point clouds in the robot base frame for scene graph construction.

This module runs offline on V100 GPUs during scene graph construction.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

MODEL_CONFIGS: dict[str, dict] = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


class DepthEstimator:
    """Monocular depth estimation with metric scaling and 3D backprojection.

    Uses Depth Anything v2 (ViT-L by default) for relative depth estimation,
    then scales to metric depth using a calibration anchor point.
    """

    def __init__(
        self,
        checkpoint: str,
        model_variant: str = "vitl",
        device: str = "cuda",
    ) -> None:
        """Initialize depth estimator.

        Args:
            checkpoint: Path to Depth Anything v2 model weights.
            model_variant: Model variant ("vits", "vitb", "vitl", "vitg").
            device: Torch device string.
        """
        if model_variant not in MODEL_CONFIGS:
            raise ValueError(f"Unknown model variant '{model_variant}'. Choose from {list(MODEL_CONFIGS.keys())}.")
        self.checkpoint = checkpoint
        self.model_variant = model_variant
        self.device = device
        self._model = None

    def _load_model(self) -> None:
        """Lazy-load the Depth Anything v2 model."""
        from depth_anything_v2.dpt import DepthAnythingV2  # type: ignore[import-untyped]

        config = MODEL_CONFIGS[self.model_variant]
        model = DepthAnythingV2(**config)
        state_dict = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(self.device).eval()
        self._model = model
        logger.info("Loaded Depth Anything v2 (%s) from %s on %s", self.model_variant, self.checkpoint, self.device)

    @torch.no_grad()
    def estimate_depth(self, image: np.ndarray) -> np.ndarray:
        """Estimate relative depth from an RGB image.

        Args:
            image: (H, W, 3) uint8 numpy array.

        Returns:
            (H, W) float32 relative (inverse) depth map. Higher values = closer.
        """
        if self._model is None:
            self._load_model()
        assert self._model is not None

        depth = self._model.infer_image(image)
        return depth.astype(np.float32)

    @staticmethod
    def to_metric_depth(
        relative_depth: np.ndarray,
        anchor_depth: float,
        anchor_pixel: tuple[int, int],
    ) -> np.ndarray:
        """Convert relative depth to metric using a calibration anchor.

        Fits an affine scale factor using a known depth point (e.g., table surface).
        metric_depth = scale / (relative_depth + eps)

        Args:
            relative_depth: (H, W) from estimate_depth().
            anchor_depth: Known metric depth at anchor point (meters).
            anchor_pixel: (u, v) pixel coordinates of the anchor.

        Returns:
            (H, W) float32 metric depth in meters.
        """
        eps = 1e-8
        anchor_inv = relative_depth[anchor_pixel[1], anchor_pixel[0]]
        scale = anchor_depth * anchor_inv
        metric_depth = scale / (relative_depth + eps)
        return metric_depth.astype(np.float32)

    @staticmethod
    def backproject_to_3d(
        metric_depth: np.ndarray,
        K: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """Backproject masked pixels to 3D points in camera frame.

        P = D(u,v) * K^{-1} * [u, v, 1]^T

        Args:
            metric_depth: (H, W) metric depth in meters.
            K: (3, 3) camera intrinsic matrix.
            mask: (H, W) boolean mask for the object.

        Returns:
            (M, 3) float32 points in camera frame [x, y, z].
        """
        v_coords, u_coords = np.where(mask)
        if len(v_coords) == 0:
            return np.zeros((0, 3), dtype=np.float32)

        z = metric_depth[v_coords, u_coords]
        x = (u_coords - K[0, 2]) * z / K[0, 0]
        y = (v_coords - K[1, 2]) * z / K[1, 1]
        return np.stack([x, y, z], axis=-1).astype(np.float32)

    @staticmethod
    def compute_object_geometry(
        metric_depth: np.ndarray,
        K: np.ndarray,
        mask: np.ndarray,
        T_cam_to_base: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute object centroid and bounding box dimensions in robot base frame.

        Args:
            metric_depth: (H, W) metric depth in meters.
            K: (3, 3) camera intrinsic matrix.
            mask: (H, W) boolean mask.
            T_cam_to_base: (4, 4) extrinsic transform from camera to robot base.

        Returns:
            centroid: (3,) float32 in robot base frame.
            bbox_dims: (3,) float32 axis-aligned bounding box [width, depth, height].
        """
        points_cam = DepthEstimator.backproject_to_3d(metric_depth, K, mask)

        if points_cam.shape[0] == 0:
            return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32)

        # Convert to homogeneous coordinates (M, 4)
        ones = np.ones((points_cam.shape[0], 1), dtype=np.float32)
        points_h = np.concatenate([points_cam, ones], axis=1)

        # Transform to robot base frame
        base_points = (points_h @ T_cam_to_base.T)[:, :3]

        centroid = base_points.mean(axis=0).astype(np.float32)
        bbox_dims = (base_points.max(axis=0) - base_points.min(axis=0)).astype(np.float32)

        return centroid, bbox_dims
