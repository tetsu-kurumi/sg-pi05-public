"""Tests for the SceneGraphBuilder orchestrator.

All tests are mock-based and do not require a GPU.
"""

from __future__ import annotations

import base64
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from sg_pi05.perception.scene_graph_builder import SceneGraphBuilder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config() -> dict:
    """Return a minimal config dict for SceneGraphBuilder."""
    return {
        "gdino_config": "/fake/gdino.py",
        "gdino_checkpoint": "/fake/gdino.pth",
        "sam2_config": "/fake/sam2.yaml",
        "sam2_checkpoint": "/fake/sam2.pth",
        "depth_checkpoint": "/fake/depth.pth",
        "depth_model": "vitl",
        "clip_model": "ViT-B/32",
        "camera_intrinsics": np.eye(3).tolist(),
        "extrinsic_transform": np.eye(4).tolist(),
        "conf_threshold": 0.35,
        "iou_threshold": 0.5,
        "n_max": 12,
        "update_every": 5,
        "displacement_threshold": 0.02,
        "anchor_depth": 0.75,
        "anchor_pixel": [320, 240],
        "device": "cpu",
    }


def _make_detection(label: str, mask: np.ndarray, clip_emb: torch.Tensor | None = None) -> MagicMock:
    """Create a mock Detection object."""
    det = MagicMock()
    det.label = label
    det.mask = mask
    det.bbox_xyxy = np.array([0, 0, 10, 10], dtype=np.float32)
    det.confidence = 0.9
    det.clip_embedding = clip_emb if clip_emb is not None else torch.randn(512)
    return det


def _build_builder() -> SceneGraphBuilder:
    """Construct a SceneGraphBuilder with mocked sub-modules."""
    with patch.object(SceneGraphBuilder, "__init__", lambda self, cfg: None):
        builder = SceneGraphBuilder.__new__(SceneGraphBuilder)

    # Set attributes that __init__ would normally set.
    builder.device = "cpu"
    builder.conf_threshold = 0.35
    builder.iou_threshold = 0.5
    builder.n_max = 12
    builder.update_every = 5
    builder.displacement_threshold = 0.02
    builder.anchor_depth = 0.75
    builder.anchor_pixel = (320, 240)
    builder.K = np.eye(3, dtype=np.float32)
    builder.T_cam_to_base = np.eye(4, dtype=np.float32)

    builder.detector = MagicMock()
    builder.depth_estimator = MagicMock()
    builder.relation_computer = MagicMock()

    builder._prev_detections = None
    builder._prev_centroids = None
    builder._next_instance_id = 0

    return builder


def _make_sg_json(n_nodes: int = 3, n_edges: int = 2) -> dict:
    """Create a minimal scene graph JSON dict for testing."""
    nodes = []
    for i in range(n_nodes):
        emb = torch.randn(512)
        emb_b64 = SceneGraphBuilder._encode_tensor_base64(emb)
        nodes.append({
            "id": i,
            "label": f"object_{i}",
            "clip_emb": emb_b64,
            "centroid": [float(i) * 0.1, 0.0, 0.0],
            "bbox_dims": [0.05, 0.05, 0.05],
        })

    edges = []
    for e in range(min(n_edges, n_nodes * (n_nodes - 1))):
        src = e % n_nodes
        dst = (e + 1) % n_nodes
        if src == dst:
            dst = (dst + 1) % n_nodes
        edges.append({
            "src": src,
            "dst": dst,
            "rel_type": 0,
            "rel_name": "left_of",
            "delta_xyz": [0.1, 0.0, 0.0],
            "distance": 0.1,
        })

    return {
        "nodes": nodes,
        "edges": edges,
        "metadata": {
            "timestep": 0,
            "n_objects": n_nodes,
            "n_edges": len(edges),
        },
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestShouldUpdate:
    """Tests for SceneGraphBuilder.should_update()."""

    def test_should_update_by_timestep(self) -> None:
        """Returns True on timesteps divisible by update_every (0, 5, 10)."""
        builder = _build_builder()
        curr = np.array([[0.0, 0.0, 0.0]])

        assert builder.should_update(0, None, curr) is True
        assert builder.should_update(5, curr, curr) is True
        assert builder.should_update(10, curr, curr) is True

        # These should return False (no displacement, not on interval).
        assert builder.should_update(1, curr, curr) is False
        assert builder.should_update(2, curr, curr) is False
        assert builder.should_update(3, curr, curr) is False
        assert builder.should_update(4, curr, curr) is False

    def test_should_update_by_displacement(self) -> None:
        """Returns True if any centroid moves more than displacement_threshold."""
        builder = _build_builder()
        prev = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        # Move second object by 0.03m (> threshold of 0.02m).
        curr = np.array([[0.0, 0.0, 0.0], [0.53, 0.0, 0.0]])

        assert builder.should_update(3, prev, curr) is True

    def test_should_update_no_displacement(self) -> None:
        """Returns False if displacement < threshold and not on interval."""
        builder = _build_builder()
        prev = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        # Move by 0.01m (< threshold of 0.02m).
        curr = np.array([[0.0, 0.0, 0.0], [0.51, 0.0, 0.0]])

        assert builder.should_update(3, prev, curr) is False


class TestInstanceTracking:
    """Tests for SceneGraphBuilder.match_instances()."""

    def test_instance_tracking_iou(self) -> None:
        """Overlapping masks across frames should preserve instance IDs."""
        builder = _build_builder()
        h, w = 100, 100

        # Frame 1: two non-overlapping objects.
        mask_a1 = np.zeros((h, w), dtype=bool)
        mask_a1[10:30, 10:30] = True
        mask_b1 = np.zeros((h, w), dtype=bool)
        mask_b1[60:80, 60:80] = True

        ids_1 = builder.match_instances([mask_a1, mask_b1], None)
        assert ids_1 == [0, 1]

        # Frame 2: same objects, slightly shifted (high IoU).
        prev_dets = [
            {"mask": mask_a1, "instance_id": ids_1[0]},
            {"mask": mask_b1, "instance_id": ids_1[1]},
        ]

        mask_a2 = np.zeros((h, w), dtype=bool)
        mask_a2[11:31, 11:31] = True  # shifted 1 pixel
        mask_b2 = np.zeros((h, w), dtype=bool)
        mask_b2[61:81, 61:81] = True  # shifted 1 pixel

        ids_2 = builder.match_instances([mask_a2, mask_b2], prev_dets)
        assert ids_2 == [0, 1], f"Expected [0, 1] but got {ids_2}"

    def test_instance_tracking_new_object(self) -> None:
        """Detection with no IoU match to any previous mask gets a new ID."""
        builder = _build_builder()
        h, w = 100, 100

        mask_a = np.zeros((h, w), dtype=bool)
        mask_a[10:30, 10:30] = True

        ids_1 = builder.match_instances([mask_a], None)
        assert ids_1 == [0]

        prev_dets = [{"mask": mask_a, "instance_id": 0}]

        # Completely non-overlapping new object.
        mask_new = np.zeros((h, w), dtype=bool)
        mask_new[70:90, 70:90] = True

        ids_2 = builder.match_instances([mask_a, mask_new], prev_dets)
        # mask_a matches previous id=0, mask_new gets new id.
        assert ids_2[0] == 0
        assert ids_2[1] >= 1  # new ID


class TestTopKSelection:
    """Tests for top-k selection by CLIP similarity."""

    def test_top_k_selection(self) -> None:
        """With 15 detections and n_max=12, returns 12 highest similarity."""
        builder = _build_builder()
        builder.n_max = 12

        # Create 15 detections with known similarities.
        detections = []
        expected_sims = []
        for i in range(15):
            emb = torch.zeros(512)
            emb[0] = float(i)  # Make embeddings distinguishable.
            det = _make_detection(f"obj_{i}", np.zeros((10, 10), dtype=bool), clip_emb=emb)
            detections.append(det)
            expected_sims.append(float(i))

        # Mock CLIP text encoding to return a unit vector along dim 0.
        text_features = torch.zeros(1, 512)
        text_features[0, 0] = 1.0

        builder.detector.clip_model = MagicMock()
        builder.detector.clip_model.encode_text = MagicMock(return_value=text_features)

        mock_clip_module = MagicMock()
        mock_clip_module.tokenize = MagicMock(return_value=torch.zeros(1, 77, dtype=torch.long))
        with patch.dict("sys.modules", {"clip": mock_clip_module}):
            indices = builder._select_top_k_indices(detections, "pick up the bowl", k=12)

        assert len(indices) == 12
        # The top-12 should be indices 3..14 (highest dot products with dim-0 unit vector).
        for idx in indices:
            assert idx >= 3, f"Index {idx} should not be in top-12"


class TestBuild:
    """Tests for SceneGraphBuilder.build()."""

    def test_build_returns_none_when_no_update(self) -> None:
        """At timestep=3 with no displacement, build() returns None."""
        builder = _build_builder()

        # Set up previous state so it looks like a non-first frame.
        mask = np.zeros((100, 100), dtype=bool)
        mask[10:30, 10:30] = True
        prev_centroid = np.array([[0.1, 0.2, 0.3]])
        builder._prev_centroids = prev_centroid
        builder._prev_detections = [{"mask": mask, "instance_id": 0}]

        # Mock detector to return one detection at same centroid (no displacement).
        det = _make_detection("bowl", mask)
        builder.detector._build_vocabulary = MagicMock(return_value="bowl")
        builder.detector.detect = MagicMock(return_value=[det])

        # Mock depth estimation returning same centroid.
        builder.depth_estimator.estimate_depth = MagicMock(return_value=np.ones((100, 100), dtype=np.float32))

        with patch(
            "sg_pi05.perception.scene_graph_builder.DepthEstimator.to_metric_depth",
            return_value=np.ones((100, 100), dtype=np.float32),
        ), patch(
            "sg_pi05.perception.scene_graph_builder.DepthEstimator.compute_object_geometry",
            return_value=(prev_centroid[0], np.array([0.05, 0.05, 0.05], dtype=np.float32)),
        ), patch(
            "sg_pi05.perception.scene_graph_builder.torch.cuda",
            MagicMock(),
        ):
            result = builder.build(np.zeros((100, 100, 3), dtype=np.uint8), "pick bowl", timestep=3)

        assert result is None


class TestSerialization:
    """Tests for base64 encode/decode and JSON roundtrip."""

    def test_json_serialization_roundtrip(self) -> None:
        """Build a scene graph JSON, encode tensors, decode, verify all fields."""
        sg = _make_sg_json(n_nodes=3, n_edges=2)

        # Verify structure.
        assert len(sg["nodes"]) == 3
        assert len(sg["edges"]) == 2
        assert sg["metadata"]["n_objects"] == 3
        assert sg["metadata"]["n_edges"] == 2

        # Verify base64 roundtrip on clip embeddings.
        for node in sg["nodes"]:
            decoded = SceneGraphBuilder._decode_tensor_base64(node["clip_emb"])
            assert decoded.shape == (512,)
            assert decoded.dtype == torch.float32

            # Re-encode and verify stability.
            re_encoded = SceneGraphBuilder._encode_tensor_base64(decoded)
            re_decoded = SceneGraphBuilder._decode_tensor_base64(re_encoded)
            assert torch.allclose(decoded, re_decoded)

        # Verify node fields.
        for node in sg["nodes"]:
            assert "id" in node
            assert "label" in node
            assert "clip_emb" in node
            assert len(node["centroid"]) == 3
            assert len(node["bbox_dims"]) == 3

        # Verify edge fields.
        for edge in sg["edges"]:
            assert "src" in edge
            assert "dst" in edge
            assert "rel_type" in edge
            assert "rel_name" in edge
            assert len(edge["delta_xyz"]) == 3
            assert isinstance(edge["distance"], float)


class TestToPygData:
    """Tests for SceneGraphBuilder.to_pyg_data()."""

    def test_to_pyg_data_shapes(self) -> None:
        """Verify PyG Data object has correct x, edge_index, rel_types shapes."""
        sg = _make_sg_json(n_nodes=4, n_edges=3)
        data = SceneGraphBuilder.to_pyg_data(sg)

        n_nodes = len(sg["nodes"])
        n_edges = len(sg["edges"])

        # Node features: (N, 518) = clip(512) + centroid(3) + bbox(3).
        assert data.x.shape == (n_nodes, 518), f"Expected ({n_nodes}, 518), got {data.x.shape}"
        assert data.x.dtype == torch.float32

        # Edge index: (2, E).
        assert data.edge_index.shape == (2, n_edges), f"Expected (2, {n_edges}), got {data.edge_index.shape}"
        assert data.edge_index.dtype == torch.long

        # Edge attr: (E, 36).
        assert data.edge_attr.shape == (n_edges, 36), f"Expected ({n_edges}, 36), got {data.edge_attr.shape}"

        # Relation types: (E,).
        assert data.rel_types.shape == (n_edges,)
        assert data.rel_types.dtype == torch.long

    def test_to_pyg_data_empty(self) -> None:
        """Empty scene graph produces zero-sized tensors."""
        sg = _make_sg_json(n_nodes=0, n_edges=0)
        data = SceneGraphBuilder.to_pyg_data(sg)

        assert data.x.shape == (0, 518)
        assert data.edge_index.shape == (2, 0)
        assert data.edge_attr.shape == (0, 36)
        assert data.rel_types.shape == (0,)


class TestReset:
    """Tests for SceneGraphBuilder.reset()."""

    def test_reset_clears_state(self) -> None:
        """After reset(), previous detections and centroids are None."""
        builder = _build_builder()

        # Simulate some state.
        builder._prev_detections = [{"mask": np.zeros((10, 10), dtype=bool), "instance_id": 0}]
        builder._prev_centroids = np.array([[0.1, 0.2, 0.3]])
        builder._next_instance_id = 5

        builder.reset()

        assert builder._prev_detections is None
        assert builder._prev_centroids is None
        assert builder._next_instance_id == 0
