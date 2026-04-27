"""Scene graph construction pipeline orchestrator.

Combines GroundedSAM2 (detection + CLIP features), Depth Anything v2
(depth + 3D geometry), and SpatialRelationComputer (relation classification)
into a complete scene graph construction pipeline.

Maintains instance tracking state across timesteps within an episode.
Must call reset() between episodes.
"""

from __future__ import annotations

import base64
import logging
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch_geometric.data import Data

from sg_pi05.perception.depth_estimator import DepthEstimator
from sg_pi05.perception.grounded_sam2 import GroundedSAM2Detector
from sg_pi05.perception.relation_computer import SpatialRelationComputer

logger = logging.getLogger(__name__)


class SceneGraphBuilder:
    """Orchestrates the full perception pipeline into complete scene graphs.

    Runs GroundedSAM2 detection, Depth Anything v2 depth estimation, and
    spatial relation computation sequentially on V100 to fit within 16 GB VRAM.
    Maintains instance tracking across timesteps via IoU-based Hungarian matching.
    """

    def __init__(self, config: dict) -> None:
        """Initialize scene graph builder from config dict.

        Expected config keys:
            gdino_config, gdino_checkpoint, sam2_config, sam2_checkpoint: model paths
            depth_checkpoint: Depth Anything v2 weights path
            depth_model: model variant (default "vitl")
            clip_model: CLIP model name (default "ViT-B/32")
            camera_intrinsics: (3,3) list/array
            extrinsic_transform: (4,4) list/array
            conf_threshold: float (default 0.35)
            iou_threshold: float (default 0.5)
            n_max: int (default 12)
            update_every: int (default 5)
            displacement_threshold: float (default 0.02)
            anchor_depth: float (table height in meters)
            anchor_pixel: [u, v] pixel coordinates of depth anchor
            device: str (default "cuda")
        """
        self.device: str = config.get("device", "cuda")
        self.conf_threshold: float = config.get("conf_threshold", 0.35)
        self.iou_threshold: float = config.get("iou_threshold", 0.5)
        self.n_max: int = config.get("n_max", 12)
        self.update_every: int = config.get("update_every", 5)
        self.displacement_threshold: float = config.get("displacement_threshold", 0.02)
        self.anchor_depth: float = config["anchor_depth"]
        self.anchor_pixel: tuple[int, int] = tuple(config["anchor_pixel"])  # type: ignore[assignment]

        self.K: np.ndarray = np.array(config["camera_intrinsics"], dtype=np.float32)
        self.T_cam_to_base: np.ndarray = np.array(config["extrinsic_transform"], dtype=np.float32)

        # Sub-modules.
        self.detector = GroundedSAM2Detector(
            gdino_config=config["gdino_config"],
            gdino_checkpoint=config["gdino_checkpoint"],
            sam2_config=config["sam2_config"],
            sam2_checkpoint=config["sam2_checkpoint"],
            clip_model_name=config.get("clip_model", "ViT-B/32"),
            conf_threshold=self.conf_threshold,
            device=self.device,
        )
        self.depth_estimator = DepthEstimator(
            checkpoint=config["depth_checkpoint"],
            model_variant=config.get("depth_model", "vitl"),
            device=self.device,
        )
        self.relation_computer = SpatialRelationComputer()

        # Instance tracking state.
        self._prev_detections: list[dict[str, Any]] | None = None
        self._prev_centroids: np.ndarray | None = None
        self._next_instance_id: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset instance tracking state. Call between episodes."""
        self._prev_detections = None
        self._prev_centroids = None
        self._next_instance_id = 0

    def should_update(
        self,
        timestep: int,
        prev_centroids: np.ndarray | None,
        curr_centroids: np.ndarray,
    ) -> bool:
        """Check whether the scene graph needs to be recomputed.

        Returns True if the timestep is on the periodic interval OR any
        object has moved more than ``displacement_threshold`` meters.

        Args:
            timestep: Current timestep index.
            prev_centroids: (N, 3) centroids from last update, or None if first frame.
            curr_centroids: (M, 3) centroids from current frame.

        Returns:
            True if an update is needed.
        """
        if timestep % self.update_every == 0:
            return True

        if prev_centroids is None:
            return True

        # Check displacement: for each current centroid, find closest previous
        # centroid and check if displacement exceeds threshold.
        n_prev = prev_centroids.shape[0]
        n_curr = curr_centroids.shape[0]
        if n_prev == 0 or n_curr == 0:
            return True

        # Use pairwise distances; if any minimum-distance pairing exceeds threshold.
        # Simple approach: check if any object moved significantly.
        n_common = min(n_prev, n_curr)
        displacements = np.linalg.norm(prev_centroids[:n_common] - curr_centroids[:n_common], axis=1)
        if np.any(displacements > self.displacement_threshold):
            return True

        # New objects appeared or disappeared.
        if n_prev != n_curr:
            return True

        return False

    def match_instances(
        self,
        current_masks: list[np.ndarray],
        prev_detections: list[dict[str, Any]] | None,
    ) -> list[int]:
        """IoU-based instance tracking using the Hungarian algorithm.

        Computes pairwise IoU between current and previous masks, then uses
        ``scipy.optimize.linear_sum_assignment`` to find the optimal matching.
        Unmatched detections receive new instance IDs.

        Args:
            current_masks: List of (H, W) boolean masks for current frame.
            prev_detections: List of detection dicts from previous frame, each
                containing ``"mask"`` and ``"instance_id"`` keys. None if first frame.

        Returns:
            List of instance IDs for each current detection, in order.
        """
        n_curr = len(current_masks)

        if prev_detections is None or len(prev_detections) == 0:
            ids = list(range(self._next_instance_id, self._next_instance_id + n_curr))
            self._next_instance_id += n_curr
            return ids

        prev_masks = [d["mask"] for d in prev_detections]
        prev_ids = [d["instance_id"] for d in prev_detections]
        n_prev = len(prev_masks)

        # Compute IoU cost matrix.
        cost_matrix = np.zeros((n_curr, n_prev), dtype=np.float32)
        for i, cm in enumerate(current_masks):
            for j, pm in enumerate(prev_masks):
                intersection = np.logical_and(cm, pm).sum()
                union = np.logical_or(cm, pm).sum()
                iou = intersection / max(union, 1)
                # Cost = 1 - IoU (we want to maximize IoU).
                cost_matrix[i, j] = 1.0 - iou

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        assigned_ids: list[int | None] = [None] * n_curr
        for r, c in zip(row_ind, col_ind):
            iou = 1.0 - cost_matrix[r, c]
            if iou >= self.iou_threshold:
                assigned_ids[r] = prev_ids[c]

        # Assign new IDs to unmatched detections.
        result: list[int] = []
        for aid in assigned_ids:
            if aid is not None:
                result.append(aid)
            else:
                result.append(self._next_instance_id)
                self._next_instance_id += 1

        return result

    @torch.no_grad()
    def build(self, rgb: np.ndarray, instruction: str, timestep: int) -> dict | None:
        """Run the full scene graph construction pipeline.

        Args:
            rgb: (H, W, 3) uint8 RGB image.
            instruction: Natural-language task instruction.
            timestep: Current timestep index within the episode.

        Returns:
            JSON-serializable scene graph dict, or None if no update is needed
            (based on timestep interval and displacement checks).
        """
        # Build vocabulary and detect objects.
        text_prompt = self.detector._build_vocabulary(instruction)
        detections = self.detector.detect(rgb, text_prompt)
        torch.cuda.empty_cache()

        if len(detections) == 0:
            return None

        # Estimate depth and compute 3D geometry.
        relative_depth = self.depth_estimator.estimate_depth(rgb)
        metric_depth = DepthEstimator.to_metric_depth(
            relative_depth,
            self.anchor_depth,
            self.anchor_pixel,
        )
        torch.cuda.empty_cache()

        # Compute 3D geometry for each detection.
        geometries: list[dict[str, Any]] = []
        for det in detections:
            centroid, bbox_dims = DepthEstimator.compute_object_geometry(
                metric_depth, self.K, det.mask, self.T_cam_to_base
            )
            geometries.append({"centroid": centroid, "bbox_dims": bbox_dims})

        curr_centroids = np.stack([g["centroid"] for g in geometries], axis=0)

        # Check if update is needed (skip on first frame -- always update).
        if timestep > 0 and not self.should_update(timestep, self._prev_centroids, curr_centroids):
            return None

        # Select top-N_max by CLIP similarity to instruction.
        if len(detections) > self.n_max:
            top_indices = self._select_top_k_indices(detections, instruction, self.n_max)
            detections = [detections[i] for i in top_indices]
            geometries = [geometries[i] for i in top_indices]
            curr_centroids = np.stack([g["centroid"] for g in geometries], axis=0)

        # Instance tracking.
        current_masks = [det.mask for det in detections]
        instance_ids = self.match_instances(current_masks, self._prev_detections)

        # Compute spatial relations.
        relations = self.relation_computer.compute_relations(curr_centroids)
        edge_index, rel_types, delta_xyz, distances = self.relation_computer.compute_edge_features(relations)

        # Build output dict.
        nodes: list[dict[str, Any]] = []
        for i, (det, geom) in enumerate(zip(detections, geometries)):
            nodes.append({
                "id": instance_ids[i],
                "label": det.label,
                "clip_emb": self._encode_tensor_base64(det.clip_embedding),
                "centroid": geom["centroid"].tolist(),
                "bbox_dims": geom["bbox_dims"].tolist(),
            })

        edges: list[dict[str, Any]] = []
        n_edges = edge_index.shape[1]
        for e in range(n_edges):
            edges.append({
                "src": int(edge_index[0, e]),
                "dst": int(edge_index[1, e]),
                "rel_type": int(rel_types[e]),
                "rel_name": SpatialRelationComputer.RELATION_TYPES[int(rel_types[e])],
                "delta_xyz": delta_xyz[e].tolist(),
                "distance": float(distances[e, 0]),
            })

        sg_json: dict[str, Any] = {
            "nodes": nodes,
            "edges": edges,
            "metadata": {
                "timestep": timestep,
                "n_objects": len(nodes),
                "n_edges": len(edges),
            },
        }

        # Update tracking state.
        self._prev_detections = [
            {"mask": det.mask, "instance_id": iid}
            for det, iid in zip(detections, instance_ids)
        ]
        self._prev_centroids = curr_centroids

        return sg_json

    @staticmethod
    def to_pyg_data(sg_json: dict) -> Data:
        """Convert scene graph JSON to a PyTorch Geometric Data object.

        Node features (518d): concatenation of CLIP embedding (512d) +
        centroid (3d) + bbox_dims (3d).

        Edge features (36d): one-hot relation type (8d) + delta_xyz (3d) +
        distance (1d) + padding to 36d for EdgeProjection compatibility.

        Args:
            sg_json: Scene graph dict as returned by ``build()``.

        Returns:
            PyG Data with attributes: x, edge_index, edge_attr, rel_types.
        """
        nodes = sg_json["nodes"]
        edges = sg_json["edges"]
        n_nodes = len(nodes)

        # Build node features: clip_emb (512) + centroid (3) + bbox_dims (3) = 518.
        node_features: list[torch.Tensor] = []
        for node in nodes:
            clip_emb = SceneGraphBuilder._decode_tensor_base64(node["clip_emb"])  # (512,)
            centroid = torch.tensor(node["centroid"], dtype=torch.float32)  # (3,)
            bbox_dims = torch.tensor(node["bbox_dims"], dtype=torch.float32)  # (3,)
            node_feat = torch.cat([clip_emb, centroid, bbox_dims], dim=0)  # (518,)
            node_features.append(node_feat)

        if n_nodes > 0:
            x = torch.stack(node_features, dim=0)  # (N, 518)
        else:
            x = torch.zeros((0, 518), dtype=torch.float32)

        # Build edge index and features.
        n_edges = len(edges)
        if n_edges > 0:
            src_list = [e["src"] for e in edges]
            dst_list = [e["dst"] for e in edges]
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)  # (2, E)

            rel_types = torch.tensor([e["rel_type"] for e in edges], dtype=torch.long)  # (E,)

            # Edge attr: one-hot(8) + delta_xyz(3) + distance(1) + padding(24) = 36.
            edge_attr_list: list[torch.Tensor] = []
            for e in edges:
                one_hot = torch.zeros(8, dtype=torch.float32)
                one_hot[e["rel_type"]] = 1.0
                delta = torch.tensor(e["delta_xyz"], dtype=torch.float32)  # (3,)
                dist = torch.tensor([e["distance"]], dtype=torch.float32)  # (1,)
                padding = torch.zeros(24, dtype=torch.float32)  # (24,)
                edge_feat = torch.cat([one_hot, delta, dist, padding], dim=0)  # (36,)
                edge_attr_list.append(edge_feat)
            edge_attr = torch.stack(edge_attr_list, dim=0)  # (E, 36)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            rel_types = torch.zeros((0,), dtype=torch.long)
            edge_attr = torch.zeros((0, 36), dtype=torch.float32)

        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            rel_types=rel_types,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _select_top_k_indices(self, detections: list, instruction: str, k: int) -> list[int]:
        """Select indices of top-k detections by CLIP cosine similarity to instruction.

        Args:
            detections: List of Detection objects with clip_embedding attribute.
            instruction: Natural-language instruction text.
            k: Number of detections to keep.

        Returns:
            List of indices into the detections list, sorted by similarity descending.
        """
        import clip  # type: ignore[import-untyped]

        # Encode instruction text with CLIP.
        text_tokens = clip.tokenize([instruction]).to(self.device)
        with torch.no_grad():
            text_features = self.detector.clip_model.encode_text(text_tokens)  # (1, 512)
            text_features = torch.nn.functional.normalize(text_features.float(), p=2, dim=-1)

        # Stack detection embeddings and compute cosine similarity.
        det_embeddings = torch.stack([d.clip_embedding for d in detections], dim=0)  # (N, 512)
        det_embeddings = det_embeddings.to(self.device)
        similarities = (det_embeddings @ text_features.T).squeeze(-1)  # (N,)

        # Get top-k indices.
        topk_indices = similarities.argsort(descending=True)[:k].cpu().tolist()
        return topk_indices

    @staticmethod
    def _encode_tensor_base64(tensor: torch.Tensor) -> str:
        """Encode a tensor as base64 string for JSON serialization.

        Stores tensor in fp32 per reproducibility requirements.

        Args:
            tensor: Any-shape torch tensor.

        Returns:
            Base64-encoded string of the fp32 bytes.
        """
        t = tensor.detach().cpu().float().contiguous()
        raw = t.numpy().tobytes()
        return base64.b64encode(raw).decode("ascii")

    @staticmethod
    def _decode_tensor_base64(s: str) -> torch.Tensor:
        """Decode a base64 string back to a fp32 tensor.

        Args:
            s: Base64 string produced by ``_encode_tensor_base64``.

        Returns:
            1-D float32 tensor. Caller must reshape if needed.
        """
        raw = base64.b64decode(s)
        arr = np.frombuffer(raw, dtype=np.float32)
        return torch.from_numpy(arr.copy())
