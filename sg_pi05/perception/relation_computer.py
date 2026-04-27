"""Spatial relation computation for scene graph construction.

Computes pairwise spatial relations between objects based on their
3D centroids in robot base frame. Produces edge features for the SSGE.
"""

from __future__ import annotations

import dataclasses
from collections import OrderedDict

import numpy as np
import torch


@dataclasses.dataclass
class SpatialRelation:
    """A directed spatial relation between two objects.

    Attributes:
        src: Source object index.
        dst: Destination object index.
        rel_type: Relation type index (0-7).
        rel_name: Human-readable relation name.
        delta_xyz: (3,) relative position vector from src to dst.
        distance: Euclidean distance between centroids.
    """

    src: int
    dst: int
    rel_type: int
    rel_name: str
    delta_xyz: np.ndarray
    distance: float


# Priority order for selecting the most salient relation per edge:
# on_top_of > above > below > left_of > right_of > in_front_of > behind > near
_RELATION_PRIORITY: dict[str, int] = {
    "on_top_of": 0,
    "above": 1,
    "below": 2,
    "left_of": 3,
    "right_of": 4,
    "in_front_of": 5,
    "behind": 6,
    "near": 7,
}


class SpatialRelationComputer:
    """Computes pairwise spatial relations from 3D object centroids.

    Relation types (8 total):
        0: left_of      (delta_y < -DIRECTIONAL_THRESHOLD)
        1: right_of     (delta_y > DIRECTIONAL_THRESHOLD)
        2: in_front_of  (delta_x > DIRECTIONAL_THRESHOLD)
        3: behind       (delta_x < -DIRECTIONAL_THRESHOLD)
        4: above        (delta_z > DIRECTIONAL_THRESHOLD)
        5: below        (delta_z < -DIRECTIONAL_THRESHOLD)
        6: near         (distance < NEAR_THRESHOLD)
        7: on_top_of    (delta_z > 0 and distance_xy < STACK_THRESHOLD and delta_z < STACK_THRESHOLD)

    Note: Relations are directed (src -> dst). Multiple relations can hold
    between the same pair (e.g., "left_of" AND "near").
    """

    RELATION_TYPES: list[str] = [
        "left_of",
        "right_of",
        "in_front_of",
        "behind",
        "above",
        "below",
        "near",
        "on_top_of",
    ]

    DIRECTIONAL_THRESHOLD: float = 0.04  # meters
    NEAR_THRESHOLD: float = 0.15  # meters
    STACK_THRESHOLD: float = 0.12  # meters (vertical + horizontal proximity)

    def __init__(self, rel_emb_dim: int = 32) -> None:
        """Initialize relation computer.

        Args:
            rel_emb_dim: Embedding dimension for relation types (used in edge features).
        """
        self.rel_emb_dim = rel_emb_dim

    def compute_relations(self, centroids: np.ndarray) -> list[SpatialRelation]:
        """Compute all pairwise spatial relations between objects.

        For each ordered pair (i, j) where i != j, determines which spatial
        relations hold based on relative 3D positions and thresholds.

        Args:
            centroids: (N, 3) object centroids in robot base frame [x, y, z].
                x = forward, y = left, z = up (standard robotics convention).

        Returns:
            List of SpatialRelation objects. Multiple relations per pair possible.
        """
        n = centroids.shape[0]
        relations: list[SpatialRelation] = []

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                delta_xyz = centroids[j] - centroids[i]
                distance = float(np.linalg.norm(delta_xyz))
                matched = self._classify_relation(delta_xyz, distance)
                for rel_type, rel_name in matched:
                    relations.append(
                        SpatialRelation(
                            src=i,
                            dst=j,
                            rel_type=rel_type,
                            rel_name=rel_name,
                            delta_xyz=delta_xyz,
                            distance=distance,
                        )
                    )

        return relations

    def compute_edge_features(
        self, relations: list[SpatialRelation]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert relations to tensors for SSGE edge input.

        Groups relations by (src, dst) pair, keeping the highest-priority
        relation type for each pair (on_top_of > above/below > directional > near).
        Delta_xyz and distance are the same for all relations of the same pair.

        Returns:
            edge_index: (2, E) long tensor, COO format.
            rel_types: (E,) long tensor, values in [0, 7].
            delta_xyz: (E, 3) float32 tensor, src->dst position vectors.
            distances: (E, 1) float32 tensor, Euclidean distances.
        """
        if not relations:
            return (
                torch.zeros((2, 0), dtype=torch.long),
                torch.zeros((0,), dtype=torch.long),
                torch.zeros((0, 3), dtype=torch.float32),
                torch.zeros((0, 1), dtype=torch.float32),
            )

        # Group by (src, dst) and pick highest-priority relation per pair.
        best_per_edge: OrderedDict[tuple[int, int], SpatialRelation] = OrderedDict()
        for rel in relations:
            key = (rel.src, rel.dst)
            if key not in best_per_edge:
                best_per_edge[key] = rel
            else:
                existing = best_per_edge[key]
                if _RELATION_PRIORITY.get(rel.rel_name, 99) < _RELATION_PRIORITY.get(existing.rel_name, 99):
                    best_per_edge[key] = rel

        edges = list(best_per_edge.values())

        src_list = [e.src for e in edges]
        dst_list = [e.dst for e in edges]
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        rel_types = torch.tensor([e.rel_type for e in edges], dtype=torch.long)
        delta_xyz = torch.tensor(np.stack([e.delta_xyz for e in edges], axis=0), dtype=torch.float32)
        distances = torch.tensor([[e.distance] for e in edges], dtype=torch.float32)

        return edge_index, rel_types, delta_xyz, distances

    def _classify_relation(self, delta_xyz: np.ndarray, distance: float) -> list[tuple[int, str]]:
        """Classify spatial relations from a relative position vector.

        Args:
            delta_xyz: (3,) relative position from src to dst [dx, dy, dz].
            distance: Euclidean distance.

        Returns:
            List of (rel_type_index, rel_name) tuples. Can be empty if no
            relation meets thresholds, or multiple if several apply.
        """
        dx, dy, dz = float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])
        results: list[tuple[int, str]] = []

        # Directional relations
        if dy < -self.DIRECTIONAL_THRESHOLD:
            results.append((0, "left_of"))
        if dy > self.DIRECTIONAL_THRESHOLD:
            results.append((1, "right_of"))
        if dx > self.DIRECTIONAL_THRESHOLD:
            results.append((2, "in_front_of"))
        if dx < -self.DIRECTIONAL_THRESHOLD:
            results.append((3, "behind"))
        if dz > self.DIRECTIONAL_THRESHOLD:
            results.append((4, "above"))
        if dz < -self.DIRECTIONAL_THRESHOLD:
            results.append((5, "below"))

        # Proximity
        if distance < self.NEAR_THRESHOLD:
            results.append((6, "near"))

        # Stacking: dst is on top of src (delta_z > 0, close horizontally, close vertically)
        distance_xy = float(np.sqrt(dx * dx + dy * dy))
        if dz > 0 and distance_xy < self.STACK_THRESHOLD and dz < self.STACK_THRESHOLD:
            results.append((7, "on_top_of"))

        return results
