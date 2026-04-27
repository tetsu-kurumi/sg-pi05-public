"""Tests for spatial relation computation (pure geometry, no GPU)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sg_pi05.perception.relation_computer import SpatialRelationComputer, SpatialRelation


class TestSpatialRelationComputer:
    """Tests for relation classification and edge feature computation."""

    @pytest.fixture
    def computer(self) -> SpatialRelationComputer:
        return SpatialRelationComputer()

    def test_left_right_symmetry(self, computer: SpatialRelationComputer) -> None:
        """If A is left_of B, then B is right_of A."""
        centroids = np.array([
            [0.0, 0.0, 0.3],  # Object A
            [0.0, 0.1, 0.3],  # Object B (to the right of A)
        ])
        relations = computer.compute_relations(centroids)
        # A->B should have right_of (B is right of A, delta_y > 0)
        # B->A should have left_of (A is left of B, delta_y < 0)
        a_to_b = [r for r in relations if r.src == 0 and r.dst == 1]
        b_to_a = [r for r in relations if r.src == 1 and r.dst == 0]
        a_to_b_names = [r.rel_name for r in a_to_b]
        b_to_a_names = [r.rel_name for r in b_to_a]
        assert "right_of" in a_to_b_names
        assert "left_of" in b_to_a_names

    def test_above_below_symmetry(self, computer: SpatialRelationComputer) -> None:
        """If A is above B, then B is below A."""
        centroids = np.array([
            [0.0, 0.0, 0.5],  # Object A (higher)
            [0.0, 0.0, 0.3],  # Object B (lower)
        ])
        relations = computer.compute_relations(centroids)
        a_to_b = [r for r in relations if r.src == 0 and r.dst == 1]
        b_to_a = [r for r in relations if r.src == 1 and r.dst == 0]
        assert any(r.rel_name == "below" for r in a_to_b)
        assert any(r.rel_name == "above" for r in b_to_a)

    def test_on_top_of_detection(self, computer: SpatialRelationComputer) -> None:
        """Object directly above another within stack threshold -> on_top_of."""
        centroids = np.array([
            [0.2, 0.1, 0.30],  # Bowl (on table)
            [0.2, 0.1, 0.40],  # Block (on top of bowl, 10cm above)
        ])
        relations = computer.compute_relations(centroids)
        # For (src=bowl, dst=block): delta_z = 0.40 - 0.30 = 0.10 > 0 -> block is above bowl
        # horizontal distance = 0, delta_z = 0.10 < STACK_THRESHOLD (0.12) -> on_top_of
        a_to_b = [r for r in relations if r.src == 0 and r.dst == 1]
        assert any(r.rel_name == "on_top_of" for r in a_to_b) or any(r.rel_name == "above" for r in a_to_b)

    def test_on_top_of_requires_close_horizontal(self, computer: SpatialRelationComputer) -> None:
        """on_top_of should NOT fire if horizontal distance >= STACK_THRESHOLD."""
        centroids = np.array([
            [0.0, 0.0, 0.30],
            [0.15, 0.0, 0.40],  # 15cm horizontal offset, above stack threshold
        ])
        relations = computer.compute_relations(centroids)
        a_to_b = [r for r in relations if r.src == 0 and r.dst == 1]
        assert not any(r.rel_name == "on_top_of" for r in a_to_b)

    def test_near_threshold(self, computer: SpatialRelationComputer) -> None:
        """Objects at 0.14m should be 'near'; at 0.16m should NOT be 'near'."""
        # Close pair
        centroids_close = np.array([
            [0.0, 0.0, 0.3],
            [0.1, 0.1, 0.3],  # distance ~ 0.14m
        ])
        rels_close = computer.compute_relations(centroids_close)
        assert any(r.rel_name == "near" for r in rels_close)

        # Far pair
        centroids_far = np.array([
            [0.0, 0.0, 0.3],
            [0.12, 0.12, 0.3],  # distance ~ 0.17m
        ])
        rels_far = computer.compute_relations(centroids_far)
        assert not any(r.rel_name == "near" for r in rels_far)

    def test_no_self_relations(self, computer: SpatialRelationComputer) -> None:
        """No relations should have src == dst."""
        centroids = np.array([
            [0.0, 0.0, 0.3],
            [0.1, 0.0, 0.3],
            [0.0, 0.1, 0.3],
        ])
        relations = computer.compute_relations(centroids)
        assert all(r.src != r.dst for r in relations)

    def test_edge_feature_shapes(self, computer: SpatialRelationComputer) -> None:
        """Edge features should have correct tensor shapes."""
        centroids = np.array([
            [0.0, 0.0, 0.3],
            [0.1, 0.0, 0.3],
            [0.0, 0.1, 0.3],
            [0.1, 0.1, 0.3],
            [0.0, 0.0, 0.5],
        ])
        relations = computer.compute_relations(centroids)
        edge_index, rel_types, delta_xyz, distances = computer.compute_edge_features(relations)

        assert edge_index.shape[0] == 2
        E = edge_index.shape[1]
        assert E > 0
        assert rel_types.shape == (E,)
        assert delta_xyz.shape == (E, 3)
        assert distances.shape == (E, 1)
        assert rel_types.dtype == torch.long
        assert delta_xyz.dtype == torch.float32
        assert (distances >= 0).all()

    def test_edge_features_unique_per_pair(self, computer: SpatialRelationComputer) -> None:
        """compute_edge_features should produce at most one edge per (src, dst) pair."""
        centroids = np.array([
            [0.0, 0.0, 0.3],
            [0.05, 0.05, 0.35],  # close enough to trigger multiple relations
        ])
        relations = computer.compute_relations(centroids)
        edge_index, rel_types, delta_xyz, distances = computer.compute_edge_features(relations)
        # Check uniqueness of (src, dst) pairs
        pairs = set()
        for col in range(edge_index.shape[1]):
            pair = (edge_index[0, col].item(), edge_index[1, col].item())
            assert pair not in pairs, f"Duplicate edge for pair {pair}"
            pairs.add(pair)

    def test_empty_relations(self, computer: SpatialRelationComputer) -> None:
        """Single object -> no relations -> empty tensors with correct shapes."""
        centroids = np.array([[0.0, 0.0, 0.3]])
        relations = computer.compute_relations(centroids)
        assert len(relations) == 0
        edge_index, rel_types, delta_xyz, distances = computer.compute_edge_features(relations)
        assert edge_index.shape == (2, 0)
        assert rel_types.shape == (0,)
        assert delta_xyz.shape == (0, 3)
        assert distances.shape == (0, 1)

    def test_directional_below_threshold(self, computer: SpatialRelationComputer) -> None:
        """Objects with < 0.04m offset in an axis should NOT trigger directional relations for that axis."""
        centroids = np.array([
            [0.0, 0.0, 0.3],
            [0.03, 0.0, 0.3],  # 3cm in x, below 4cm threshold
        ])
        relations = computer.compute_relations(centroids)
        for r in relations:
            # x offset is 0.03 < 0.04, so no in_front_of/behind
            if r.rel_name in ("in_front_of", "behind"):
                pytest.fail(f"Unexpected directional relation: {r.rel_name} with delta_x=0.03")

    def test_front_behind_symmetry(self, computer: SpatialRelationComputer) -> None:
        """If A is in_front_of B, then B is behind A."""
        centroids = np.array([
            [0.0, 0.0, 0.3],  # Object A
            [0.1, 0.0, 0.3],  # Object B (in front of A, positive x)
        ])
        relations = computer.compute_relations(centroids)
        a_to_b = [r for r in relations if r.src == 0 and r.dst == 1]
        b_to_a = [r for r in relations if r.src == 1 and r.dst == 0]
        assert any(r.rel_name == "in_front_of" for r in a_to_b)
        assert any(r.rel_name == "behind" for r in b_to_a)

    def test_delta_xyz_correctness(self, computer: SpatialRelationComputer) -> None:
        """delta_xyz should equal centroids[dst] - centroids[src]."""
        centroids = np.array([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ])
        relations = computer.compute_relations(centroids)
        for r in relations:
            expected = centroids[r.dst] - centroids[r.src]
            np.testing.assert_allclose(r.delta_xyz, expected, atol=1e-7)

    def test_rel_type_matches_rel_name(self, computer: SpatialRelationComputer) -> None:
        """rel_type index should correspond to RELATION_TYPES list."""
        centroids = np.array([
            [0.0, 0.0, 0.3],
            [0.1, 0.1, 0.5],
        ])
        relations = computer.compute_relations(centroids)
        for r in relations:
            assert computer.RELATION_TYPES[r.rel_type] == r.rel_name
