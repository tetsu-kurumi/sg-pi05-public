"""Tests for the Spatial Scene Graph Encoder (SSGE)."""

from __future__ import annotations

import torch
import pytest
from torch_geometric.data import Data, Batch

from sg_pi05.models.ssge import SpatialSceneGraphEncoder


class TestSpatialSceneGraphEncoder:
    """Test suite for the SSGE module."""

    def _make_ssge(self) -> SpatialSceneGraphEncoder:
        """Create a default SSGE instance."""
        return SpatialSceneGraphEncoder()

    def test_output_shapes(self, synthetic_batch: Batch) -> None:
        """Verify output shapes for a batched input (4 + 2 + 1 = 7 total nodes)."""
        ssge = self._make_ssge()
        ssge.eval()

        with torch.no_grad():
            graph_tokens, h = ssge(
                x_raw=synthetic_batch.x,
                edge_index=synthetic_batch.edge_index,
                rel_types=synthetic_batch.rel_types,
                delta_xyz=synthetic_batch.delta_xyz,
                distances=synthetic_batch.distances,
            )

        total_nodes = 4 + 2 + 1
        assert graph_tokens.shape == (total_nodes, 2048), (
            f"Expected graph_tokens shape ({total_nodes}, 2048), got {graph_tokens.shape}"
        )
        assert h.shape == (total_nodes, 256), f"Expected h shape ({total_nodes}, 256), got {h.shape}"

    def test_single_node_no_edges(self) -> None:
        """Verify SSGE handles a single-node graph with no edges."""
        ssge = self._make_ssge()
        ssge.eval()

        x_raw = torch.randn(1, 518)
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        rel_types = torch.zeros(0, dtype=torch.long)
        delta_xyz = torch.zeros(0, 3)
        distances = torch.zeros(0, 1)

        with torch.no_grad():
            graph_tokens, h = ssge(x_raw, edge_index, rel_types, delta_xyz, distances)

        assert graph_tokens.shape == (1, 2048)
        assert h.shape == (1, 256)
        assert not torch.isnan(graph_tokens).any(), "graph_tokens contain NaN"
        assert not torch.isnan(h).any(), "h contains NaN"

    def test_gradient_flow_to_all_components(self, synthetic_scene_graph: Data) -> None:
        """Verify gradients flow through all SSGE components."""
        ssge = self._make_ssge()
        ssge.train()

        x_raw = synthetic_scene_graph.x.clone().requires_grad_(True)

        graph_tokens, h = ssge(
            x_raw=x_raw,
            edge_index=synthetic_scene_graph.edge_index,
            rel_types=synthetic_scene_graph.rel_types,
            delta_xyz=synthetic_scene_graph.delta_xyz,
            distances=synthetic_scene_graph.distances,
        )

        graph_tokens.sum().backward()

        # Input gradients
        assert x_raw.grad is not None, "No gradient for x_raw"
        assert (x_raw.grad.abs() > 0).any(), "x_raw gradient is all zeros"

        # Check all named parameters have gradients
        component_prefixes = ["node_proj", "edge_proj", "gat_layers", "norms", "token_proj"]
        for prefix in component_prefixes:
            has_grad = False
            for name, param in ssge.named_parameters():
                if name.startswith(prefix) and param.requires_grad:
                    assert param.grad is not None, f"No gradient for {name}"
                    has_grad = True
            assert has_grad, f"No trainable parameters found with prefix '{prefix}'"

    def test_permutation_equivariance(self, synthetic_scene_graph: Data) -> None:
        """Verify SSGE is equivariant to node permutations."""
        ssge = self._make_ssge()
        ssge.eval()

        data = synthetic_scene_graph
        perm = torch.tensor([2, 0, 3, 1])
        inv_perm = torch.zeros_like(perm)
        inv_perm[perm] = torch.arange(len(perm))

        with torch.no_grad():
            # Original forward
            tokens_orig, h_orig = ssge(
                x_raw=data.x,
                edge_index=data.edge_index,
                rel_types=data.rel_types,
                delta_xyz=data.delta_xyz,
                distances=data.distances,
            )

            # Permuted forward: permute nodes and remap edges
            x_perm = data.x[perm]
            edge_index_perm = inv_perm[data.edge_index]

            tokens_perm, h_perm = ssge(
                x_raw=x_perm,
                edge_index=edge_index_perm,
                rel_types=data.rel_types,
                delta_xyz=data.delta_xyz,
                distances=data.distances,
            )

        # Unpermute the permuted output and compare
        torch.testing.assert_close(tokens_perm[inv_perm], tokens_orig, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(h_perm[inv_perm], h_orig, atol=1e-5, rtol=1e-5)

    def test_edge_features_affect_output(self, synthetic_scene_graph: Data) -> None:
        """Verify that different edge features produce different outputs."""
        ssge = self._make_ssge()
        ssge.eval()

        # Use a well-connected graph (complete graph with 4 nodes, 12 edges)
        # so that attention has multiple neighbors to weigh differently
        g = synthetic_scene_graph
        n_edges = g.edge_index.shape[1]

        with torch.no_grad():
            # Forward with one set of relation types
            rel_types_a = torch.zeros(n_edges, dtype=torch.long)
            tokens_a, _ = ssge(g.x, g.edge_index, rel_types_a, g.delta_xyz, g.distances)

            # Forward with very different relation types and geometry
            rel_types_b = torch.full((n_edges,), 7, dtype=torch.long)
            delta_b = g.delta_xyz * -5.0  # flip and scale
            dist_b = g.distances * 10.0
            tokens_b, _ = ssge(g.x, g.edge_index, rel_types_b, delta_b, dist_b)

        assert not torch.allclose(tokens_a, tokens_b, atol=1e-4), (
            "Outputs should differ when edge features differ significantly"
        )

    def test_batch_consistency(self, synthetic_scene_graph: Data) -> None:
        """Verify that batched forward matches individual forward passes."""
        ssge = self._make_ssge()
        ssge.eval()

        g1 = synthetic_scene_graph

        # 2-node graph
        g2 = Data(
            x=torch.randn(2, 518),
            edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
            rel_types=torch.tensor([0, 1]),
            delta_xyz=torch.randn(2, 3),
            distances=torch.rand(2, 1),
            num_nodes=2,
        )

        with torch.no_grad():
            # Individual forward passes
            tokens_1, h_1 = ssge(
                g1.x, g1.edge_index, g1.rel_types, g1.delta_xyz, g1.distances,
            )
            tokens_2, h_2 = ssge(
                g2.x, g2.edge_index, g2.rel_types, g2.delta_xyz, g2.distances,
            )

            # Batched forward
            batch = Batch.from_data_list([g1, g2])
            tokens_batch, h_batch = ssge(
                batch.x, batch.edge_index, batch.rel_types, batch.delta_xyz, batch.distances,
            )

        # Split batched output and compare
        tokens_batch_1, tokens_batch_2 = tokens_batch[:4], tokens_batch[4:]
        h_batch_1, h_batch_2 = h_batch[:4], h_batch[4:]

        torch.testing.assert_close(tokens_batch_1, tokens_1, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(tokens_batch_2, tokens_2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(h_batch_1, h_1, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(h_batch_2, h_2, atol=1e-5, rtol=1e-5)

    def test_parameter_count(self) -> None:
        """Verify total parameter count is in the expected range (~1.3M)."""
        ssge = self._make_ssge()
        total_params = sum(p.numel() for p in ssge.parameters())

        assert 1_000_000 <= total_params <= 1_600_000, (
            f"Expected ~1.3M parameters, got {total_params:,}"
        )

    def test_residual_connection(self) -> None:
        """Verify residual connections prevent output collapse to a constant."""
        ssge = self._make_ssge()
        ssge.eval()

        x_raw = torch.randn(5, 518)
        # Create a ring graph
        edge_index = torch.tensor(
            [[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long,
        )
        rel_types = torch.randint(0, 8, (5,))
        delta_xyz = torch.randn(5, 3)
        distances = torch.rand(5, 1)

        with torch.no_grad():
            graph_tokens, h = ssge(x_raw, edge_index, rel_types, delta_xyz, distances)

        assert graph_tokens.std() > 0.01, (
            f"graph_tokens std too low ({graph_tokens.std():.6f}), possible collapse"
        )
        assert h.std() > 0.01, f"h std too low ({h.std():.6f}), possible collapse"

    def test_token_proj_dimension(self) -> None:
        """Verify token projection output dimension matches PaliGemma hidden dim."""
        ssge = self._make_ssge()
        assert ssge.token_proj.out_features == 2048, (
            f"Expected token_proj.out_features == 2048, got {ssge.token_proj.out_features}"
        )
