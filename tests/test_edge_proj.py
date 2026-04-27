"""Tests for EdgeProjection module."""

from __future__ import annotations

import torch
import pytest

from sg_pi05.models.edge_proj import EdgeProjection


class TestEdgeProjection:
    """Tests for the edge feature projection module."""

    @pytest.fixture
    def model(self) -> EdgeProjection:
        return EdgeProjection()

    def test_output_shape(self, model: EdgeProjection) -> None:
        """20 edges -> (20, 64)."""
        rel_types = torch.randint(0, 8, (20,))
        delta_xyz = torch.randn(20, 3)
        distances = torch.rand(20, 1)
        out = model(rel_types, delta_xyz, distances)
        assert out.shape == (20, 64)

    def test_single_edge(self, model: EdgeProjection) -> None:
        """Single edge should work."""
        out = model(
            torch.tensor([3]),
            torch.randn(1, 3),
            torch.rand(1, 1),
        )
        assert out.shape == (1, 64)

    def test_empty_edges(self, model: EdgeProjection) -> None:
        """Zero edges -> (0, 64)."""
        out = model(
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, 3),
            torch.zeros(0, 1),
        )
        assert out.shape == (0, 64)

    def test_different_rel_types_different_output(self, model: EdgeProjection) -> None:
        """Same geometry but different relation types -> different embeddings."""
        model.eval()
        delta = torch.tensor([[0.1, 0.0, 0.0]])
        dist = torch.tensor([[0.1]])

        with torch.no_grad():
            out_a = model(torch.tensor([0]), delta, dist)
            out_b = model(torch.tensor([4]), delta, dist)

        assert not torch.allclose(out_a, out_b, atol=1e-4)

    def test_embedding_table_size(self, model: EdgeProjection) -> None:
        """Verify nn.Embedding(8, 32)."""
        assert model.rel_embedding.num_embeddings == 8
        assert model.rel_embedding.embedding_dim == 32

    def test_gradient_flow(self, model: EdgeProjection) -> None:
        """Gradients flow to all parameters including embedding."""
        rel_types = torch.tensor([0, 1, 2, 3])
        delta_xyz = torch.randn(4, 3, requires_grad=True)
        distances = torch.rand(4, 1, requires_grad=True)

        out = model(rel_types, delta_xyz, distances)
        loss = out.sum()
        loss.backward()

        assert delta_xyz.grad is not None
        assert distances.grad is not None
        # Embedding should also have gradients (for the used indices)
        assert model.rel_embedding.weight.grad is not None

    def test_all_rel_types_valid(self, model: EdgeProjection) -> None:
        """All 8 relation types (0-7) should produce valid output."""
        for rt in range(8):
            out = model(
                torch.tensor([rt]),
                torch.randn(1, 3),
                torch.rand(1, 1),
            )
            assert out.shape == (1, 64)
            assert not torch.isnan(out).any()

    def test_parameter_count(self, model: EdgeProjection) -> None:
        """Verify reasonable parameter count."""
        n_params = sum(p.numel() for p in model.parameters())
        # Embedding(8, 32) = 256
        # Linear(36, 64) = 36*64 + 64 = 2368
        # LayerNorm(64) = 64 + 64 = 128
        # Total ~ 2752
        assert 2500 < n_params < 3000, f"Unexpected param count: {n_params}"
