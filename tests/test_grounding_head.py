"""Tests for the RelationClassificationHead."""

from __future__ import annotations

import torch
import pytest

from sg_pi05.models.grounding_head import RelationClassificationHead


class TestRelationClassificationHead:
    """Tests for relation type prediction head."""

    @pytest.fixture
    def model(self) -> RelationClassificationHead:
        return RelationClassificationHead()

    def test_output_shape(self, model: RelationClassificationHead) -> None:
        """20 edges -> (20, 8) logits."""
        h = torch.randn(10, 256)  # 10 nodes
        edge_index = torch.randint(0, 10, (2, 20))  # 20 random edges
        e = torch.randn(20, 64)
        logits = model(h, edge_index, e)
        assert logits.shape == (20, 8)

    def test_single_edge(self, model: RelationClassificationHead) -> None:
        """Single edge should work."""
        h = torch.randn(2, 256)
        edge_index = torch.tensor([[0], [1]], dtype=torch.long)
        e = torch.randn(1, 64)
        logits = model(h, edge_index, e)
        assert logits.shape == (1, 8)

    def test_empty_edges(self, model: RelationClassificationHead) -> None:
        """Zero edges -> (0, 8)."""
        h = torch.randn(3, 256)
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        e = torch.zeros(0, 64)
        logits = model(h, edge_index, e)
        assert logits.shape == (0, 8)

    def test_gradient_flow(self, model: RelationClassificationHead) -> None:
        """Gradients flow through to input embeddings."""
        h = torch.randn(5, 256, requires_grad=True)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        e = torch.randn(3, 64, requires_grad=True)

        logits = model(h, edge_index, e)
        loss = logits.sum()
        loss.backward()

        assert h.grad is not None
        assert e.grad is not None
        for p in model.parameters():
            assert p.grad is not None

    def test_compute_loss(self, model: RelationClassificationHead) -> None:
        """Loss is a scalar >= 0."""
        h = torch.randn(5, 256)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        e = torch.randn(3, 64)
        targets = torch.tensor([0, 3, 7])

        logits = model(h, edge_index, e)
        loss = model.compute_loss(logits, targets)

        assert loss.shape == ()
        assert loss.item() >= 0

    def test_classification_convergence(self) -> None:
        """Head can learn to classify synthetic relation types."""
        model = RelationClassificationHead()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Fixed synthetic data
        torch.manual_seed(42)
        h = torch.randn(5, 256)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        e = torch.randn(4, 64)
        targets = torch.tensor([0, 2, 5, 7])

        for _ in range(200):
            logits = model(h, edge_index, e)
            loss = model.compute_loss(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            logits = model(h, edge_index, e)
            preds = logits.argmax(dim=-1)
            accuracy = (preds == targets).float().mean()
            assert accuracy >= 0.75, f"Failed to converge: accuracy={accuracy}"

    def test_parameter_count(self, model: RelationClassificationHead) -> None:
        """Verify reasonable parameter count."""
        n_params = sum(p.numel() for p in model.parameters())
        # Linear(576, 128) = 576*128 + 128 = 73856
        # Linear(128, 8) = 128*8 + 8 = 1032
        # Total ~ 74888
        assert 70_000 < n_params < 80_000, f"Unexpected: {n_params}"

    def test_loss_is_cross_entropy(self, model: RelationClassificationHead) -> None:
        """Verify compute_loss uses cross-entropy (matches manual computation)."""
        logits = torch.tensor([[2.0, 0.5, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        targets = torch.tensor([0])
        loss = model.compute_loss(logits, targets)
        expected = torch.nn.functional.cross_entropy(logits, targets)
        torch.testing.assert_close(loss, expected)
