"""Tests for NodeProjection module."""

from __future__ import annotations

import torch
import pytest

from sg_pi05.models.node_proj import NodeProjection


class TestNodeProjection:
    """Tests for the node feature projection module."""

    @pytest.fixture
    def model(self) -> NodeProjection:
        return NodeProjection()

    def test_output_shape(self, model: NodeProjection) -> None:
        """Input (7, 518) -> output (7, 256)."""
        x = torch.randn(7, 518)
        out = model(x)
        assert out.shape == (7, 256)

    def test_single_node(self, model: NodeProjection) -> None:
        """Single node input should work."""
        x = torch.randn(1, 518)
        out = model(x)
        assert out.shape == (1, 256)

    def test_gradient_flow(self, model: NodeProjection) -> None:
        """Loss on output -> non-zero grad on model parameters."""
        x = torch.randn(5, 518)
        out = model(x)
        loss = out.pow(2).sum()  # Use squared sum for stronger gradients through LayerNorm
        loss.backward()
        # Check model parameters received gradients (more robust than checking input grad)
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"

    def test_batch_independence(self, model: NodeProjection) -> None:
        """Output[i] depends only on input[i]."""
        model.eval()
        x1 = torch.randn(1, 518)
        x2 = torch.randn(1, 518)
        x_batch = torch.cat([x1, x2], dim=0)

        with torch.no_grad():
            out1 = model(x1)
            out_batch = model(x_batch)

        torch.testing.assert_close(out1, out_batch[:1])

    def test_custom_dims(self) -> None:
        """Custom dimensions should work."""
        model = NodeProjection(clip_dim=256, pos_dim=6, bbox_dim=6, hidden_dim=128)
        x = torch.randn(3, 268)  # 256 + 6 + 6
        out = model(x)
        assert out.shape == (3, 128)

    def test_parameter_count(self, model: NodeProjection) -> None:
        """Verify reasonable parameter count."""
        n_params = sum(p.numel() for p in model.parameters())
        # Linear(518, 256) = 518*256 + 256 = 132864
        # LayerNorm(256) = 256 + 256 = 512
        # Linear(256, 256) = 256*256 + 256 = 65792
        # LayerNorm(256) = 512
        # Total ~ 199680
        assert 190_000 < n_params < 210_000, f"Unexpected param count: {n_params}"
