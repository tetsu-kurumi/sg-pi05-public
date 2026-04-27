"""Relation classification head: predicts relation type per edge."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationClassificationHead(nn.Module):
    """Predicts the relation type for each edge from node and edge embeddings.

    For each edge ``(u, v)``, concatenates ``[h_u; h_v; e_{u,v}]`` and runs a 2-layer MLP
    that outputs logits over ``n_rel_types`` classes. Used by the Stage I ``L_rel`` loss.

    Args:
        node_dim: Input node embedding dimensionality.
        edge_dim: Input edge embedding dimensionality.
        hidden_dim: Hidden MLP width.
        n_rel_types: Number of relation classes (output logits).
    """

    def __init__(
        self,
        node_dim: int = 256,
        edge_dim: int = 64,
        hidden_dim: int = 128,
        n_rel_types: int = 8,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2 * node_dim + edge_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_rel_types)
        self.act = nn.GELU()

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        e: torch.Tensor,
    ) -> torch.Tensor:
        """Predict per-edge relation logits.

        Args:
            h: Node embeddings, shape ``(N, node_dim)``.
            edge_index: Long tensor of (src, dst) indices, shape ``(2, E)``.
            e: Edge embeddings, shape ``(E, edge_dim)``.

        Returns:
            Logits of shape ``(E, n_rel_types)``.
        """
        if e.shape[0] == 0:
            # No edges; return empty logits with correct trailing dim.
            return torch.zeros(0, self.fc2.out_features, device=h.device, dtype=h.dtype)
        src, dst = edge_index[0], edge_index[1]
        h_src = h[src]
        h_dst = h[dst]
        z = torch.cat([h_src, h_dst, e], dim=-1)  # (E, 2*node_dim + edge_dim)
        z = self.fc1(z)
        z = self.act(z)
        logits = self.fc2(z)
        return logits

    def compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Cross-entropy loss for relation classification.

        Args:
            logits: Per-edge logits, shape ``(E, n_rel_types)``.
            targets: Ground-truth relation type indices, shape ``(E,)``.

        Returns:
            Scalar mean cross-entropy loss.
        """
        return F.cross_entropy(logits, targets)
