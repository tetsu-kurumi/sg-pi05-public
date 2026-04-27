"""Edge feature projection: (rel_type embedding + delta_xyz + distance) -> 64-d."""

from __future__ import annotations

import torch
import torch.nn as nn


class EdgeProjection(nn.Module):
    """Projects edge features (relation type + 3D delta + distance) into a 64-d embedding.

    Args:
        n_rel_types: Number of discrete relation types.
        rel_emb_dim: Embedding dimension for the relation type.
        edge_dim: Output edge feature dimensionality.
    """

    def __init__(
        self,
        n_rel_types: int = 8,
        rel_emb_dim: int = 32,
        edge_dim: int = 64,
    ) -> None:
        super().__init__()
        self.rel_embedding = nn.Embedding(n_rel_types, rel_emb_dim)
        # Concatenate rel_emb (32) + delta_xyz (3) + distance (1) = 36 -> edge_dim
        self.fc = nn.Linear(rel_emb_dim + 3 + 1, edge_dim)
        self.norm = nn.LayerNorm(edge_dim)
        self.act = nn.GELU()

    def forward(
        self,
        rel_types: torch.Tensor,
        delta_xyz: torch.Tensor,
        distances: torch.Tensor,
    ) -> torch.Tensor:
        """Project ``(E,)`` rel types + ``(E, 3)`` delta + ``(E, 1)`` dist -> ``(E, edge_dim)``.

        Args:
            rel_types: Long tensor of relation type indices, shape ``(E,)``.
            delta_xyz: Float tensor of inter-centroid offsets, shape ``(E, 3)``.
            distances: Float tensor of euclidean distances, shape ``(E, 1)``.

        Returns:
            Edge embeddings, shape ``(E, edge_dim)``.
        """
        rel_emb = self.rel_embedding(rel_types)  # (E, rel_emb_dim)
        e = torch.cat([rel_emb, delta_xyz, distances], dim=-1)  # (E, 36)
        e = self.fc(e)
        e = self.norm(e)
        e = self.act(e)
        return e
