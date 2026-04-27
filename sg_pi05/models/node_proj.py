"""Node feature projection: (CLIP + centroid + bbox) -> 256-d hidden."""

from __future__ import annotations

import torch
import torch.nn as nn


class NodeProjection(nn.Module):
    """Projects raw node features into the SSGE hidden dimension.

    Raw input layout per node: ``[clip_emb (clip_dim) | centroid (pos_dim) | bbox (bbox_dim)]``.
    Default 512 + 3 + 3 = 518.

    Args:
        clip_dim: Dimensionality of the CLIP embedding component.
        pos_dim: Dimensionality of the centroid (default 3 for xyz).
        bbox_dim: Dimensionality of the bounding-box dims (default 3 for whd).
        hidden_dim: Output node feature dimensionality.
    """

    def __init__(
        self,
        clip_dim: int = 512,
        pos_dim: int = 3,
        bbox_dim: int = 3,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.in_dim = clip_dim + pos_dim + bbox_dim
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(self.in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``(N, in_dim)`` -> ``(N, hidden_dim)``.

        Args:
            x: Raw node features, shape ``(N, in_dim)``.

        Returns:
            Projected node features, shape ``(N, hidden_dim)``.
        """
        h = self.fc1(x)
        h = self.norm1(h)
        h = self.act(h)
        h = self.fc2(h)
        h = self.norm2(h)
        return h
