"""Spatial Scene Graph Encoder: 2-layer GATv2 with edge features + token projector."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv

from sg_pi05.models.edge_proj import EdgeProjection
from sg_pi05.models.node_proj import NodeProjection


class SpatialSceneGraphEncoder(nn.Module):
    """Encodes a 3D object-relational scene graph into a sequence of prefix tokens.

    Pipeline per forward pass:
        1. Project raw node features (CLIP + centroid + bbox) into hidden dim via
           :class:`NodeProjection`.
        2. Project edge features (relation type + delta_xyz + distance) into edge dim via
           :class:`EdgeProjection`.
        3. Apply two GATv2 layers with multi-head attention, edge-conditioned via the
           projected edge features. Each layer adds a residual + LayerNorm.
        4. Project the final node embeddings to ``token_dim`` (matches PaliGemma hidden
           size) via a single linear layer; these are the graph tokens that get injected
           into pi0.5's prefix-token stream.

    Args:
        clip_dim: Input CLIP embedding dimensionality (default 512).
        pos_dim: Centroid dimensionality (default 3).
        bbox_dim: Bounding-box dimensionality (default 3).
        hidden_dim: GNN hidden dimensionality (default 256).
        edge_dim: Edge embedding dimensionality (default 64).
        n_rel_types: Number of relation classes (default 8).
        rel_emb_dim: Relation type embedding dim (default 32).
        n_heads: Number of GATv2 attention heads (default 4).
        n_gat_layers: Number of GATv2 layers (default 2).
        token_dim: Output token dimensionality, matching pi0.5's prefix dim
            (default 2048 for PaliGemma + Gemma-3B).
        dropout: Dropout rate inside GATv2 attention (default 0.1).
    """

    def __init__(
        self,
        clip_dim: int = 512,
        pos_dim: int = 3,
        bbox_dim: int = 3,
        hidden_dim: int = 256,
        edge_dim: int = 64,
        n_rel_types: int = 8,
        rel_emb_dim: int = 32,
        n_heads: int = 4,
        n_gat_layers: int = 2,
        token_dim: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.token_dim = token_dim
        self.n_gat_layers = n_gat_layers

        self.node_proj = NodeProjection(
            clip_dim=clip_dim,
            pos_dim=pos_dim,
            bbox_dim=bbox_dim,
            hidden_dim=hidden_dim,
        )
        self.edge_proj = EdgeProjection(
            n_rel_types=n_rel_types,
            rel_emb_dim=rel_emb_dim,
            edge_dim=edge_dim,
        )

        # Multi-head GATv2: each head outputs hidden_dim // n_heads, concat to hidden_dim.
        if hidden_dim % n_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads})")
        per_head_dim = hidden_dim // n_heads
        self.gat_layers = nn.ModuleList(
            [
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=per_head_dim,
                    heads=n_heads,
                    concat=True,
                    edge_dim=edge_dim,
                    dropout=dropout,
                    add_self_loops=False,
                )
                for _ in range(n_gat_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_gat_layers)])

        self.token_proj = nn.Linear(hidden_dim, token_dim)

    def forward(
        self,
        x_raw: torch.Tensor,
        edge_index: torch.Tensor,
        rel_types: torch.Tensor,
        delta_xyz: torch.Tensor,
        distances: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a (possibly batched) scene graph.

        Args:
            x_raw: Raw node features ``(N, clip_dim + pos_dim + bbox_dim)``.
            edge_index: Long tensor ``(2, E)`` of (src, dst) indices.
            rel_types: Long tensor ``(E,)`` of relation type indices.
            delta_xyz: Float tensor ``(E, 3)`` of inter-centroid offsets.
            distances: Float tensor ``(E, 1)`` of euclidean distances.

        Returns:
            Tuple of:
                * ``graph_tokens``: ``(N, token_dim)`` — pi0.5-compatible prefix tokens.
                * ``h``: ``(N, hidden_dim)`` — GNN node embeddings (used by L_rel).
        """
        # 1. Project node and edge features.
        h = self.node_proj(x_raw)  # (N, hidden_dim)
        if rel_types.numel() > 0:
            e_proj = self.edge_proj(rel_types, delta_xyz, distances)  # (E, edge_dim)
        else:
            e_proj = torch.zeros(0, self.edge_dim, device=h.device, dtype=h.dtype)

        # 2. GATv2 layers with residual + LayerNorm.
        for conv, norm in zip(self.gat_layers, self.norms):
            if edge_index.numel() == 0:
                # No edges: GATv2Conv with empty edge_index would still work
                # (each node has no neighbors, output is just the linear transform of itself
                # via the self-loop branch), but we pass a no-op residual to stay safe.
                h_new = h
            else:
                h_new = conv(h, edge_index, edge_attr=e_proj)
            h = norm(h + h_new)

        # 3. Project to token dimension.
        graph_tokens = self.token_proj(h)  # (N, token_dim)
        return graph_tokens, h
