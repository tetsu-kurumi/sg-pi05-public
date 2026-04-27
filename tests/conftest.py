"""Shared test fixtures for GNN model tests."""

from __future__ import annotations

import torch
import pytest
from torch_geometric.data import Data, Batch


@pytest.fixture
def synthetic_scene_graph() -> Data:
    """4-object tabletop scene: bottle, bowl, block, mug with realistic geometry.

    Complete directed graph (12 edges).
    """
    n_nodes = 4

    # Node features: (N, 518) = CLIP(512) + centroid(3) + bbox(3)
    clip_embs = torch.randn(n_nodes, 512)
    clip_embs = clip_embs / clip_embs.norm(dim=-1, keepdim=True)
    centroids = torch.tensor([
        [0.10, 0.05, 0.30],  # bottle: left side
        [0.25, 0.05, 0.30],  # bowl: right side
        [0.10, 0.15, 0.30],  # block: front-left
        [0.25, 0.15, 0.42],  # mug: stacked on bowl
    ])
    bbox_dims = torch.tensor([
        [0.06, 0.06, 0.18],  # bottle
        [0.12, 0.12, 0.06],  # bowl
        [0.05, 0.05, 0.05],  # block
        [0.08, 0.06, 0.10],  # mug
    ])
    x = torch.cat([clip_embs, centroids, bbox_dims], dim=-1)  # (4, 518)

    # Complete directed graph edges (all pairs, no self-loops)
    src, dst = [], []
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j:
                src.append(i)
                dst.append(j)
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    n_edges = len(src)

    # Edge features
    rel_types = torch.randint(0, 8, (n_edges,))
    delta_xyz = centroids[dst] - centroids[src]  # compute actual deltas
    distances = delta_xyz.norm(dim=-1, keepdim=True)

    return Data(
        x=x,
        edge_index=edge_index,
        rel_types=rel_types,
        delta_xyz=delta_xyz,
        distances=distances,
        num_nodes=n_nodes,
    )


@pytest.fixture
def synthetic_batch(synthetic_scene_graph: Data) -> Batch:
    """Batch of 3 graphs: 4 nodes, 2 nodes, 1 node (edge case)."""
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

    # 1-node graph (edge case: no edges)
    g3 = Data(
        x=torch.randn(1, 518),
        edge_index=torch.zeros(2, 0, dtype=torch.long),
        rel_types=torch.zeros(0, dtype=torch.long),
        delta_xyz=torch.zeros(0, 3),
        distances=torch.zeros(0, 1),
        num_nodes=1,
    )

    return Batch.from_data_list([g1, g2, g3])
