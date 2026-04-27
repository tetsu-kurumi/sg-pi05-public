"""Scene-graph dataset for Stage I relation classification.

Loads cached scene-graph JSON files (produced by
``scripts/build_scene_graphs.py``) and yields PyG ``Data`` objects suitable
for relation-classification training.

For Stage I, the per-edge ``rel_type`` is **masked out** in the input and used
only as the target. This forces the GNN to recover the spatial relation from
geometric features (delta_xyz, distance) + node features, which is the
representation we want SSGE to learn before Stage II joins the backbone.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from sg_pi05.perception.scene_graph_builder import SceneGraphBuilder

logger = logging.getLogger(__name__)


def _find_scene_graph_jsons(root: Path) -> list[Path]:
    """Return all scene-graph JSON files under ``root`` (recursive)."""
    return sorted(root.rglob("sg_*.json"))


def _episode_id(path: Path, root: Path) -> str:
    """Return a stable per-episode identifier (``<task>/<demo>``).

    ``build_scene_graphs.py`` writes files at ``<root>/<task>/<demo>/sg_XXXXXX.json``,
    so the parent directory of the JSON file uniquely identifies the episode.
    """
    rel = path.relative_to(root)
    parts = rel.parts
    # Drop the trailing filename; the rest is the episode key.
    if len(parts) >= 2:
        return "/".join(parts[:-1])
    return path.stem


def _task_id(path: Path, root: Path) -> str:
    """Return the task-level identifier (top-level subdirectory under ``root``).

    Used for stratified train/val/test splits so each split contains scenes from
    every LIBERO-Spatial task.
    """
    rel = path.relative_to(root)
    return rel.parts[0] if len(rel.parts) >= 1 else "_root"


class SceneGraphRelationDataset(Dataset):
    """A torch ``Dataset`` of scene-graph snapshots for relation classification.

    Each item is a PyG ``Data`` object with:

    * ``x``: ``(N, 518)`` node features (CLIP + centroid + bbox).
    * ``edge_index``: ``(2, E)`` edge connectivity.
    * ``rel_types_input``: ``(E,)`` long, **all zeros** — masked input.
    * ``rel_types_target``: ``(E,)`` long, ground-truth rel types for ``L_rel``.
    * ``delta_xyz``: ``(E, 3)`` float.
    * ``distances``: ``(E, 1)`` float.

    Args:
        json_paths: Paths to scene-graph JSON files to include.
        skip_empty: If True (default), skip graphs with zero edges (no targets).
    """

    def __init__(self, json_paths: list[Path], skip_empty: bool = True) -> None:
        self.json_paths = list(json_paths)
        self.skip_empty = skip_empty
        if skip_empty:
            kept = []
            for p in self.json_paths:
                try:
                    with open(p) as f:
                        sg = json.load(f)
                    if len(sg.get("edges", [])) > 0 and len(sg.get("nodes", [])) > 0:
                        kept.append(p)
                except Exception as exc:  # noqa: BLE001 - tolerant during dataset build
                    logger.warning("Skipping unreadable scene graph %s: %s", p, exc)
            logger.info(
                "SceneGraphRelationDataset: kept %d / %d JSONs after filtering empty graphs",
                len(kept),
                len(self.json_paths),
            )
            self.json_paths = kept

    def __len__(self) -> int:
        return len(self.json_paths)

    def __getitem__(self, idx: int) -> Data:
        path = self.json_paths[idx]
        with open(path) as f:
            sg_json = json.load(f)
        data = SceneGraphBuilder.to_pyg_data(sg_json)

        # Pull the geometric-only edge features out of edge_attr (one-hot[0:8],
        # delta_xyz[8:11], distance[11:12], padding[12:36]).
        if data.edge_attr.shape[0] > 0:
            delta_xyz = data.edge_attr[:, 8:11].clone()
            distances = data.edge_attr[:, 11:12].clone()
        else:
            delta_xyz = torch.zeros((0, 3), dtype=torch.float32)
            distances = torch.zeros((0, 1), dtype=torch.float32)

        rel_types_target = data.rel_types
        # Mask rel_type input: replace with index 0 ("unknown") so the GNN can't
        # trivially read the answer off the edge embedding.
        rel_types_input = torch.zeros_like(rel_types_target)

        return Data(
            x=data.x,
            edge_index=data.edge_index,
            rel_types_input=rel_types_input,
            rel_types_target=rel_types_target,
            delta_xyz=delta_xyz,
            distances=distances,
            num_nodes=data.x.shape[0],
        )


def build_stage1_split(
    scene_graph_root: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Stratified-by-task split over scene-graph JSONs.

    Splits at the **episode** level (not per-frame) so frames from the same
    demo never appear across train/val/test.

    Args:
        scene_graph_root: Root directory of cached scene-graph JSONs.
        train_ratio: Fraction of episodes assigned to the train split.
        val_ratio: Fraction of episodes assigned to the val split.
        seed: RNG seed for the per-task episode shuffle.

    Returns:
        Tuple of ``(train, val, test)`` lists of JSON file paths.
    """
    all_json = _find_scene_graph_jsons(scene_graph_root)
    if not all_json:
        raise RuntimeError(f"No scene-graph JSON files found under {scene_graph_root}")

    # Group JSONs by (task, episode) for episode-level splitting.
    by_episode: dict[str, list[Path]] = {}
    task_of_episode: dict[str, str] = {}
    for p in all_json:
        ep = _episode_id(p, scene_graph_root)
        by_episode.setdefault(ep, []).append(p)
        task_of_episode[ep] = _task_id(p, scene_graph_root)

    # Per-task episode lists, stratified.
    by_task: dict[str, list[str]] = {}
    for ep, t in task_of_episode.items():
        by_task.setdefault(t, []).append(ep)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for task, episodes in by_task.items():
        rng.shuffle(episodes)
        n = len(episodes)
        if n >= 3:
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            # Ensure at least 1 episode in val and test when possible.
            if n - n_train - n_val < 1:
                n_train = max(1, n - n_val - 1)
        elif n == 2:
            n_train, n_val = 1, 0
        else:  # n == 1
            n_train, n_val = 1, 0
        train_eps = episodes[:n_train]
        val_eps = episodes[n_train : n_train + n_val]
        test_eps = episodes[n_train + n_val :]
        for ep in train_eps:
            train.extend(by_episode[ep])
        for ep in val_eps:
            val.extend(by_episode[ep])
        for ep in test_eps:
            test.extend(by_episode[ep])

    logger.info(
        "Stage I split: %d train, %d val, %d test JSONs (across %d tasks, %d episodes)",
        len(train),
        len(val),
        len(test),
        len(by_task),
        len(by_episode),
    )
    return train, val, test
