#!/usr/bin/env python3
"""Stage I evaluation: held-out relation classification accuracy + figures.

Loads a Stage I checkpoint, runs the held-out test split through the SSGE +
RelationClassificationHead, and produces:

* ``results/stage1_classification.png`` — per-relation confusion matrix
* ``results/training_curve.png`` — loss + val accuracy over Stage I steps
* ``results/stage1_eval.json`` — overall + per-relation accuracy numbers
* Markdown table ``results/stage1_eval_table.md`` for paste-into-writeup

Usage::

    uv run python scripts/eval_stage1.py \\
        --config configs/train_stage1.yaml \\
        --checkpoint checkpoints/stage1_classproject/best.pt \\
        --log checkpoints/stage1_classproject/log.json \\
        --output-dir results/
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch_geometric.loader import DataLoader

from sg_pi05.models.grounding_head import RelationClassificationHead
from sg_pi05.models.ssge import SpatialSceneGraphEncoder
from sg_pi05.perception.relation_computer import SpatialRelationComputer
from sg_pi05.training.dataset import SceneGraphRelationDataset, build_stage1_split

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--log", type=str, default=None, help="Path to training log.json (for the curve plot)")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_cfg = cfg["model"]

    ssge = SpatialSceneGraphEncoder(
        clip_dim=model_cfg.get("clip_dim", 512),
        pos_dim=model_cfg.get("pos_dim", 3),
        bbox_dim=model_cfg.get("bbox_dim", 3),
        hidden_dim=model_cfg.get("hidden_dim", 256),
        edge_dim=model_cfg.get("edge_dim", 64),
        n_rel_types=model_cfg.get("n_rel_types", 8),
        rel_emb_dim=model_cfg.get("rel_emb_dim", 32),
        n_heads=model_cfg.get("n_heads", 4),
        n_gat_layers=model_cfg.get("n_gat_layers", 2),
        token_dim=model_cfg.get("token_dim", 2048),
        dropout=model_cfg.get("dropout", 0.1),
    ).to(args.device)
    ssge.load_state_dict(ckpt["ssge"])
    ssge.eval()

    head = RelationClassificationHead(
        node_dim=model_cfg.get("hidden_dim", 256),
        edge_dim=model_cfg.get("edge_dim", 64),
        hidden_dim=128,
        n_rel_types=model_cfg.get("n_rel_types", 8),
    ).to(args.device)
    head.load_state_dict(ckpt["head"])
    head.eval()

    seed = cfg.get("seed", 42)
    sg_root = Path(cfg["data"]["scene_graph_root"])
    _, _, test_paths = build_stage1_split(
        sg_root,
        train_ratio=cfg["data"].get("train_ratio", 0.8),
        val_ratio=cfg["data"].get("val_ratio", 0.1),
        seed=seed,
    )
    test_ds = SceneGraphRelationDataset(test_paths)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    logger.info("Held-out test set: %d graph snapshots", len(test_ds))

    n_classes = model_cfg.get("n_rel_types", 8)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    total_correct = 0
    total_edges = 0

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(args.device)
            if batch.rel_types_target.numel() == 0:
                continue
            delta_xyz = batch.delta_xyz.float()
            distances = batch.distances.float()
            _, h_node = ssge(
                x_raw=batch.x.float(),
                edge_index=batch.edge_index,
                rel_types=batch.rel_types_input,
                delta_xyz=delta_xyz,
                distances=distances,
            )
            e_proj = ssge.edge_proj(batch.rel_types_input, delta_xyz, distances)
            logits = head(h_node, batch.edge_index, e_proj)
            preds = logits.argmax(dim=-1)
            total_correct += (preds == batch.rel_types_target).float().sum().item()
            total_edges += batch.rel_types_target.numel()
            for t, p in zip(batch.rel_types_target.tolist(), preds.tolist()):
                confusion[t, p] += 1

    overall = total_correct / max(1, total_edges)
    rel_names = SpatialRelationComputer.RELATION_TYPES[:n_classes]
    per_class = []
    for i, name in enumerate(rel_names):
        denom = confusion[i].sum()
        acc = (confusion[i, i] / denom) if denom > 0 else float("nan")
        per_class.append({"relation": name, "accuracy": float(acc), "support": int(denom)})

    eval_summary = {
        "checkpoint": str(args.checkpoint),
        "n_test_edges": int(total_edges),
        "overall_accuracy": float(overall),
        "per_relation": per_class,
        "confusion_matrix": confusion.tolist(),
        "step": int(ckpt.get("step", -1)),
        "best_val_acc": float(ckpt.get("best_val_acc", -1.0)),
    }
    with open(output_dir / "stage1_eval.json", "w") as f:
        json.dump(eval_summary, f, indent=2)
    logger.info("Overall test accuracy: %.4f over %d edges", overall, total_edges)

    # ---- Confusion matrix figure -----------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(confusion / confusion.sum(axis=1, keepdims=True).clip(min=1), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(rel_names, rotation=45, ha="right")
    ax.set_yticklabels(rel_names)
    ax.set_xlabel("Predicted relation")
    ax.set_ylabel("Ground-truth relation")
    ax.set_title(f"Stage I held-out classification: overall acc = {overall:.3f}")
    for i in range(n_classes):
        for j in range(n_classes):
            v = confusion[i, j]
            if v == 0:
                continue
            color = "white" if (confusion[i].max() > 0 and v / confusion[i].max() > 0.5) else "black"
            ax.text(j, i, str(int(v)), ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalized rate")
    fig.tight_layout()
    fig.savefig(output_dir / "stage1_classification.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Training-curve figure -------------------------------------------
    if args.log and Path(args.log).exists():
        with open(args.log) as f:
            log = json.load(f)
        train_log = log.get("train", [])
        val_log = log.get("val", [])
        if train_log:
            fig, ax_loss = plt.subplots(figsize=(7, 4))
            ax_acc = ax_loss.twinx()
            tr_steps = [r["step"] for r in train_log]
            tr_loss = [r["loss"] for r in train_log]
            tr_acc = [r["acc"] for r in train_log]
            ax_loss.plot(tr_steps, tr_loss, color="tab:blue", alpha=0.6, label="train loss")
            ax_acc.plot(tr_steps, tr_acc, color="tab:orange", alpha=0.4, label="train acc", linestyle=":")
            if val_log:
                v_steps = [r["step"] for r in val_log]
                v_loss = [r["loss"] for r in val_log]
                v_acc = [r["acc"] for r in val_log]
                ax_loss.plot(v_steps, v_loss, color="tab:blue", marker="o", label="val loss")
                ax_acc.plot(v_steps, v_acc, color="tab:orange", marker="o", label="val acc")
            ax_loss.set_xlabel("step")
            ax_loss.set_ylabel("cross-entropy loss", color="tab:blue")
            ax_acc.set_ylabel("relation classification accuracy", color="tab:orange")
            ax_acc.set_ylim(0.0, 1.0)
            ax_loss.set_title("Stage I training: relation classification")
            lines1, labels1 = ax_loss.get_legend_handles_labels()
            lines2, labels2 = ax_acc.get_legend_handles_labels()
            ax_loss.legend(lines1 + lines2, labels1 + labels2, loc="center right")
            fig.tight_layout()
            fig.savefig(output_dir / "training_curve.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    # ---- Markdown table for the writeup ----------------------------------
    md_lines = ["| Relation | Per-class Accuracy | Support |", "|---|---|---|"]
    for row in per_class:
        acc_str = "n/a" if np.isnan(row["accuracy"]) else f"{row['accuracy']:.3f}"
        md_lines.append(f"| `{row['relation']}` | {acc_str} | {row['support']} |")
    md_lines.append(f"| **Overall** | **{overall:.3f}** | **{total_edges}** |")
    (output_dir / "stage1_eval_table.md").write_text("\n".join(md_lines) + "\n")
    logger.info("Wrote eval artifacts to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
