#!/usr/bin/env python3
"""Stage I trainer for SG-pi0.5: GNN relation classification only.

Trains the SSGE module + RelationClassificationHead on cached scene-graph
JSON files. The pi0.5 backbone and action expert are not part of Stage I.

Usage::

    uv run python scripts/train_stage1.py \\
        --config configs/train_stage1.yaml \\
        --output-dir checkpoints/stage1_classproject/
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch_geometric.loader import DataLoader

from sg_pi05.models.grounding_head import RelationClassificationHead
from sg_pi05.models.ssge import SpatialSceneGraphEncoder
from sg_pi05.training.dataset import SceneGraphRelationDataset, build_stage1_split

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI + config
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage I SSGE pretraining")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="checkpoints/stage1_classproject")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    parser.add_argument("--max-steps", type=int, default=None, help="Override config max_steps")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@dataclass
class TrainState:
    step: int = 0
    best_val_acc: float = 0.0
    best_step: int = 0


def set_seed(seed: int) -> None:
    """Configure PyTorch / NumPy / Python RNGs for determinism."""
    import os
    import random

    import numpy as np

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_cfg: dict, device: str) -> tuple[SpatialSceneGraphEncoder, RelationClassificationHead]:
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
    ).to(device)

    head = RelationClassificationHead(
        node_dim=model_cfg.get("hidden_dim", 256),
        edge_dim=model_cfg.get("edge_dim", 64),
        hidden_dim=128,
        n_rel_types=model_cfg.get("n_rel_types", 8),
    ).to(device)

    return ssge, head


def build_scheduler(optimizer, sched_cfg: dict):
    """LinearLR warmup followed by CosineAnnealingLR (per CLAUDE.md rules)."""
    warmup_steps = sched_cfg.get("warmup_steps", 200)
    total_steps = sched_cfg.get("total_steps", 5000)
    cosine_steps = max(1, total_steps - warmup_steps)

    warmup = LinearLR(
        optimizer,
        start_factor=1e-2,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=cosine_steps,
        eta_min=1e-6,
    )
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


def forward_step(
    batch,
    ssge: SpatialSceneGraphEncoder,
    head: RelationClassificationHead,
    device: str,
) -> tuple[torch.Tensor, dict]:
    """Run one forward pass: returns (loss, metrics)."""
    batch = batch.to(device)
    if batch.rel_types_target.numel() == 0:
        # Empty batch: skip gracefully.
        zero = torch.tensor(0.0, device=device, requires_grad=True)
        return zero, {"loss": 0.0, "n_edges": 0, "acc": 0.0}

    # Build delta_xyz / distances tensors from the per-edge attributes.
    delta_xyz = batch.delta_xyz.float()
    distances = batch.distances.float()

    graph_tokens, h_node = ssge(
        x_raw=batch.x.float(),
        edge_index=batch.edge_index,
        rel_types=batch.rel_types_input,
        delta_xyz=delta_xyz,
        distances=distances,
    )

    # Build edge embeddings using the masked rel_types_input but feed the head
    # the post-projection edge embedding (we re-use ssge.edge_proj for this).
    e_proj = ssge.edge_proj(batch.rel_types_input, delta_xyz, distances)

    logits = head(h_node, batch.edge_index, e_proj)
    loss = head.compute_loss(logits, batch.rel_types_target)

    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        correct = (preds == batch.rel_types_target).float().sum().item()
        n_edges = batch.rel_types_target.numel()
        acc = correct / max(1, n_edges)
    return loss, {"loss": float(loss.item()), "n_edges": n_edges, "acc": acc}


def evaluate(
    loader,
    ssge: SpatialSceneGraphEncoder,
    head: RelationClassificationHead,
    device: str,
    max_batches: int | None = None,
) -> dict:
    ssge.eval()
    head.eval()
    total_loss = 0.0
    total_correct = 0
    total_edges = 0
    n_classes = head.fc2.out_features
    confusion = torch.zeros((n_classes, n_classes), dtype=torch.long)
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            batch = batch.to(device)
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
            loss = head.compute_loss(logits, batch.rel_types_target)
            preds = logits.argmax(dim=-1)
            total_loss += float(loss.item()) * batch.rel_types_target.numel()
            total_correct += (preds == batch.rel_types_target).float().sum().item()
            total_edges += batch.rel_types_target.numel()
            for t, p in zip(batch.rel_types_target.tolist(), preds.tolist()):
                confusion[t, p] += 1
    ssge.train()
    head.train()
    return {
        "loss": total_loss / max(1, total_edges),
        "acc": total_correct / max(1, total_edges),
        "n_edges": total_edges,
        "confusion": confusion.tolist(),
    }


def save_checkpoint(
    path: Path,
    ssge: SpatialSceneGraphEncoder,
    head: RelationClassificationHead,
    optimizer,
    state: TrainState,
    config: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ssge": ssge.state_dict(),
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": state.step,
            "best_val_acc": state.best_val_acc,
            "best_step": state.best_step,
            "config": config,
        },
        path,
    )


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    config = load_config(Path(args.config))
    seed = args.seed if args.seed is not None else config.get("seed", 42)
    set_seed(seed)
    config["_runtime"] = {"seed": seed, "device": args.device}

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config_used.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    # ---- Data ------------------------------------------------------------
    sg_root = Path(config["data"]["scene_graph_root"])
    train_paths, val_paths, test_paths = build_stage1_split(
        sg_root,
        train_ratio=config["data"].get("train_ratio", 0.8),
        val_ratio=config["data"].get("val_ratio", 0.1),
        seed=seed,
    )
    train_ds = SceneGraphRelationDataset(train_paths)
    val_ds = SceneGraphRelationDataset(val_paths)
    test_ds = SceneGraphRelationDataset(test_paths)
    logger.info("Dataset sizes: train=%d val=%d test=%d", len(train_ds), len(val_ds), len(test_ds))

    batch_size = int(config["data"].get("batch_size", 64))
    nw = int(config["data"].get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=nw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=nw)

    # ---- Model -----------------------------------------------------------
    ssge, head = build_model(config["model"], args.device)
    n_params = sum(p.numel() for p in ssge.parameters()) + sum(p.numel() for p in head.parameters())
    logger.info("Total trainable parameters: %d", n_params)

    optimizer = AdamW(
        list(ssge.parameters()) + list(head.parameters()),
        lr=config["optimizer"]["lr"],
        weight_decay=config["optimizer"].get("weight_decay", 0.01),
    )
    max_steps = args.max_steps or config["training"].get("max_steps", 5000)
    sched_cfg = dict(config["scheduler"])
    sched_cfg["total_steps"] = max_steps
    scheduler = build_scheduler(optimizer, sched_cfg)

    use_amp = config["training"].get("precision", "fp32") in {"fp16", "amp"}
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and args.device == "cuda")

    state = TrainState()
    log = {"train": [], "val": [], "test": None}

    log_every = int(config["training"].get("log_every", 50))
    eval_every = int(config["training"].get("eval_every", 500))
    save_every = int(config["training"].get("save_every", 1000))
    grad_clip = float(config["optimizer"].get("grad_clip_max_norm", 1.0))

    logger.info("Starting Stage I training: max_steps=%d batch_size=%d", max_steps, batch_size)
    t0 = time.time()
    train_iter = iter(train_loader)
    while state.step < max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        ssge.train()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                loss, metrics = forward_step(batch, ssge, head, args.device)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(ssge.parameters()) + list(head.parameters()), max_norm=grad_clip
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss, metrics = forward_step(batch, ssge, head, args.device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(ssge.parameters()) + list(head.parameters()), max_norm=grad_clip
            )
            optimizer.step()
        scheduler.step()
        state.step += 1

        if state.step % log_every == 0:
            log["train"].append({"step": state.step, **metrics, "lr": scheduler.get_last_lr()[0]})
            logger.info(
                "step %d/%d  loss=%.4f  acc=%.3f  edges=%d  lr=%.2e  elapsed=%.1fs",
                state.step,
                max_steps,
                metrics["loss"],
                metrics["acc"],
                metrics["n_edges"],
                scheduler.get_last_lr()[0],
                time.time() - t0,
            )

        if state.step % eval_every == 0 or state.step == max_steps:
            val_stats = evaluate(val_loader, ssge, head, args.device)
            log["val"].append({"step": state.step, **{k: v for k, v in val_stats.items() if k != "confusion"}})
            logger.info("[VAL] step %d  loss=%.4f  acc=%.3f", state.step, val_stats["loss"], val_stats["acc"])
            if val_stats["acc"] > state.best_val_acc:
                state.best_val_acc = val_stats["acc"]
                state.best_step = state.step
                save_checkpoint(output_dir / "best.pt", ssge, head, optimizer, state, config)

        if state.step % save_every == 0 or state.step == max_steps:
            save_checkpoint(output_dir / f"step_{state.step:06d}.pt", ssge, head, optimizer, state, config)

    save_checkpoint(output_dir / "final.pt", ssge, head, optimizer, state, config)

    # Final test set eval.
    test_stats = evaluate(test_loader, ssge, head, args.device)
    log["test"] = {k: v for k, v in test_stats.items() if k != "confusion"}
    log["test_confusion"] = test_stats["confusion"]
    logger.info(
        "[TEST] step %d  loss=%.4f  acc=%.3f  best_val_acc=%.3f@%d",
        state.step,
        test_stats["loss"],
        test_stats["acc"],
        state.best_val_acc,
        state.best_step,
    )

    with open(output_dir / "log.json", "w") as f:
        json.dump(log, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
