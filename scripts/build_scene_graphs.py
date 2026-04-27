#!/usr/bin/env python3
"""Offline scene graph construction for LIBERO episodes.

"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml
from tqdm import tqdm

from sg_pi05.perception.scene_graph_builder import SceneGraphBuilder
from sg_pi05.utils.logging import finish, init_wandb, log_config_yaml, log_metrics
from sg_pi05.utils.seed import set_seed

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Offline scene graph construction for LIBERO episodes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory with LIBERO HDF5 episodes.")
    parser.add_argument("--output-dir", type=str, required=True, help="Where to save scene graph JSONs.")
    parser.add_argument(
        "--replay-from-states",
        action="store_true",
        help="Replay from stored MuJoCo states for determinism (avoids action replay drift).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--resume", action="store_true", help="Skip episodes that already have output files.")
    parser.add_argument("--max-episodes", type=int, default=None, help="Limit number of episodes for testing.")
    parser.add_argument(
        "--max-demos-per-file",
        type=int,
        default=None,
        help="Limit number of demo groups processed per HDF5 file (e.g., 5 to use only the first 5 demos per task).",
    )
    return parser.parse_args()


def find_hdf5_files(input_dir: Path) -> list[Path]:
    """Recursively find all HDF5 files in a directory.

    Args:
        input_dir: Root directory to search.

    Returns:
        Sorted list of HDF5 file paths.
    """
    patterns = ["**/*.hdf5", "**/*.h5"]
    files: set[Path] = set()
    for pattern in patterns:
        files.update(input_dir.glob(pattern))
    return sorted(files)


def episode_name_from_path(hdf5_path: Path, input_dir: Path) -> str:
    """Derive a unique episode name from the HDF5 file path.

    Strips the input directory prefix and file extension to produce
    a name like ``suite_name/task/demo_0``.

    Args:
        hdf5_path: Path to the HDF5 file.
        input_dir: Root input directory.

    Returns:
        Episode name string suitable for use as a directory name.
    """
    relative = hdf5_path.relative_to(input_dir)
    return str(relative.with_suffix(""))


def load_episode_data(
    hdf5_path: Path,
    replay_from_states: bool,
    max_demos_per_file: int | None = None,
) -> dict[str, Any]:
    """Load RGB observations and instruction from a LIBERO HDF5 episode.

    Args:
        hdf5_path: Path to the HDF5 file.
        replay_from_states: If True, use state-based replay data keys.
        max_demos_per_file: If set, only process the first N demo groups per file.

    Returns:
        Dict with keys ``"rgb_obs"`` (list of (H, W, 3) uint8 arrays),
        ``"instruction"`` (str), and ``"n_timesteps"`` (int).
    """
    with h5py.File(str(hdf5_path), "r") as f:
        # LIBERO stores demos under "data/demo_*" groups.
        # Find the first demo group (single-demo files) or iterate.
        if "data" in f:
            demo_keys = sorted([k for k in f["data"].keys() if k.startswith("demo")])
            if len(demo_keys) == 0:
                raise ValueError(f"No demo groups found in {hdf5_path}")
            if max_demos_per_file is not None:
                demo_keys = demo_keys[:max_demos_per_file]

            results: list[dict[str, Any]] = []
            for demo_key in demo_keys:
                demo_grp = f["data"][demo_key]

                # RGB observations.
                obs_key = "states/rgb" if replay_from_states else "obs/agentview_rgb"
                # Try common LIBERO observation key names.
                rgb_key = None
                for candidate in [obs_key, "obs/agentview_rgb", "obs/rgb", "obs/image"]:
                    if candidate in demo_grp:
                        rgb_key = candidate
                        break
                if rgb_key is None:
                    raise KeyError(f"No RGB observation key found in {hdf5_path}/{demo_key}. Keys: {list(demo_grp.keys())}")

                rgb_obs = demo_grp[rgb_key][:]  # (T, H, W, 3)

                # Instruction: stored as attribute, dataset, or inside problem_info JSON.
                instruction = ""
                if "instruction" in demo_grp.attrs:
                    instruction = demo_grp.attrs["instruction"]
                elif "instruction" in f.attrs:
                    instruction = f.attrs["instruction"]
                elif "task" in f.attrs:
                    instruction = f.attrs["task"]
                elif "language_instruction" in demo_grp.attrs:
                    instruction = demo_grp.attrs["language_instruction"]
                elif "data" in f and "problem_info" in f["data"].attrs:
                    # LIBERO native HDF5: language_instruction lives inside
                    # f["data"].attrs["problem_info"] as a JSON string.
                    import json as _json

                    pi_raw = f["data"].attrs["problem_info"]
                    if isinstance(pi_raw, bytes):
                        pi_raw = pi_raw.decode("utf-8")
                    try:
                        pi = _json.loads(pi_raw)
                        instruction = pi.get("language_instruction", "")
                    except Exception:
                        instruction = ""

                if isinstance(instruction, bytes):
                    instruction = instruction.decode("utf-8")

                results.append({
                    "demo_key": demo_key,
                    "rgb_obs": rgb_obs,
                    "instruction": instruction,
                    "n_timesteps": rgb_obs.shape[0],
                })

            return {"demos": results, "path": str(hdf5_path)}
        else:
            raise ValueError(f"Unexpected HDF5 structure in {hdf5_path}. Top-level keys: {list(f.keys())}")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file.

    Args:
        path: Path to the file.

    Returns:
        Hex digest string.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_scene_graph(sg: dict, output_path: Path) -> None:
    """Save a scene graph dict to a JSON file.

    Args:
        sg: Scene graph dict as returned by SceneGraphBuilder.build().
        output_path: Path to write the JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(sg, f, separators=(",", ":"))


def count_sg_files(episode_dir: Path) -> int:
    """Count scene graph JSON files in an episode output directory.

    Args:
        episode_dir: Path to the episode output directory.

    Returns:
        Number of sg_*.json files.
    """
    if not episode_dir.exists():
        return 0
    return len(list(episode_dir.glob("sg_*.json")))


def generate_manifest(output_dir: Path) -> dict[str, Any]:
    """Generate a manifest of all scene graph files with checksums.

    Args:
        output_dir: Root output directory containing episode subdirectories.

    Returns:
        Manifest dict with episode count, total scene graphs, per-episode
        file lists, and SHA-256 checksums.
    """
    manifest: dict[str, Any] = {
        "episode_count": 0,
        "total_scene_graphs": 0,
        "episodes": {},
    }

    episode_dirs = sorted([d for d in output_dir.iterdir() if d.is_dir()])

    for episode_dir in tqdm(episode_dirs, desc="Generating manifest", unit="episode"):
        sg_files = sorted(episode_dir.rglob("sg_*.json"))
        if not sg_files:
            continue

        # Recursively handle nested episode directories.
        relative_dir = episode_dir.relative_to(output_dir)
        episode_name = str(relative_dir)

        file_entries: list[dict[str, str]] = []
        for sg_file in sg_files:
            relative_path = str(sg_file.relative_to(output_dir))
            checksum = sha256_file(sg_file)
            file_entries.append({"path": relative_path, "sha256": checksum})

        manifest["episodes"][episode_name] = {
            "n_scene_graphs": len(sg_files),
            "files": file_entries,
        }
        manifest["total_scene_graphs"] += len(sg_files)
        manifest["episode_count"] += 1

    return manifest


def _collect_all_sg_files(output_dir: Path) -> list[Path]:
    """Collect all scene graph JSON files recursively for manifest generation.

    Args:
        output_dir: Root output directory.

    Returns:
        Sorted list of all sg_*.json file paths.
    """
    return sorted(output_dir.rglob("sg_*.json"))


def main() -> None:
    """Main entry point for offline scene graph construction."""
    args = parse_args()

    # Set seed for reproducibility.
    set_seed(args.seed)

    # Configure logging.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Load config.
    config_path = Path(args.config)
    with open(config_path) as f:
        config = yaml.safe_load(f)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize W&B logging.
    run = init_wandb(
        config={
            **config,
            "script": "build_scene_graphs",
            "input_dir": str(input_dir),
            "output_dir": str(output_dir),
            "seed": args.seed,
            "replay_from_states": args.replay_from_states,
            "resume": args.resume,
            "max_episodes": args.max_episodes,
        },
        project="deeprob-rat/sg-pi05",
        name=f"scene_graphs_seed{args.seed}",
        tags=["scene-graph-construction", "offline"],
    )
    log_config_yaml(config_path)

    # Initialize SceneGraphBuilder.
    logger.info("Initializing SceneGraphBuilder...")
    builder = SceneGraphBuilder(config)
    logger.info("SceneGraphBuilder initialized.")

    # Find all HDF5 episode files.
    hdf5_files = find_hdf5_files(input_dir)
    if args.max_episodes is not None:
        hdf5_files = hdf5_files[: args.max_episodes]
    logger.info("Found %d HDF5 files in %s", len(hdf5_files), input_dir)

    # Processing stats.
    total_episodes_processed = 0
    total_episodes_skipped = 0
    total_episodes_failed = 0
    total_scene_graphs = 0
    failed_episodes: list[dict[str, str]] = []
    start_time = time.time()

    # Process episodes.
    for file_idx, hdf5_path in enumerate(tqdm(hdf5_files, desc="Processing episodes", unit="file")):
        ep_name = episode_name_from_path(hdf5_path, input_dir)

        try:
            # Load episode data (may contain multiple demos).
            episode_data = load_episode_data(
                hdf5_path, args.replay_from_states, max_demos_per_file=args.max_demos_per_file
            )
            demos = episode_data["demos"]

            for demo in demos:
                demo_key = demo["demo_key"]
                demo_ep_name = f"{ep_name}/{demo_key}"
                demo_output_dir = output_dir / demo_ep_name

                # Check resume: skip if output already exists with files.
                if args.resume and count_sg_files(demo_output_dir) > 0:
                    total_episodes_skipped += 1
                    logger.debug("Skipping %s (already processed, %d SGs found)", demo_ep_name, count_sg_files(demo_output_dir))
                    continue

                rgb_obs: np.ndarray = demo["rgb_obs"]
                instruction: str = demo["instruction"]
                n_timesteps: int = demo["n_timesteps"]

                # Reset builder state for new episode.
                builder.reset()

                episode_sg_count = 0
                for t in range(n_timesteps):
                    rgb_frame = rgb_obs[t]  # (H, W, 3) uint8

                    sg = builder.build(rgb_frame, instruction, t)
                    if sg is not None:
                        sg_path = demo_output_dir / f"sg_{t:06d}.json"
                        save_scene_graph(sg, sg_path)
                        episode_sg_count += 1

                total_scene_graphs += episode_sg_count
                total_episodes_processed += 1

                logger.debug(
                    "Episode %s: %d/%d timesteps produced scene graphs",
                    demo_ep_name,
                    episode_sg_count,
                    n_timesteps,
                )

        except Exception:
            total_episodes_failed += 1
            error_msg = traceback.format_exc()
            failed_episodes.append({"episode": ep_name, "error": error_msg})
            logger.error("Failed to process %s:\n%s", ep_name, error_msg)
            continue

        # Log progress to W&B every 100 files.
        if (file_idx + 1) % 100 == 0:
            elapsed = time.time() - start_time
            eps_per_sec = (total_episodes_processed + total_episodes_skipped) / max(elapsed, 1e-6)
            log_metrics(
                {
                    "progress/files_processed": file_idx + 1,
                    "progress/episodes_processed": total_episodes_processed,
                    "progress/episodes_skipped": total_episodes_skipped,
                    "progress/episodes_failed": total_episodes_failed,
                    "progress/total_scene_graphs": total_scene_graphs,
                    "progress/episodes_per_sec": eps_per_sec,
                },
                step=file_idx + 1,
            )

    elapsed_total = time.time() - start_time

    # Log final stats.
    logger.info("=" * 60)
    logger.info("Scene graph construction complete.")
    logger.info("  Episodes processed: %d", total_episodes_processed)
    logger.info("  Episodes skipped (resume): %d", total_episodes_skipped)
    logger.info("  Episodes failed: %d", total_episodes_failed)
    logger.info("  Total scene graphs: %d", total_scene_graphs)
    logger.info("  Total time: %.1fs", elapsed_total)
    logger.info("=" * 60)

    if failed_episodes:
        logger.warning("Failed episodes:")
        for fe in failed_episodes:
            logger.warning("  %s: %s", fe["episode"], fe["error"].splitlines()[-1])

    # Generate manifest.
    logger.info("Generating manifest.json...")
    manifest = generate_manifest(output_dir)
    manifest["metadata"] = {
        "seed": args.seed,
        "config": str(config_path),
        "input_dir": str(input_dir),
        "replay_from_states": args.replay_from_states,
        "total_time_seconds": round(elapsed_total, 2),
        "episodes_processed": total_episodes_processed,
        "episodes_skipped": total_episodes_skipped,
        "episodes_failed": total_episodes_failed,
        "failed_episodes": [fe["episode"] for fe in failed_episodes],
    }

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Manifest written to %s", manifest_path)

    # Log final metrics to W&B.
    log_metrics(
        {
            "final/episodes_processed": total_episodes_processed,
            "final/episodes_skipped": total_episodes_skipped,
            "final/episodes_failed": total_episodes_failed,
            "final/total_scene_graphs": total_scene_graphs,
            "final/total_time_seconds": elapsed_total,
        },
        step=len(hdf5_files),
    )

    # Finish W&B run.
    finish()


if __name__ == "__main__":
    main()
