"""
Generate BDDL task files for NON-spatial pick-only tasks in Libero.

Each scene has:
  - 1 target object (named in the instruction)
  - num_distractors distractor objects of different types, randomly placed
  - Language: "Pick up the {target_name}"
  - Goal:     (Lifted target_1)  -- success when the object is lifted above
                                    the table by LIFTED_Z_THRESHOLD.

No destination is given, so the instruction contains no spatial language.
This serves as a clean non-spatial baseline for comparing spatial-reasoning
models on instructions that don't require any relational reasoning.

Usage:
    python generate_nonspatial_bddl.py --output_dir ./bddl_files \
        --num_tasks 50 --num_distractors 2 --seed 0
"""

import argparse
import json
import os
import random
from generate_bddl import OBJECTS, FIXTURE_REGIONS


# Reachable workspace bounds on the table (matches generate_bddl.py):
#   x in [-0.20, 0.15]   front(+) / back(-) from robot
#   y in [ 0.05, 0.30]   left(+)  / right(-) from robot
WORKSPACE_X = (-0.20, 0.15)
WORKSPACE_Y = (0.05, 0.30)
MIN_SEP = 0.08            # minimum distance between any two object centres
PLACEMENT_HALF = 0.01     # half-width of each placement region


def _random_positions(n: int, rng: random.Random, max_attempts: int = 2000) -> list[tuple[float, float]]:
    """Sample n non-overlapping (x, y) positions inside the workspace."""
    positions: list[tuple[float, float]] = []
    for _ in range(n):
        for _ in range(max_attempts):
            x = rng.uniform(*WORKSPACE_X)
            y = rng.uniform(*WORKSPACE_Y)
            if all((x - px) ** 2 + (y - py) ** 2 >= MIN_SEP ** 2 for px, py in positions):
                positions.append((x, y))
                break
        else:
            raise RuntimeError(f"Failed to place object {len(positions) + 1}/{n} after {max_attempts} attempts")
    return positions


def make_bddl_nonspatial(
    target_key: str,
    distractor_keys: list[str],
    target_pos: tuple[float, float],
    distractor_positions: list[tuple[float, float]],
    task_idx: int,
) -> tuple[str, str]:
    """Generate a non-spatial BDDL string and a unique filename."""
    target_name = OBJECTS[target_key]
    h = PLACEMENT_HALF
    language = f"Pick up the {target_name}"

    # --- regions ---
    region_blocks = []
    tx, ty = target_pos
    region_blocks.append(f"""      (target_region
          (:target main_table)
          (:ranges (
              ({tx - h:.4f} {ty - h:.4f} {tx + h:.4f} {ty + h:.4f})
            )
          )
      )""")
    for i, (dx, dy) in enumerate(distractor_positions):
        region_blocks.append(f"""      (distractor_{i}_region
          (:target main_table)
          (:ranges (
              ({dx - h:.4f} {dy - h:.4f} {dx + h:.4f} {dy + h:.4f})
            )
          )
      )""")
    region_blocks.append(FIXTURE_REGIONS.lstrip())
    regions_str = "\n".join(region_blocks)

    # --- objects ---
    obj_lines = [f"    {target_key}_1 - {target_key}"]
    for dkey in distractor_keys:
        obj_lines.append(f"    {dkey}_1 - {dkey}")
    objects_section = "\n".join(obj_lines)

    # --- init ---
    init_lines = [f"    (On {target_key}_1 main_table_target_region)"]
    for i, dkey in enumerate(distractor_keys):
        init_lines.append(f"    (On {dkey}_1 main_table_distractor_{i}_region)")
    init_lines.append("    (On wooden_cabinet_1 main_table_cabinet_region)")
    init_section = "\n".join(init_lines)

    goal_section = f"    (And (Lifted {target_key}_1))"

    bddl = f"""(define (problem LIBERO_Tabletop_Manipulation)
  (:domain robosuite)
  (:language {language})
    (:regions
{regions_str}
    )

  (:fixtures
    main_table - table
    wooden_cabinet_1 - wooden_cabinet
  )

  (:objects
{objects_section}
  )

  (:obj_of_interest
    {target_key}_1
  )

  (:init
{init_section}
  )

  (:goal
{goal_section}
  )

)
"""

    safe_lang = "_".join(language.lower().split())
    filename = f"KITCHEN_SCENE_NONSPATIAL_{safe_lang}_t{task_idx:03d}.bddl"
    return bddl, filename


def generate_all(
    output_dir: str,
    num_tasks: int = 50,
    num_distractors: int = 2,
    seed: int = 0,
) -> list[dict]:
    """Generate `num_tasks` non-spatial BDDL files into `output_dir`.

    Args:
        output_dir: directory to write BDDL files into.
        num_tasks: how many tasks to generate.
        num_distractors: number of distractor objects per scene (different types from target).
        seed: RNG seed for reproducibility.
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = random.Random(seed)

    candidates = list(OBJECTS.keys())
    if num_distractors >= len(candidates):
        raise ValueError(
            f"num_distractors={num_distractors} but only {len(candidates) - 1} non-target objects available"
        )

    manifest: list[dict] = []
    for i in range(num_tasks):
        target = rng.choice(candidates)
        distractor_pool = [k for k in candidates if k != target]
        distractors = rng.sample(distractor_pool, num_distractors)

        positions = _random_positions(1 + num_distractors, rng=rng)
        target_pos = positions[0]
        distractor_positions = positions[1:]

        bddl_str, filename = make_bddl_nonspatial(
            target, distractors, target_pos, distractor_positions, task_idx=i
        )
        with open(os.path.join(output_dir, filename), "w") as f:
            f.write(bddl_str)

        manifest.append({
            "filename": filename,
            "task_type": "nonspatial",
            "target_object": target,
            "distractors": distractors,
            "target_pos": list(target_pos),
            "distractor_positions": [list(p) for p in distractor_positions],
        })

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Generated {len(manifest)} non-spatial BDDL files in {output_dir}")
    print(f"Manifest written to {manifest_path}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate non-spatial BDDL files for Libero")
    parser.add_argument("--output_dir", type=str, default="./bddl_files_nonspatial",
                        help="Directory to write BDDL files")
    parser.add_argument("--num_tasks", type=int, default=50,
                        help="Number of random tasks to generate")
    parser.add_argument("--num_distractors", type=int, default=2,
                        help="Number of distractor objects per scene")
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for reproducibility")
    args = parser.parse_args()

    generate_all(
        output_dir=args.output_dir,
        num_tasks=args.num_tasks,
        num_distractors=args.num_distractors,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
