"""
Register custom spatial BDDL files as a single Libero benchmark suite so that
`lerobot-eval --env.task=<suite_name>` runs all tasks in the folder.

Usage:
    source <repo-root>/.venv/bin/activate

    # Generate + register pick tasks
    python register_suite.py \
        --suite_name pick_spatial \
        --task_type pick \
        --relations left_of right_of \
        --max_pairs 3

    # Then run eval (one suite name = all tasks in the folder):
    lerobot-eval \
        --policy.path=lerobot/pi05_libero_finetuned \
        --env.type=libero \
        --env.task=pick_spatial \
        --eval.batch_size=1 --eval.n_episodes=10
"""

import argparse
import json
import os
import pathlib
import re
import sys

import numpy as np
import torch


def get_libero_paths():
    """Get Libero's bddl_files and init_states directories."""
    from libero.libero import get_libero_path
    return get_libero_path("bddl_files"), get_libero_path("init_states")


def generate_init_states(bddl_dir: str, init_dir: str, num_init_states: int = 50, seed: int = 0):
    """For each BDDL file, reset the env multiple times and save sim states."""
    from libero.libero.envs import OffScreenRenderEnv

    os.makedirs(init_dir, exist_ok=True)

    bddl_files = sorted(pathlib.Path(bddl_dir).glob("*.bddl"))
    print(f"Generating init states for {len(bddl_files)} tasks ({num_init_states} states each)...")

    for bddl_path in bddl_files:
        task_name = bddl_path.stem
        init_path = os.path.join(init_dir, f"{task_name}.pruned_init")

        if os.path.exists(init_path):
            print(f"  [skip] {task_name} (already exists)")
            continue

        print(f"  [init] {task_name}")
        try:
            env = OffScreenRenderEnv(
                bddl_file_name=str(bddl_path),
                camera_heights=128,
                camera_widths=128,
            )
            env.seed(seed)

            init_states = []
            for i in range(num_init_states):
                env.reset()
                state = env.get_sim_state()
                init_states.append(state)

            init_states_array = np.array(init_states)
            torch.save(init_states_array, init_path)
            env.close()
        except Exception as e:
            print(f"  [ERROR] {task_name}: {e}")
            continue

    print(f"Init states saved to {init_dir}")


def register_suite(suite_name: str, bddl_dir: str):
    """Register all BDDL files in bddl_dir as a single Libero benchmark suite.

    Patches two files in the installed libero package:
    - benchmark/libero_suite_task_map.py: adds the task list
    - benchmark/__init__.py: registers the benchmark class
    """
    import libero.libero.benchmark as bench_module
    from libero.libero.benchmark import libero_suite_task_map

    bench_init_path = bench_module.__file__
    task_map_path = libero_suite_task_map.__file__

    bddl_files = sorted(pathlib.Path(bddl_dir).glob("*.bddl"))
    task_names = [f.stem for f in bddl_files]

    if not task_names:
        print(f"[error] No BDDL files found in {bddl_dir}")
        sys.exit(1)

    print(f"Registering suite '{suite_name}' with {len(task_names)} tasks")

    # --- Patch libero_suite_task_map.py ---
    with open(task_map_path, "r") as f:
        content = f.read()

    if f'libero_task_map["{suite_name}"]' in content:
        print(f"  [skip] '{suite_name}' already in task map")
    else:
        task_list_str = json.dumps(task_names, indent=4)
        patch = f'\nlibero_task_map["{suite_name}"] = {task_list_str}\n'
        with open(task_map_path, "a") as f:
            f.write(patch)
        print(f"  [patched] {task_map_path}")

    # --- Patch benchmark/__init__.py ---
    with open(bench_init_path, "r") as f:
        content = f.read()

    if f'class {suite_name.upper()}' in content:
        print(f"  [skip] '{suite_name}' already in benchmark __init__")
    else:
        class_name = re.sub(r"[^a-zA-Z0-9]", "_", suite_name).upper()
        patch = f'''

# Auto-generated: {suite_name}
libero_suites.append("{suite_name}")
task_maps["{suite_name}"] = {{}}
for task in libero_task_map.get("{suite_name}", []):
    language = grab_language_from_filename(task + ".bddl")
    task_maps["{suite_name}"][task] = Task(
        name=task,
        language=language,
        problem="Libero",
        problem_folder="{suite_name}",
        bddl_file=f"{{task}}.bddl",
        init_states_file=f"{{task}}.pruned_init",
    )

@register_benchmark
class {class_name}(Benchmark):
    def __init__(self, task_order_index=0):
        super().__init__(task_order_index=task_order_index)
        self.name = "{suite_name}"
        self.tasks = list(task_maps["{suite_name}"].values())
        self.n_tasks = len(self.tasks)
'''
        with open(bench_init_path, "a") as f:
            f.write(patch)
        print(f"  [patched] {bench_init_path}")

    # Print task listing so user knows what's inside
    print(f"\nTasks in '{suite_name}':")
    for i, name in enumerate(task_names):
        print(f"  [{i}] {name}")

    print(f"\nDone! Run eval with:")
    print(f"  lerobot-eval --policy.path=lerobot/pi05_libero_finetuned \\")
    print(f"    --env.type=libero --env.task={suite_name} \\")
    print(f"    --eval.batch_size=1 --eval.n_episodes=10")


def main():
    parser = argparse.ArgumentParser(description="Register custom BDDL suite for lerobot-eval")
    parser.add_argument("--suite_name", type=str, required=True,
                        help="Name for the suite (used as --env.task value and folder name)")
    parser.add_argument("--num_init_states", type=int, default=50,
                        help="Number of initial states to generate per task")
    parser.add_argument("--seed", type=int, default=0)

    # Pass through to generate_bddl
    parser.add_argument("--relations", nargs="*", default=None,
                        help="Spatial relations to generate (default: all)")
    parser.add_argument("--objects", nargs="*", default=None,
                        help="Object keys to use (default: all)")
    parser.add_argument("--max_pairs", type=int, default=None,
                        help="Max object pairs per relation")
    parser.add_argument("--task_type", type=str, default="pick",
                        choices=["pick", "place"],
                        help="'pick' = pick obj1, place on plate; 'place' = pick obj1, place on obj2")
    parser.add_argument("--skip_init_states", action="store_true",
                        help="Skip init state generation (faster, but lerobot-eval needs them)")
    parser.add_argument("--skip_bddl_gen", action="store_true",
                        help="Skip BDDL generation (use if files already exist)")

    args = parser.parse_args()

    bddl_base, init_base = get_libero_paths()
    bddl_dir = os.path.join(bddl_base, args.suite_name)
    init_dir = os.path.join(init_base, args.suite_name)

    # Step 1: Generate BDDL files
    if not args.skip_bddl_gen:
        from generate_bddl import generate_all
        generate_all(
            output_dir=bddl_dir,
            relations=args.relations,
            objects=args.objects,
            task_type=args.task_type,
            max_pairs=args.max_pairs,
            seed=args.seed,
        )

    # Step 2: Generate init states
    if not args.skip_init_states:
        generate_init_states(bddl_dir, init_dir, args.num_init_states, args.seed)

    # Step 3: Register the suite
    register_suite(args.suite_name, bddl_dir)


if __name__ == "__main__":
    main()