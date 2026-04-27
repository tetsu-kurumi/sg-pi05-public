"""
Register a non-spatial pick-and-place suite as a Libero benchmark so that
`lerobot-eval --env.task=<suite_name>` runs all tasks in the suite.

Mirrors register_suite.py but uses generate_nonspatial_bddl.generate_all
to produce single-target / random-scene tasks (no spatial relations).

Usage:
    source <repo-root>/.venv/bin/activate

    python register_nonspatial_suite.py \
        --suite_name nonspatial_pick \
        --num_tasks 50 \
        --num_distractors 2 \
        --seed 0

    # Then run eval:
    lerobot-eval \
        --policy.path=lerobot/pi05_libero_finetuned \
        --env.type=libero \
        --env.task=nonspatial_pick \
        --eval.batch_size=1 --eval.n_episodes=5
"""

import argparse
import os

from generate_nonspatial_bddl import generate_all
from register_suite import (
    get_libero_paths,
    generate_init_states,
    register_suite,
)


def main():
    parser = argparse.ArgumentParser(
        description="Register a non-spatial random-scene suite for lerobot-eval"
    )
    parser.add_argument("--suite_name", type=str, required=True,
                        help="Name for the suite (used as --env.task value and folder name)")
    parser.add_argument("--num_tasks", type=int, default=50,
                        help="Number of random tasks to generate")
    parser.add_argument("--num_distractors", type=int, default=2,
                        help="Number of distractor objects per scene")
    parser.add_argument("--num_init_states", type=int, default=50,
                        help="Number of initial states to generate per task")
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for both task generation and init states")
    parser.add_argument("--skip_bddl_gen", action="store_true",
                        help="Skip BDDL generation (use if files already exist)")
    parser.add_argument("--skip_init_states", action="store_true",
                        help="Skip init state generation (faster, but lerobot-eval needs them)")
    args = parser.parse_args()

    bddl_base, init_base = get_libero_paths()
    bddl_dir = os.path.join(bddl_base, args.suite_name)
    init_dir = os.path.join(init_base, args.suite_name)

    # Step 1: Generate non-spatial BDDL files
    if not args.skip_bddl_gen:
        generate_all(
            output_dir=bddl_dir,
            num_tasks=args.num_tasks,
            num_distractors=args.num_distractors,
            seed=args.seed,
        )

    # Step 2: Generate init states (reuse register_suite helper)
    if not args.skip_init_states:
        generate_init_states(bddl_dir, init_dir, args.num_init_states, args.seed)

    # Step 3: Register the suite (reuse register_suite helper)
    register_suite(args.suite_name, bddl_dir)


if __name__ == "__main__":
    main()
