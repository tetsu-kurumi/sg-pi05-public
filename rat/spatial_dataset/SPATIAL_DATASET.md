# Spatial Dataset Generation for Libero

Generate BDDL scene files with spatial object configurations and run policy evaluation via `lerobot-eval`.

## Prerequisites

```bash
# Always activate the venv first (has libero, robosuite, mujoco, lerobot, etc.)
source <repo-root>/.venv/bin/activate
cd <repo-root>/rat/spatial_dataset
```

## End-to-End Workflow

### 1. Generate scenes + register + run eval (pick tasks)

```bash
# Generate BDDL files, create init states, register as a suite
python register_suite.py \
    --suite_name pick_spatial \
    --task_type pick \
    --relations left_of right_of \
    --max_pairs 3

# Run eval (from project root so outputs land in outputs/eval/)
cd <repo-root>
lerobot-eval \
    --policy.path=lerobot/pi05_libero_finetuned \
    --env.type=libero \
    --env.task=pick_spatial \
    --eval.batch_size=1 \
    --eval.n_episodes=10
```

### 2. Generate scenes + register + run eval (place tasks)

```bash
cd <repo-root>/rat/spatial_dataset

python register_suite.py \
    --suite_name place_spatial \
    --task_type place \
    --relations left_of right_of \
    --max_pairs 3

cd <repo-root>
lerobot-eval \
    --policy.path=lerobot/pi05_libero_finetuned \
    --env.type=libero \
    --env.task=place_spatial \
    --eval.batch_size=1 \
    --eval.n_episodes=10
```

## Scripts

### `register_suite.py` (main entry point)

Generates BDDL files, creates init states, and registers everything as a Libero suite in one command. After registration, `lerobot-eval --env.task=<suite_name>` just works.

```bash
# Full generation (all 5 relations, all 15 objects)
python register_suite.py --suite_name pick_all --task_type pick

# Specific relations only
python register_suite.py --suite_name pick_lr --task_type pick \
    --relations left_of right_of

# Specific objects only
python register_suite.py --suite_name pick_bowls --task_type pick \
    --objects akita_black_bowl plate glazed_rim_porcelain_ramekin

# Quick test (3 object pairs per relation)
python register_suite.py --suite_name pick_test --task_type pick \
    --relations left_of --max_pairs 3

# Skip steps if already done
python register_suite.py --suite_name pick_spatial \
    --skip_bddl_gen --skip_init_states
```

**Options:**

| Flag | Description |
|------|-------------|
| `--suite_name` | Name used as `--env.task` value (required) |
| `--task_type` | `pick` = pick obj1, place on plate; `place` = pick obj1, place on obj2 |
| `--relations` | Subset: `left_of`, `right_of`, `in_front_of`, `behind`, `next_to` |
| `--objects` | Subset of object keys (see `generate_bddl.py --list_objects`) |
| `--max_pairs` | Cap on object pairs per relation (for quick tests) |
| `--num_init_states` | Init states per task (default: 50, must be >= `--eval.n_episodes`) |
| `--skip_bddl_gen` | Skip BDDL generation (reuse existing files) |
| `--skip_init_states` | Skip init state generation (reuse existing) |

### `generate_bddl.py` (standalone BDDL generation)

Only generates BDDL text files, no simulation. Useful if you want to inspect scenes before registering.

```bash
# List available objects
python generate_bddl.py --list_objects

# List available relations
python generate_bddl.py --list_relations

# Generate to a local directory (not registered, just for inspection)
python generate_bddl.py --output_dir ./test_bddl --task_type pick \
    --relations left_of --max_pairs 2
```

## Task Types

### `pick` (default)
- Language: *"Pick up the black bowl to the left of the plate and place it on the plate"*
- Tests: Can the policy **identify the right object** based on spatial language?
- Goal: obj1 ends up on a plate (always present in scene)
- Success condition: `(On obj1 plate)`

### `place`
- Language: *"Pick up the black bowl and place it on the ramekin to the left of it"*
- Tests: Can the policy **identify the right placement target** based on spatial language?
- Goal: obj1 ends up on obj2 (the reference object)
- Success condition: `(On obj1 obj2)`

## Spatial Relations

| Relation | Language | Example (pick) |
|----------|----------|----------------|
| `left_of` | "to the left of" | "Pick up the black bowl to the left of the plate and place it on the plate" |
| `right_of` | "to the right of" | "Pick up the black bowl to the right of the ramekin and place it on the plate" |
| `in_front_of` | "in front of" | "Pick up the red mug in front of the butter and place it on the plate" |
| `behind` | "behind" | "Pick up the ketchup bottle behind the milk and place it on the plate" |
| `next_to` | "next to" | "Pick up the moka pot next to the cookie box and place it on the plate" |

## Viewing Results

Results land in `outputs/eval/<date>_<time>_libero_pi05/`:
- `eval_info.json` — per-task success rates and metrics
- `videos/<suite_name>_<task_id>/eval_episode_<n>.mp4` — rollout videos

The task ID to task name mapping is printed by `register_suite.py` during registration.

## Adding New Relations or Objects

Edit `generate_bddl.py`:
- Add entries to `OBJECTS` dict for new graspable objects
- Add entries to `RELATIONS` dict with XY coordinates
- Coordinate system: x = front(+)/back(-), y = left(+)/right(-)