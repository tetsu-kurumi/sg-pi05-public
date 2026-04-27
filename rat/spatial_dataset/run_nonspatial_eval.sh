#!/usr/bin/env bash
# Chunk nonspatial_pick into N-task sub-suites, register each, and run lerobot-eval
# in a fresh process per chunk so EGL contexts don't leak across runs.
#
# Usage:
#   ./run_nonspatial_eval.sh                  # uses defaults below
#   CHUNK_SIZE=10 N_EPISODES=3 ./run_nonspatial_eval.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUITE="nonspatial_pick"
CHUNK_SIZE="${CHUNK_SIZE:-5}"
N_EPISODES="${N_EPISODES:-3}"
POLICY_PATH="${POLICY_PATH:-lerobot/pi05_libero_finetuned}"

source "${REPO_ROOT}/.venv/bin/activate"

echo "==> Symlinking ${SUITE} into chunks of ${CHUNK_SIZE}"
NUM_CHUNKS=$(python - "${SUITE}" "${CHUNK_SIZE}" <<'PY'
import os, pathlib, sys
from libero.libero import get_libero_path

suite = sys.argv[1]
chunk_size = int(sys.argv[2])

bddl_base = pathlib.Path(get_libero_path("bddl_files"))
init_base = pathlib.Path(get_libero_path("init_states"))

files = sorted((bddl_base / suite).glob("*.bddl"))
n_chunks = 0
for i, start in enumerate(range(0, len(files), chunk_size)):
    sub = f"{suite}_p{i}"
    sub_bddl = bddl_base / sub
    sub_init = init_base / sub
    sub_bddl.mkdir(exist_ok=True)
    sub_init.mkdir(exist_ok=True)
    for f in files[start:start + chunk_size]:
        link_b = sub_bddl / f.name
        if not link_b.exists():
            os.symlink(f, link_b)
        init = init_base / suite / f"{f.stem}.pruned_init"
        link_i = sub_init / f"{f.stem}.pruned_init"
        if init.exists() and not link_i.exists():
            os.symlink(init, link_i)
    print(f"  {sub}: {len(files[start:start + chunk_size])} tasks", file=sys.stderr)
    n_chunks = i + 1
print(n_chunks)
PY
)

echo "==> Created ${NUM_CHUNKS} chunk(s)"

echo "==> Registering each chunk as a libero suite"
cd "${REPO_ROOT}/rat/spatial_dataset"
for ((i = 0; i < NUM_CHUNKS; i++)); do
    chunk="${SUITE}_p${i}"
    # Reuse register_suite for registration only — task_type is irrelevant
    # because --skip_bddl_gen and --skip_init_states are set.
    python register_suite.py \
        --suite_name "${chunk}" \
        --task_type pick \
        --skip_bddl_gen --skip_init_states
done

echo "==> Running lerobot-eval per chunk (${N_EPISODES} episodes/task)"
cd "${REPO_ROOT}"
for ((j = 0; j < NUM_CHUNKS; j++)); do
    chunk="${SUITE}_p${j}"
    echo
    echo "===== [$(date '+%H:%M:%S')] eval ${chunk} ====="
    lerobot-eval \
        --policy.path="${POLICY_PATH}" \
        --env.type=libero \
        --env.task="${chunk}" \
        --eval.batch_size=1 \
        --eval.n_episodes="${N_EPISODES}" \
        || echo "  [warn] ${chunk} exited non-zero — continuing"
done

echo "==> Done. Results in ${REPO_ROOT}/outputs/eval/"
