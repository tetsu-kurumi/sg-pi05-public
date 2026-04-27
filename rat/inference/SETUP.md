# PI05 Inference Setup Guide

## Prerequisites

- Ubuntu Linux with NVIDIA GPU (16GB+ VRAM recommended)
- Python 3.12
- CUDA-compatible drivers installed
- HuggingFace account with access to [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224) (gated model - request access)

## Environment Setup

### 1. Create a virtual environment

```bash
cd <repo-root>
uv venv .venv --python 3.12 --seed
source .venv/bin/activate
```

### 2. Install lerobot from main (v0.5.1+)

The PyPI release (v0.4.4) has a known bug with transformers compatibility. Install from GitHub main:

```bash
uv pip install "lerobot @ git+https://github.com/huggingface/lerobot.git"
```

### 3. Install LIBERO simulation dependencies

`egl_probe` fails to build due to a cmake version issue. Work around it by installing dependencies separately:

```bash
uv pip install hf-libero --no-deps
uv pip install robomimic --no-deps
uv pip install "robosuite==1.4.1"
uv pip install bddl mujoco numba glfw PyOpenGL h5py matplotlib easydict opencv-python
```

> **Note:** `robosuite==1.4.1` is required. Newer versions (1.5+) break LIBERO's import paths.

### 4. Install transformers

lerobot v0.5.1 requires transformers 5.3.0. **Do not use 5.5.0** as it breaks lerobot's GR00T config:

```bash
uv pip install "transformers==5.3.0"
```

### 5. Authenticate with HuggingFace

Required for downloading the PI05 model and PaliGemma tokenizer:

```bash
huggingface-cli login
```

Make sure you have accepted the license at https://huggingface.co/google/paligemma-3b-pt-224.

## Running Evaluation in LIBERO Simulation

Run the PI05 model on the LIBERO-10 benchmark (10 manipulation tasks):

```bash
lerobot-eval \
    --policy.path=lerobot/pi05_libero_finetuned \
    --env.type=libero \
    --eval.batch_size=1 \
    --eval.n_episodes=1 \
    --policy.device=cuda
```

### Output

- Success rates printed per-task and overall
- Videos saved to `outputs/eval/<timestamp>/videos/`
- View a video: `xdg-open outputs/eval/<timestamp>/videos/libero_10_0/eval_episode_0.mp4`

### Available task suites

Change `--env.task` to run different benchmarks:

| Suite | Tasks | Description |
|-------|-------|-------------|
| `libero_10` | 10 | Complex multi-scene tasks (default) |
| `libero_spatial` | 10 | Same object, different spatial locations |
| `libero_object` | 10 | Different objects, same action |
| `libero_goal` | 10 | Different goals (open drawer, turn stove, etc.) |
| `libero_90` | 90 | Extended benchmark with all variations |

Example:

```bash
lerobot-eval \
    --policy.path=lerobot/pi05_libero_finetuned \
    --env.type=libero \
    --env.task=libero_spatial \
    --eval.batch_size=1 \
    --eval.n_episodes=1 \
    --policy.device=cuda
```

### List task names

```bash
python -c "
from libero.libero import benchmark
suite = benchmark.get_benchmark_dict()['libero_10']()
for i in range(suite.n_tasks):
    print(f'Task {i}: {suite.get_task(i).language}')
"
```

## Running Offline Inference (without simulation)

`load_run.py` loads the model and runs inference on a single frame from the LIBERO dataset:

```bash
python rat/inference/load_run.py
```

This loads the model in bfloat16 on GPU and outputs predicted actions. Useful for verifying the model loads correctly.

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `Killed` during model loading | Not enough RAM. Free memory or add swap: `sudo fallocate -l 16G /swapfile_tmp && sudo chmod 600 /swapfile_tmp && sudo mkswap /swapfile_tmp && sudo swapon /swapfile_tmp` |
| `GatedRepoError` for paligemma | Accept license at https://huggingface.co/google/paligemma-3b-pt-224 and set `HF_TOKEN` |
| `No module named 'robosuite.environments.manipulation.single_arm_env'` | Wrong robosuite version. Install `robosuite==1.4.1` |
| `CONFIG_MAPPING["paligemma"]` is None | Wrong transformers version. Install `transformers==5.3.0` |
| `An incorrect transformer version is used` | Using lerobot v0.4.4 from PyPI. Install from GitHub main instead |
| `non-default argument 'backbone_cfg' follows default argument` | transformers 5.5.0 breaks lerobot. Downgrade to `transformers==5.3.0` |
| `egl_probe` build fails | Skip it - install `hf-libero --no-deps` and `robomimic --no-deps` separately |
