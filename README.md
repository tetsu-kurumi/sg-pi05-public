# SG-pi0.5

The repo is split into two halves that map onto the paper:

- `rat/` — pi0.5 reproduction and benchmarking on three task tiers
  (Section III). Generates BDDL scenes for spatial and non-spatial tabletop
  tasks, registers them as LIBERO suites, and runs `lerobot-eval` against the
  `lerobot/pi05_libero_finetuned` checkpoint to produce the
  69.33% / 94% / 10.77% numbers.
- `sg_pi05/` + `scripts/` — the SSGE module, the GroundedSAM2 + Depth
  Anything v2 perception pipeline, and the Stage I training loop (Sections IV and V).

Stage II (joint fine-tuning of the SSGE-augmented pi0.5 policy) is left as
future work and is not in this repo.

## Install

```bash
git clone <repo-url> sg-pi0.5
cd sg-pi0.5
python -m venv .venv && source .venv/bin/activate
pip install -e ".[perception,video,dev]"
```

For the pi0.5 benchmarking (Section III) you additionally need `lerobot`:

```bash
pip install -e ".[benchmark]"
```

## Model weights

For the perception pipeline, place the following under
`checkpoints/perception/`:

- `groundingdino_swint_ogc.pth`
  — https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
- `sam2_hiera_large.pt`
  — https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
- `depth_anything_v2_vitl.pth`
  — https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth

For pi0.5 inference, the LIBERO-finetuned policy is pulled by name from
HuggingFace (`lerobot/pi05_libero_finetuned`) on first run.

## Reproducing the paper

### Section III — pi0.5 benchmarking on three task tiers

The full instructions live in `rat/spatial_dataset/SPATIAL_DATASET.md`.
Short version:

```bash
# Tier 1: 50 unseen non-spatial pick tasks
python rat/spatial_dataset/generate_nonspatial_bddl.py
python rat/spatial_dataset/register_nonspatial_suite.py
bash rat/spatial_dataset/run_nonspatial_eval.sh

# Tier 2a: 10 LIBERO-Spatial tasks (use the standard libero_spatial suite)

# Tier 2b: 99 unseen spatial-reasoning tasks
python rat/spatial_dataset/generate_bddl.py
python rat/spatial_dataset/register_suite.py
bash rat/spatial_dataset/run_pick_custom_eval.sh
```

Outputs land under `outputs/eval/` (lerobot-eval default).

### Section V — SSGE Stage I training and forward-pass demonstration

Download LIBERO-Spatial (see the LIBERO repo) and symlink the HDF5s into
`data/seeds/libero_spatial/`. Then:

1. Build the scene-graph dataset:

   ```bash
   python scripts/build_scene_graphs.py \
       --config configs/scene_graph_build.yaml \
       --input-dir data/seeds/libero_spatial \
       --output-dir data/scene_graphs/libero_spatial \
       --replay-from-states --max-demos-per-file 5
   ```

   Produces ~2,300 scene-graph JSONs.

2. Pretrain the SSGE on relation classification:

   ```bash
   python scripts/train_stage1.py \
       --config configs/train_stage1.yaml \
       --output-dir checkpoints/stage1
   ```

3. Evaluate on the held-out test split and produce the paper figures:

   ```bash
   python scripts/eval_stage1.py \
       --config configs/train_stage1.yaml \
       --checkpoint checkpoints/stage1/best.pt \
       --log checkpoints/stage1/log.json \
       --output-dir results/
   ```