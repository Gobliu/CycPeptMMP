#!/usr/bin/env bash
# Train Single chemprop2d with the CENSORED-MSE loss on the CLIP pool across
# all 10 splits (ep3000), then infer + perf on the shared noclip eval universe.
#
# Tests "Mitigation B (Tobit)" from
# docs/experiment/pampa-clipping-effect-on-pair-graph-training.md: keep the
# ~5.7% censored peptides in the training pool (the clip pool includes them at
# y == +/-1) but treat those clip bounds as one-sided constraints
# (src/censored_loss.py) instead of exact targets, so the model is not pulled
# onto the floor.
#
# Baselines for comparison (same seed 42, ep3000, same noclip eval universe):
#   experiments/sp_chemprop_clip_ep3000        clip pool,   plain MSE (biased at floor)
#   experiments/single_chemprop_noclip_ep3000  noclip pool, plain MSE (drops censored)
#
# main_perf always scores on the noclip pair-graph universe, which excludes the
# censored peptides, so the three runs are measured on the same uncensored set.
set -euo pipefail

MODE=single
BACKBONE=chemprop2d
CLIP=--clip
RUN_NAME=single_chemprop_censored_clip_wide1192_ep3000
MAX_EPOCHS=3000

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME=$([ "${BACKBONE}" = "chemprop2d" ] && echo chemprop || echo mmp-unified)
source ~/miniforge3/etc/profile.d/conda.sh
conda activate "${ENV_NAME}"

for split in 0 1 2 3 4 5 6 7 8 9; do
    run_dir="${REPO_ROOT}/experiments/${RUN_NAME}/split${split}"
    cfg="${run_dir}/config_run.yaml"
    mkdir -p "${run_dir}"
    python "${REPO_ROOT}/scripts/patch_yaml.py" \
        --base "${REPO_ROOT}/config/train.yaml" \
        --out  "${cfg}" \
        --set  "backbone.kind=${BACKBONE}" \
        --set  "data.split_k=${split}" \
        --set  "paths.experiments_dir=experiments/${RUN_NAME}/split${split}" \
        --set  "training.max_epochs=${MAX_EPOCHS}" \
        --add  "head.hidden_dim=1192" \
        --set  "loss.kind=censored_mse" \
        ${CLIP}
    python "${REPO_ROOT}/scripts/main_train_${MODE}.py" --config "${cfg}"
done

BASELINE_DIR="${REPO_ROOT}/experiments/${RUN_NAME}"
python "${REPO_ROOT}/scripts/main_infer_single.py" --baseline-dir "${BASELINE_DIR}"
python "${REPO_ROOT}/scripts/main_perf.py" --mode single --baseline-dir "${BASELINE_DIR}"
echo "SWEEP COMPLETE: ${RUN_NAME}"
