#!/usr/bin/env bash
# Train MMP gin_vn on noclip pair graphs across all 10 splits with
# max_epochs=4000 (doubled vs the original mmp_gin_vn_noclip sweep).
#
# Purpose: test how much further gin_vn MMP can improve given a longer
# LR-cosine horizon. Note that this also stretches the cosine schedule,
# so it is a different LR trajectory, not just more epochs.
#
# To adapt for a different combo, copy this file and edit these 4 knobs
# (plus the max_epochs override below):
#   MODE          mmp | sp
#   BACKBONE      chemprop2d | attentivefp | gin_vn | graphgps | painn3d
#   CLIP          empty (noclip, default) | "--clip" (clip variant)
#   RUN_NAME      a directory-friendly identifier for the experiment

set -euo pipefail

MODE=mmp
BACKBONE=gin_vn
CLIP=                                 # set to "--clip" for the clip variant
RUN_NAME=mmp_gin_vn_noclip_ep4000
MAX_EPOCHS=4000

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME=$([ "${BACKBONE}" = "chemprop2d" ] && echo chemprop || echo ensemformer)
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
        ${CLIP}
    python "${REPO_ROOT}/scripts/main_train_${MODE}.py" --config "${cfg}"
done
