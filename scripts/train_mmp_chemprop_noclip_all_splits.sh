#!/usr/bin/env bash
# Train MMP chemprop2d on noclip pair graphs across all 10 splits.
#
# To adapt for a different combo, copy this file and edit these 4 knobs:
#   MODE          mmp | sp
#   BACKBONE      chemprop2d | attentivefp | gin_vn | graphgps | painn3d
#   CLIP          empty (noclip, default) | "--clip" (clip variant)
#   RUN_NAME      a directory-friendly identifier for the experiment
#
# Each split writes a per-run config to
#   experiments/${RUN_NAME}/split${split}/config_run.yaml
# which the train script reads and copies into its own run_<v>/config.yaml.

set -euo pipefail

MODE=mmp
BACKBONE=chemprop2d
CLIP=                                 # set to "--clip" for the clip variant
RUN_NAME=mmp_chemprop_noclip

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
        ${CLIP}
    python "${REPO_ROOT}/scripts/main_train_${MODE}.py" --config "${cfg}"
done
