#!/usr/bin/env bash
# Train Single (sp) mode on noclip data for the three remaining 2D backbones
# — graphgps, gin_vn, attentivefp — across all 10 splits each, max_epochs=3000,
# then run inference + perf for each. The cross-backbone extension of the
# chemprop noclip fairness test (single_chemprop_noclip_ep3000).
#
# For each backbone the comparison runs already exist:
#   pair-noclip  : experiments/mmp_<bb>_noclip_ep3000/perf_metrics.csv
#   single-clip  : experiments/sp_<bb>_clip_ep3000/perf_metrics.csv
# so each single-noclip run here immediately yields both head-to-heads.
#
# painn3d is intentionally excluded: it needs the 3D trajectory cache and has
# no pair-noclip / single-clip runs to compare against.
#
# All three backbones use the mmp-unified env.
#
# WAIT_FOR_GPU=1 (default) holds until the unrelated mmp_cyclic_pept GPU job
# exits, so this sweep does not contend on the single GPU. Set WAIT_FOR_GPU=0
# to start immediately (co-run).

set -euo pipefail

BACKBONES=(graphgps gin_vn attentivefp)
MAX_EPOCHS=3000
WAIT_FOR_GPU=0
OTHER_JOB_PATTERN="mmp_cyclic_pept.*main_train"   # match the training python proc only, NOT an open PDF/editor

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mmp-unified

ts() { date '+%F %T'; }

# --- GPU-free gate: hold until the unrelated repo's training exits ---
if [ "${WAIT_FOR_GPU}" = "1" ]; then
    echo "[$(ts)] WAIT_FOR_GPU=1 — holding until '${OTHER_JOB_PATTERN}' GPU job finishes..."
    while pgrep -f "${OTHER_JOB_PATTERN}" >/dev/null 2>&1; do
        sleep 60
    done
    echo "[$(ts)] GPU free — starting sweeps."
else
    echo "[$(ts)] WAIT_FOR_GPU=0 — starting immediately (co-run)."
fi

for BACKBONE in "${BACKBONES[@]}"; do
    RUN_NAME="single_${BACKBONE}_noclip_ep3000"
    BASELINE_DIR="${REPO_ROOT}/experiments/${RUN_NAME}"

    echo "[$(ts)] ========== TRAIN ${RUN_NAME} (10 splits, ep${MAX_EPOCHS}) =========="
    for split in 0 1 2 3 4 5 6 7 8 9; do
        run_dir="${BASELINE_DIR}/split${split}"
        cfg="${run_dir}/config_run.yaml"
        mkdir -p "${run_dir}"
        python "${REPO_ROOT}/scripts/patch_yaml.py" \
            --base "${REPO_ROOT}/config/train.yaml" \
            --out  "${cfg}" \
            --set  "backbone.kind=${BACKBONE}" \
            --set  "data.split_k=${split}" \
            --set  "paths.experiments_dir=experiments/${RUN_NAME}/split${split}" \
            --set  "training.max_epochs=${MAX_EPOCHS}"
        python "${REPO_ROOT}/scripts/main_train_single.py" --config "${cfg}"
    done

    echo "[$(ts)] ========== INFER ${RUN_NAME} =========="
    python "${REPO_ROOT}/scripts/main_infer_single.py" --baseline-dir "${BASELINE_DIR}"

    echo "[$(ts)] ========== PERF ${RUN_NAME} =========="
    python "${REPO_ROOT}/scripts/main_perf.py" --mode single --baseline-dir "${BASELINE_DIR}"

    echo "[$(ts)] ========== DONE ${RUN_NAME} =========="
done

echo "[$(ts)] ALL BACKBONES COMPLETE: ${BACKBONES[*]}"
