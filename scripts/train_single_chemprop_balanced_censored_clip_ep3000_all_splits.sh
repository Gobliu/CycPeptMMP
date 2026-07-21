#!/usr/bin/env bash
# Train Single chemprop2d on the CLIP pool with plain MSE, but with the two
# censored tails BALANCED: upper-censored (norm == +1, raw >= -4) train peptides
# are duplicated up to the lower-censored (norm == -1, raw <= -8) count in every
# split. Then infer + perf on the shared noclip eval universe.
#
# Tests whether the ~18:1 one-sided (low) censoring skew is what harms in-range
# prediction: if balancing the sides recovers the noclip performance, the harm
# was the imbalance. Baselines (same seed 42, ep3000, same noclip eval universe):
#   experiments/sp_chemprop_clip_ep3000        clip pool, plain MSE, UNbalanced
#   experiments/single_chemprop_noclip_ep3000  noclip pool (censored dropped)
#
# Note: only ~13 upper-censored peptides exist per split, so balancing repeats
# those same ~13 molecules ~16x — it balances count, not chemical diversity.
set -euo pipefail

MODE=single
BACKBONE=chemprop2d
CLIP=--clip
RUN_NAME=single_chemprop_balanced_censored_clip_ep3000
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
        --set  "training.balance_censored_sides=true" \
        ${CLIP}
    python "${REPO_ROOT}/scripts/main_train_${MODE}.py" --config "${cfg}"
done

BASELINE_DIR="${REPO_ROOT}/experiments/${RUN_NAME}"
python "${REPO_ROOT}/scripts/main_infer_single.py" --baseline-dir "${BASELINE_DIR}"
python "${REPO_ROOT}/scripts/main_perf.py" --mode single --baseline-dir "${BASELINE_DIR}"
echo "SWEEP COMPLETE: ${RUN_NAME}"
