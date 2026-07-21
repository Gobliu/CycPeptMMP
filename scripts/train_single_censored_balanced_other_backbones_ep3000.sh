#!/usr/bin/env bash
# Extend the censored-data experiment to the other 2D backbones. For each of
# attentivefp / gin_vn / graphgps, run the two "keep" conditions on the CLIP
# pool (the "drop"=noclip baseline single_<bb>_noclip_ep3000 already exists),
# then infer + perf on the shared noclip eval universe:
#
#   single_<bb>_censored_clip_ep3000           clip pool, censored MSE
#   single_<bb>_balanced_censored_clip_ep3000  clip pool, plain MSE, upper-censored
#                                              peptides duplicated to match lower count
#
# 6 sweeps total, sequential (single GPU). ep3000, seed 42, same 10 splits, so
# each is paired against the existing single_<bb>_noclip_ep3000 drop baseline.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mmp-unified                       # attentivefp / gin_vn / graphgps
MAX_EPOCHS=3000

# condition name -> patch_yaml --set argument
declare -A COND_SET=(
  ["censored"]="loss.kind=censored_mse"
  ["balanced_censored"]="training.balance_censored_sides=true"
)

for BACKBONE in attentivefp gin_vn graphgps; do
  for COND in censored balanced_censored; do
    RUN_NAME="single_${BACKBONE}_${COND}_clip_ep3000"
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
        --set  "${COND_SET[$COND]}" \
        --clip
      python "${REPO_ROOT}/scripts/main_train_single.py" --config "${cfg}"
    done
    BASELINE_DIR="${REPO_ROOT}/experiments/${RUN_NAME}"
    python "${REPO_ROOT}/scripts/main_infer_single.py" --baseline-dir "${BASELINE_DIR}"
    python "${REPO_ROOT}/scripts/main_perf.py" --mode single --baseline-dir "${BASELINE_DIR}"
    echo "SWEEP COMPLETE: ${RUN_NAME}"
  done
done
echo "ALL COMPLETE: censored + balanced for attentivefp gin_vn graphgps"
