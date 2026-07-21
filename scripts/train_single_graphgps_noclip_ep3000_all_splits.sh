#!/usr/bin/env bash
# Train Single graphgps on noclip pair graphs across all 10 splits with
# max_epochs=3000 (budget parity with the existing pair_graphgps_noclip_ep3000
# and single_graphgps_clip_ep3000 runs, for the same-universe Single-vs-Pair
# fairness comparison — the graphgps analogue of the chemprop noclip test).
#
# noclip = the clipped peptides (|PAMPA_norm| == 1.0) drop out of the Single
# training pool (they vanish from the noclip pair graphs that define
# `allowed_pids`), putting Single on the identical peptide universe as the
# Pair-noclip run and the shared noclip eval universe in main_perf.py.
#
# Note: changing max_epochs also stretches the cosine annealing horizon
# (T_max = max_epochs - warmup_epochs). This is the standard "raise the
# budget uniformly" convention; see docs decision history.
#
# To adapt for a different combo, copy this file and edit these 4 knobs
# (plus the max_epochs override below):
#   MODE          pair | single
#   BACKBONE      chemprop2d | attentivefp | gin_vn | graphgps | painn3d
#   CLIP          empty (noclip, default) | "--clip" (clip variant)
#   RUN_NAME      a directory-friendly identifier for the experiment

set -euo pipefail

MODE=single
BACKBONE=graphgps
CLIP=                                  # noclip (default): keep _noclip_pair_graph.pkl paths
RUN_NAME=single_graphgps_noclip_ep3000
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
        ${CLIP}
    python "${REPO_ROOT}/scripts/main_train_${MODE}.py" --config "${cfg}"
done
