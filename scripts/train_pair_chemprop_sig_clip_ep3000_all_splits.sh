#!/usr/bin/env bash
# Train Pair chemprop2d with the significance_bce loss on CLIP pair graphs
# (data.clamp_min_absdiff=0.21) across all 10 splits, max_epochs=3000.
#
# Significance variant of train_pair_chemprop_noclip_ep3000_all_splits.sh: it
# adds loss.kind=significance_bce + data.clamp_min_absdiff and swaps to the clip
# pair graphs (--clip), which the significance loss requires (the censored
# clamp-vs-interior edges live only in clip graphs).
#
# Resumable: a split whose run_0/best_epoch_ckpt.pth already exists is skipped,
# so re-running continues where it left off (and reuses an earlier split0 trial).
# Run in the `chemprop` env. Inference + eval are separate downstream steps.
set -uo pipefail

BACKBONE=chemprop2d
RUN_NAME=pair_chemprop_sig_clip_ep3000
MAX_EPOCHS=3000

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

for split in 0 1 2 3 4 5 6 7 8 9; do
    run_dir="${REPO_ROOT}/experiments/${RUN_NAME}/split${split}"
    ckpt="${run_dir}/run_0/best_epoch_ckpt.pth"
    if [ -f "${ckpt}" ]; then
        echo "split${split}: checkpoint exists — skip ($(date -Iseconds))"
        continue
    fi
    cfg="${run_dir}/config_run.yaml"
    mkdir -p "${run_dir}"
    echo "split${split}: TRAIN start $(date -Iseconds)"
    python "${REPO_ROOT}/scripts/patch_yaml.py" \
        --base "${REPO_ROOT}/config/train.yaml" \
        --out  "${cfg}" \
        --set  "backbone.kind=${BACKBONE}" \
        --set  "data.split_k=${split}" \
        --set  "paths.experiments_dir=experiments/${RUN_NAME}/split${split}" \
        --set  "training.max_epochs=${MAX_EPOCHS}" \
        --set  "loss.kind=significance_bce" \
        --set  "data.clamp_min_absdiff=0.21" \
        --clip
    rc=$?; if [ ${rc} -ne 0 ]; then echo "split${split} patch_yaml FAILED rc=${rc}"; exit 1; fi
    python "${REPO_ROOT}/scripts/main_train_pair.py" --config "${cfg}"
    rc=$?; if [ ${rc} -ne 0 ]; then echo "split${split} train FAILED rc=${rc}"; exit 1; fi
done
echo "sweep training complete $(date -Iseconds)"
