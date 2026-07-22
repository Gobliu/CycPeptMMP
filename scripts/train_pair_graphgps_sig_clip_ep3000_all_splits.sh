#!/usr/bin/env bash
# Train Pair graphgps with the significance_bce loss on CLIP pair graphs
# (data.clamp_min_absdiff=0.21) across all 10 splits, max_epochs=3000.
#
# graphgps sibling of train_pair_gin_vn_sig_clip_ep3000_all_splits.sh. Same
# significance knobs; runs in the mmp-unified env (the graphgps loader also
# precomputes RWSE per peptide, from backbone.graphgps.rwse_walk_length in the
# base config). Resumable: a split whose run_0/best_epoch_ckpt.pth already
# exists is skipped. Inference + eval are separate downstream steps.
set -uo pipefail

BACKBONE=graphgps
RUN_NAME=pair_graphgps_sig_clip_ep3000
# graphgps is a slow converger (val peaks ~2868) — the 3000 early-stop cap was
# too tight (peak+200 > 3000, so it hit the cap instead of early-stopping). Raise
# the cap to 6000 but PIN the LR cosine horizon at 3000 (lr_cosine_epochs), so the
# schedule is identical to the other backbones and the extra cap epochs just run
# at final_lr — giving room for a clean early-stop without changing dynamics.
MAX_EPOCHS=6000
LR_COSINE_EPOCHS=3000

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME=$([ "${BACKBONE}" = "chemprop2d" ] && echo chemprop || echo mmp-unified)
source ~/miniforge3/etc/profile.d/conda.sh
conda activate "${ENV_NAME}"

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
        --add  "training.lr_cosine_epochs=${LR_COSINE_EPOCHS}" \
        --set  "loss.kind=significance_bce" \
        --set  "data.clamp_min_absdiff=0.21" \
        --clip
    rc=$?; if [ ${rc} -ne 0 ]; then echo "split${split} patch_yaml FAILED rc=${rc}"; exit 1; fi
    python "${REPO_ROOT}/scripts/main_train_pair.py" --config "${cfg}"
    rc=$?; if [ ${rc} -ne 0 ]; then echo "split${split} train FAILED rc=${rc}"; exit 1; fi
done
echo "sweep training complete $(date -Iseconds)"
