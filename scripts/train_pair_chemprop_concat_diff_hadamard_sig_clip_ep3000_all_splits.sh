#!/usr/bin/env bash
# Train Pair chemprop2d with the concat_diff_hadamard head under the significance_bce
# loss on CLIP pair graphs (data.clamp_min_absdiff=0.21), all 10 splits, ep3000.
#
# Head ablation against pair_chemprop_sig_clip_ep3000, which is the identical
# config with head.kind=concat (backfilled into its saved configs). Everything
# else — seed, splits, data, LR schedule, early stopping — is unchanged, so the
# per-split best R2_val/BCE of the two runs is a paired comparison.
#
#   concat         z = [f_A, f_B]                  <- existing baseline
#   concat_hadamard       z = [f_A, f_B, f_A * f_B]              <- run 2026-08-01 (2.25x head params)
#   concat_diff_hadamard  z = [f_A, f_B, f_A - f_B, f_A * f_B]  <- this run (3.99x head params)
#
# Splits are run as two parallel chains (even / odd) rather than one sequential
# pass: the models are ~400k params, so two share the GPU without contending
# meaningfully and the sweep finishes in about half the wall time.
#
# Resumable: a split whose run_0/best_epoch_ckpt.pth already exists is skipped,
# so re-running continues where it left off. Run in the `chemprop` env.
# Inference + eval are separate downstream steps.
set -uo pipefail

BACKBONE=chemprop2d
HEAD_KIND=concat_diff_hadamard
RUN_NAME=pair_chemprop_concat_diff_hadamard_sig_clip_ep3000
MAX_EPOCHS=3000

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate chemprop

train_split_chain() {
    for split in "$@"; do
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
            --set  "head.kind=${HEAD_KIND}" \
            --set  "data.split_k=${split}" \
            --set  "paths.experiments_dir=experiments/${RUN_NAME}/split${split}" \
            --set  "training.max_epochs=${MAX_EPOCHS}" \
            --set  "loss.kind=significance_bce" \
            --set  "data.clamp_min_absdiff=0.21" \
            --clip
        rc=$?; if [ ${rc} -ne 0 ]; then echo "split${split} patch_yaml FAILED rc=${rc}"; return 1; fi
        python "${REPO_ROOT}/scripts/main_train_pair.py" --config "${cfg}" \
            > "${run_dir}/train.out" 2>&1
        rc=$?; if [ ${rc} -ne 0 ]; then echo "split${split} train FAILED rc=${rc}"; return 1; fi
        echo "split${split}: TRAIN done  $(date -Iseconds)"
    done
}

train_split_chain 0 2 4 6 8 &
even_pid=$!
train_split_chain 1 3 5 7 9 &
odd_pid=$!

wait "${even_pid}"; even_rc=$?
wait "${odd_pid}";  odd_rc=$?
echo "sweep training complete $(date -Iseconds) (even chain rc=${even_rc}, odd chain rc=${odd_rc})"
