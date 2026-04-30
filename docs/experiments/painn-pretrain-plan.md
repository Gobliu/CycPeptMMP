# PaiNN Pretraining Plan — Handoff

Handoff notes from 2026-04-17 session. Goal: close (or flip) the PaiNN-vs-DMPNN MAE gap on CycPeptMPDB-4D PAMPA via aux-target pretraining.

---

## 1. Diagnostic Summary (why we're here)

### Current numbers (split 0 test set, N=516)

| Model | MAE | RMSE | R^2 | Pearson |
|---|---|---|---|---|
| DMPNN (2D) | **0.1615** | 0.2515 | 0.577 | 0.764 |
| PaiNN (3D) | 0.1865 | 0.2769 | 0.487 | 0.709 |

PaiNN checkpoint: `experiments/painn/run_painn_ensemble_2env_split0/`
DMPNN predictions: `experiments/dmpnn/no_pretrain/random/regression/DMPNN_seed0.csv`

### Key diagnostic findings

- **Residual correlation = +0.77** between DMPNN and PaiNN errors. Models mostly see the same signal; fusion can't close the gap.
- **Late fusion**: linear combo reduces MAE by only 0.6% (honest 5-fold CV), 1.5% (opt upper bound). Gap is architectural/signal, not fusion-fixable. See `scripts/model_performance_analysis/late_fusion_2d_3d.py`.
- **Error profile by target bin**: 4.8% of rows clamped at target=-1, MAE at clamp is ~4x interior (0.62 vs 0.14). But PaiNN is NOT disproportionately worse at clamps — 92% of the PaiNN-DMPNN gap lives in the interior. Censored loss can drop absolute MAE but won't close the gap. See `scripts/model_performance_analysis/error_profile_by_target.py`.

---

## 2. Work Completed This Session

### 2a. Censored loss hardening (`src/networks/cycloformer_model.py:20-60`)

- Renamed cryptic `f1/f2/f3` -> `l1_interior/hinge_floor/hinge_ceil`.
- Explicit required args: `slope`, `floor_val`, `ceil_val` (no defaults; plumbed through config).
- `torch.isclose` instead of exact `==` for clamp detection.
- Fast-fail range check on targets.
- Init-time sanity check: `floor_val < ceil_val`, `slope >= 0`.
- New config block `training.censored_loss.{slope, floor_val, ceil_val}`, validated conditionally when loss == `censored_asym_l1` in `src/config_validation.py:177`.
- Updated `config/egnn_standalone_censored.yaml` with the new block.

Verified with a 6-point smoke test (config validates, missing block raises, math matches old output, out-of-range + isclose drift + bad bounds all fail fast).

### 2b. New aux features: R_g + asphericity

Definitions (per conformer, heavy atoms only, equal weighting):
```
centered = r_i - r_cm
S = centered^T @ centered / N             (gyration tensor, 3x3)
λ_1 ≤ λ_2 ≤ λ_3 = eigenvalues of S
R_g (Å)          = sqrt(λ_1 + λ_2 + λ_3)
asphericity (Å²) = λ_3 - (λ_1 + λ_2) / 2
```

- **Script**: `scripts/data_analysis/compute_shape_features.py` — vectorized per-molecule (1M conformers in ~3s). Output: `data/CycPeptMPDB-4D_shape_features.pt`.
- **Merge script**: `scripts/merge_shape_features.py` — concatenates shape features into existing aux cache, converts Å -> nm / Å^2 -> nm^2 to match PSA/NPSA convention. Output: `data/CycPeptMPDB-4D_hexane+water_noH_9aux.pt`.

**New cache schema** (9 features now):
```
aux_feature_names = [npsa, psa, hb, da_pairs, epb, vdwaals, g_solv, r_g, asphericity]
```

**Norm stats** (pooled over both envs):
- r_g: mean 0.517 nm, std 0.041 nm
- asphericity: mean 0.088 nm^2, std 0.041 nm^2

**Environment signal confirmed**: peptides are both **more compact AND more isotropic in hexane** than water (chameleonic-permeation hypothesis) — so these features are doing something the existing aux set wasn't.

| env | R_g (nm) | asphericity (nm^2) |
|---|---|---|
| hexane | 0.509 +/- 0.039 | 0.0825 +/- 0.039 |
| water  | 0.524 +/- 0.042 | 0.0942 +/- 0.041 |

### 2c. Other diagnostic scripts written

- `scripts/model_performance_analysis/late_fusion_2d_3d.py` — MAE-minimized linear / convex / simple-avg fusion + 5-fold CV
- `scripts/model_performance_analysis/error_profile_by_target.py` — MAE and signed bias binned by target
- `figures/late_fusion_2d_3d.png`
- `figures/error_profile_by_target.png`

---

## 3. Pretraining Strategy

### Approach: aux-target supervised pretraining (NOT coord denoising)

Rationale:
- Coord denoising teaches generic geometric prior (nabla log p(structure)) — not permeability-aligned.
- Aux targets (PSA, NPSA, R_g, IMHB, desolvation DeltaG) are **mechanistically aligned** with permeability determinants.
- Aux labels already sitting in the 9aux cache — zero compute to generate.
- Can scale later if/when more unlabeled peptides are added.

### Architecture: use current backbone, drop transformer to 1 layer

From `experiments/painn/run_painn_ensemble_2env_split0/config.yaml`:

```yaml
gnn.painn:
  hidden_nf: 128
  n_layers: 3
  n_rbf: 20
  cutoff: 5.0
conformer_transformer:
  d_model: 128
  n_heads: 4
  n_layers: 2      # ← reduce to 1 (set-aggregation only; pretrained backbone carries most representation)
  dropout: 0.1
  pooling: cls
head:
  d_hidden: 64
  dropout: 0.27
```

Keep backbone at current scale for the first pipeline. Scale up (`hidden_nf: 256` or `n_layers: 4`) only if the pretrain+finetune pipeline shows promise. Don't sweep both dimensions simultaneously.

### Pretraining pipeline

- **What's trained**: backbone + aux_head only. The transformer and PAMPA head receive NO gradients (aux_head branches off pre-transformer tokens — confirmed at `src/networks/cycloformer_model.py:557`).
- **Loss**: aux-only (`main_loss_weight = 0`).
- **Data**: same 5k labeled set in 9aux cache (no external unlabeled data yet).
- **HPs**: reuse current PaiNN training config (LR 5e-4, wd 1.7e-4, cosine scheduler, etc.). Don't tune pretrain HPs — tune fine-tune HPs instead.
- **Aux weights**: after z-scoring (already done by existing norm_stats), all weights = 1.0 as neutral default for first run. Add `r_g: 1.0, asphericity: 1.0` to the features/weights list.
- **Epochs**: 100-200, save periodic checkpoints.

### Fine-tuning pipeline

- Load pretrained backbone weights only (NOT optimizer state; start epoch 0).
- Fresh conformer transformer (1 layer) + PAMPA head.
- Main loss enabled (L1 default; censored_asym_l1 optional as a later sweep).
- Small aux loss weight (0.1-0.3) as regularizer; dropping aux entirely can cause backbone drift.
- Backbone LR = 0.1x head LR, OR freeze backbone for first 10-20% of epochs then unfreeze.

### Anti-patterns to avoid

- **Don't** chase best aux-loss checkpoint. Pretrain quality = downstream MAE after fine-tune, not pretrain val loss.
- **Don't** sweep pretrain HPs. Multiplicative compute cost, marginal gain.
- **Do** a small 3x3 grid at fine-tune time: (3 pretrain checkpoints at epochs 100/150/200) x (3 fine-tune LRs). This is where HP effort actually pays.

---

## 4. Remaining Code Changes (implement before running)

### 4a. `training.main_loss_weight` (default 1.0)

- Add field to YAML schema.
- Multiply `main_loss` by this weight in both train and eval loops:
  - `src/networks/cycloformer_training.py:121` -> `loss = (args.main_loss_weight * main_loss + aux_loss) / args.accumulate_grad_batches`
  - `src/networks/cycloformer_training.py:173` -> same change
- Validate in `_validate_training` in `src/config_validation.py`. Require nonnegative number; optional with default 1.0.

### 4b. `paths.pretrained_checkpoint` (separate from `load_checkpoint`)

- `load_checkpoint` = full resume (loads optimizer state + epoch). Keep as-is.
- `pretrained_checkpoint` = backbone warm-start. Loads `state_dict` only, uses fresh optimizer, starts from epoch 0.
- Add helper `load_pretrained_state(module, path)` alongside `load_state` in `src/trainer.py`.
- In `Trainer.fit`: if `load_checkpoint` is None AND `pretrained_checkpoint` is set, call `load_pretrained_state`. Fast-fail if both are set (ambiguous).
- Arch MUST match between pretrain and finetune (we're keeping both at 1-layer transformer), so strict state_dict loading is fine.
- Validate path exists in `_validate_paths`.

### 4c. Two new configs

**`config/painn_pretrain_1tf.yaml`** (based on `experiments/painn/run_painn_ensemble_2env_split0/config.yaml`):
- `paths.cache_file: data/CycPeptMPDB-4D_hexane+water_noH_9aux.pt`
- `conformer_transformer.n_layers: 1`
- `auxiliary.features`: append `r_g, asphericity`; set weights 1.0 after z-score
- `training.main_loss_weight: 0`
- `training.version: painn_pretrain_aux9_1tf_split0`

**`config/painn_finetune_1tf.yaml`** (copy of above):
- `conformer_transformer.n_layers: 1`
- `training.main_loss_weight: 1`
- `paths.pretrained_checkpoint: experiments/painn/run_painn_pretrain_aux9_1tf_split0/best_epoch_ckpt.pth`
- Possibly reduce `training.learning_rate` or set up discriminative LR (backbone 0.1x head) — needs a small sweep
- `training.version: painn_finetune_aux9_1tf_split0`

---

## 5. Execution Plan for SSH Session

```bash
# Activate env
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ensemformer

# (Optional) smoke test the infra changes first
python scripts/dry_run.py --config config/painn_pretrain_1tf.yaml

# Stage 1: pretrain
python scripts/main_train.py --config config/painn_pretrain_1tf.yaml

# Stage 2: finetune (once pretrain done)
python scripts/main_train.py --config config/painn_finetune_1tf.yaml

# Evaluate on test
python scripts/model_performance_analysis/predict_test_set.py --run_dir experiments/painn/run_painn_finetune_aux9_1tf_split0
```

---

## 6. Success Criteria

| Metric | Target |
|---|---|
| Finetuned PaiNN test MAE | < 0.1865 (beat baseline PaiNN) |
| Finetuned PaiNN test MAE | < 0.1615 (beat DMPNN 2D — stretch goal) |
| Residual correlation with DMPNN | < 0.77 (indicates the pretrained model sees different signal) |

If the pretrained PaiNN ties DMPNN: pipeline is working, worth scaling (more unlabeled data, bigger backbone). If it just matches unpretrained PaiNN: something's wrong — check that backbone weights actually transferred (compare parameter norms before/after loading), check aux head is getting gradients.

---

## 7. Follow-up Decisions (later, not blocking)

- **Backbone scale-up** (hidden_nf 128 -> 256, n_layers 3 -> 4+) — only after this pipeline confirms pretraining helps.
- **Censored loss at finetune** — will reduce absolute MAE (clamp rows contribute ~20% of error despite being 5% of data) but won't close the DMPNN gap.
- **Unlabeled peptide generation** — the real scale-up. MCMC+minimization conformers. Compute aux descriptors on them (SASA/PSA/R_g/asph are few-line geometry computations). Add thermal noise augmentation to compensate for MCMC -> MD distribution shift.
- **1-layer transformer** vs 2-layer — once pretrained baseline is fixed, run a single ablation back to 2 layers to confirm the reduction didn't hurt.

---

## 8. Files Changed / Created This Session

**Modified**
- `src/networks/cycloformer_model.py` — censored loss hardening; loss plumbing in CycloFormerModule
- `src/config_validation.py` — conditional `training.censored_loss` validation
- `config/egnn_standalone_censored.yaml` — new `censored_loss` block

**Created**
- `scripts/model_performance_analysis/late_fusion_2d_3d.py`
- `scripts/model_performance_analysis/error_profile_by_target.py`
- `scripts/data_analysis/compute_shape_features.py`
- `scripts/merge_shape_features.py`
- `data/CycPeptMPDB-4D_shape_features.pt` (intermediate; can be deleted after 9aux cache is verified)
- `data/CycPeptMPDB-4D_hexane+water_noH_9aux.pt` (the new cache; point all future PaiNN configs here)
- `figures/late_fusion_2d_3d.png`
- `figures/error_profile_by_target.png`
