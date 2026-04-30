# PaiNN Pretraining + BN Ablation — Findings

Session date: 2026-04-18. Pretrain-then-finetune experiments and a BN ablation on the no-pretrain baseline.

---

## 1. Setup

**Task.** Close the gap between PaiNN (3D) and DMPNN (2D) on CycPeptMPDB-4D PAMPA regression, split 0.

**Backbone pretrain.** Supervised on 9 per-conformer aux features (`npsa, psa, hb, da_pairs, epb, vdwaals, g_solv, r_g, asphericity`). Backbone-only; no transformer, no PAMPA head. Script: `scripts/pretrain_backbone.py`.

- Data: `CycPeptMPDB-4D_hexane+water_noH_9aux.pt` (9aux cache, built this session — see `scripts/data_analysis/compute_shape_features.py` + `scripts/merge_shape_features.py`).
- Split: `split_pretrain` column added to `CycPeptMPDB-4D_WuXiFixed.csv`, random 90/10 (seed 42) -> 4644 train / 516 val.
- Transductive overlap: ~89-91% of each downstream split's test peptides are in pretrain train (aux-feature leak only, no PAMPA leak).
- Arch: PaiNN `hidden_nf=128, n_layers=3, n_rbf=20, cutoff=5.0` + small aux head.
- HPs: 500 epochs, bs=128, lr 5e-4 cosine, wd 1.7e-4, patience=100, delta=1e-4.
- **Pretrain result**: best val z-L1 **0.1624 at epoch 476**. Wall time ~51 min.

---

## 2. Downstream Finetune Results

### 2.1 Baseline PaiNN (no pretrain, 4 seeds on split 0)

| Run | Test MAE |
|---|---|
| `run_painn_ensemble_2env_split0` (default seed) | 0.1862 |
| `..._seed42` | 0.1937 |
| `..._seed4242` | 0.1994 |
| `..._seed424242` | 0.1953 |
| **Mean** | **0.1937** |
| **Std** | **0.0055** |

### 2.2 Pretrain + finetune variants (all on split 0)

| Run | Variant | Best val MAE | val ep | **Test MAE** | R^2 | Pearson |
|---|---|---|---|---|---|---|
| `run_painn_finetune_aux9_1tf_split0` | aux9 + 1tf + no freeze, seed 42 | 0.1968 | 120 | **0.1812** | 0.522 | 0.723 |
| `run_painn_finetune_aux0_freeze20_split0` | aux0 + freeze 20 ep | 0.1948 | 138 | 0.1954 | 0.459 | 0.681 |
| `run_painn_finetune_aux9_1tf_disclr_split0` | aux9 + disclr (backbone 0.1x LR) | 0.1924 | 23 | 0.1938 | 0.443 | 0.682 |
| `run_painn_finetune_aux9_1tf_seed2024_split0` | same as 2.2 row 1 but seed=2024 | 0.1909 | 49 | 0.1953 | 0.451 | 0.679 |

**Verdict: the 0.1812 was a seed fluke.** The seed-2024 repro (same config, different seed) gave 0.1953 — essentially matching the other two pretrain variants and the baseline mean. Four pretrain runs span 0.1812–0.1954, mean 0.1914, sigma 0.007. Baseline mean 0.1937 +/- 0.006 is within this range.

At this pipeline + data scale, **aux-only pretraining does not reliably improve test MAE**.

### 2.3 BN ablation on the baseline (no pretrain)

Test whether `pre_transformer_bn` / `post_pool_bn` are still load-bearing for PaiNN (which produces already-diverse features, unlike the collapsed EGNN/CPMP backbones that motivated BN).

| | Test MAE | Test RMSE | Test R^2 | Pearson |
|---|---|---|---|---|
| PaiNN baseline **with BN** (original, seed 42) | 0.1862 | 0.2769 | 0.487 | 0.709 |
| **PaiNN baseline WITHOUT BN** (same seed) | **0.1862** | 0.2806 | 0.474 | 0.696 |

MAE is bit-identical. RMSE / R^2 / Pearson differ by < 0.014 — within single-seed noise. **BN is a no-op for PaiNN.** Val MAE plateau is actually *more* stable without BN (last-20-epoch std 0.0003 vs ~0.01 with BN) — no mini-batch-stat perturbation.

Safe to drop `pre_transformer_bn` and `post_pool_bn` for PaiNN in future configs. Net neutral on metrics, ~1k fewer parameters, cleaner code.

---

## 3. Diagnostic Findings

### 3.1 Backbone weight drift during finetune

Compared backbone state_dicts: pretrained `best_backbone.pth` vs post-finetune `best_epoch_ckpt.pth`.

- **`||Deltaweights|| / ||pretrained|| = 79.85%`** — backbone moved ~80% of its pretrained norm during finetune.
- Individual biases moved 5-12x original magnitude; weight matrices 90-98% of original norm.

At LR 5e-4 over 200 epochs, "finetune" is effectively "retrain from a warm start", not gentle refinement.

### 3.2 Aux-decodability probe

Loaded each backbone into the same pretrain aux_head. Measured val aux z-L1.

| backbone | aux_head | val z-L1 |
|---|---|---|
| Pretrained | pretrain | 0.17 (reference) |
| **Post-finetune** | pretrain | **69.2** |
| Random | pretrain | 66.5 (untrained floor) |

Post-finetune is indistinguishable from random from the pretrain-aux-head's perspective. The finetune rotated the feature geometry enough that the pretrain head can't read it.

Caveat: doesn't give the aux head a chance to re-adapt. A freeze-backbone + retrain-aux-head test would distinguish "kept useful structure in different orientation" from "lost structure entirely".

### 3.3 Intra-peptide conformer similarity (pretrained backbone)

Per val peptide: pretrained backbone on 200 conformers (100 hex + 100 water), sum-pooled. Pairwise cosine similarity. ~10M pairs.

| | value |
|---|---|
| overall mean / median | 0.87 / 0.91 |
| p95 / p99 | 0.98 / 0.99 |
| fraction > 0.99 | 0.33% (no collapse) |

| pair type | mean | median |
|---|---|---|
| hex-hex | 0.942 | 0.954 |
| water-water | 0.927 | 0.942 |
| **hex-water** | **0.802** | 0.837 |

Healthy: conformers within env are similar-but-distinct (~0.94), cross-env pairs are notably less similar (0.80) — backbone is actively encoding environment-dependent shape (chameleonic signal). No collapse.

### 3.4 Intra vs inter across all checkpoints (old-methodology reference)

Reran `investigate_conformer_diversity.py` (same script as `docs/experiments/feature-diversity.md` used, 100 stratified peptides, `extract_features` path) on all relevant checkpoints for direct comparability.

| checkpoint | intra | inter (centroids) |
|---|---|---|
| `run_painn_cutoff5_rbf20_split0` (doc ref 0.824) | 0.8239 | 0.11 |
| `run_painn_ensemble_2env_split0` baseline | 0.6297 | 0.05 |
| **`painn_pretrain_aux9` (pretrained only)** | **0.8627** | **0.7218** |
| `run_painn_finetune_aux9_1tf_split0` (0.1812 run) | 0.5796 | 0.05 |
| `run_painn_finetune_aux9_1tf_disclr_split0` (0.1938 run) | 0.6158 | 0.01 |

**Key finding on the pretrained backbone:** inter-peptide centroid cosine = **0.72**. Every trained PaiNN has inter in 0.01–0.11 range. The pretrained backbone does NOT separate peptides from each other in feature space.

**Why:** aux pretraining doesn't require peptide identity. Two different peptides with similar surface chemistry produce similar aux values, so the backbone isn't incentivized to separate them. It just needs to encode whatever drives aux descriptors.

**Implication:** finetune has to rebuild peptide-identifying features *from scratch* (backbone moved 80% to do this, per 3.1). This isn't a "preservation failure" — the pretrained features *lack* a property (peptide identity) that finetune urgently needs.

---

## 4. Interpretation

1. **Pretraining did not reliably help.** Four pretrain+finetune variants span 0.181–0.195 test MAE. Mean 0.191 is indistinguishable from the 4-seed baseline mean (0.194). The one sub-0.19 run was a seed fluke, and all other preservation attempts (aux drop + freeze, discriminative LR, seed repro) failed to reproduce it.
2. **Feature-preservation interventions were insufficient.** The 80% backbone drift finding suggested pretraining gets washed out; but neither freeze nor disclr recovered meaningful gains. Likely explanation: aux pretraining never produced *peptide-separating* features in the first place (3.4, inter cosine 0.72), so preservation preserved the wrong thing.
3. **BN is not load-bearing for PaiNN.** Direct ablation with matched seed gave identical test MAE. BN was originally added to uncollapse EGNN/CPMP features; PaiNN doesn't need it.
4. **Transformer depth and 1tf-vs-2tf do not move the needle** (confirmed across multiple runs).
5. **The 2D-vs-3D gap is structural.** DMPNN (0.1615) -> PaiNN (~0.19) gap of ~0.025 MAE is resistant to: pretraining variants, preservation strategies, BN ablation, transformer depth changes. It looks architectural / signal-limited at this data scale.

---

## 5. Code Changes Made This Session

**`src/networks/cycloformer_model.py`**
- `CensoredAsymL1Loss` hardening: explicit args, `torch.isclose` clamp detection, fast-fail range check.
- Plumbed `loss_slope`/`loss_floor_val`/`loss_ceil_val` through `CycloFormerModule`.

**`src/networks/cycloformer_training.py`**
- `main_loss_weight` config field (multiplies PAMPA loss; 0 = aux-only pretrain).
- **Discriminative LR auto-trigger** in `configure_optimizers`: when `paths.pretrained_checkpoint` is set, backbone uses `0.1 x learning_rate`. Override with optional `training.backbone_lr_scale` (1.0 disables).

**`src/trainer.py`**
- `load_pretrained_state` dispatches on `backbone_state_dict` (from standalone pretrain) vs `state_dict` (full model ckpt).
- `backbone_freeze_epochs` schedule — freeze/unfreeze via `requires_grad` toggle; AdamW naturally skips grad-free params.

**`src/config_validation.py`**
- Validates `main_loss_weight`, `backbone_freeze_epochs`, `backbone_lr_scale`, `pretrained_checkpoint` (with mutual exclusion vs `load_checkpoint`), `training.censored_loss` block.

**New scripts**
- `scripts/pretrain_backbone.py` — standalone PaiNN pretraining.
- `scripts/data_analysis/compute_shape_features.py`, `scripts/merge_shape_features.py` — R_g/asphericity -> 9aux cache.

**Data**
- `data/CycPeptMPDB-4D_hexane+water_noH_9aux.pt` — new cache with r_g + asphericity.
- `CycPeptMPDB-4D_WuXiFixed.csv` — added `pretrain_split` column (90/10 random, seed 42).

---

## 6. Deferred / Worth Trying Later

- **Contrastive / peptide-identity pretraining objective.** Hypothesized from 3.4: aux pretraining doesn't separate peptides, so something like "same-peptide conformers as positives, different peptides as negatives" would give a better starting point. Real architectural change — not just pipeline tuning.
- **External unlabeled data pretraining** (GEOM-drugs etc.). Only worth the engineering cost if preservation is fixed first.
- **Data generation for 5-mers via MCMC / diffusion** — distribution mismatch with existing 6/7/10-mers limits value at small scale (<50k).
