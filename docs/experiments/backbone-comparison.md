# Backbone Comparison — Split 0 Test Results

## All Models on Split 0

| Backbone                       | Type | Mode          | Test MAE    | Pearson r   | RMSE        | R^2          |
|--------------------------------|------|---------------|-------------|-------------|-------------|-------------|
| **DMPNN** (no pretrain)        | 2D   | —             | **0.162**   | **0.764**   | **0.252**   | **0.577**   |
| **DMPNN** (Delaney pretrain)   | 2D   | —             | 0.174       | 0.750       | 0.259       | 0.551       |
| **PaiNN**                      | 4D   | ensemble 2env | 0.186       | 0.698       | 0.279       | 0.480       |
| **EGNN**                       | 4D   | ensemble 2env | 0.193       | 0.665       | 0.298       | 0.405       |
| **GemNet**                     | 4D   | ensemble 2env | 0.205       | 0.648       | 0.303       | 0.388       |

Target: Normalized PAMPA permeability (log-scale). Lower MAE is better. Higher Pearson r / R^2 is better.

All 3D models use 50 conformers (25 per env, hexane + water), auxiliary tasks enabled, cosine LR scheduler.

DMPNN: DeepChem 2.7.1, 2000 epochs, patience 200, batch_size 64, CPU training. Split indexing corrected (DMPNN seed N = our split N-1).

## Key Observations

### 1. 2D DMPNN beats all 3D models

DMPNN without pretraining achieves the best MAE (0.162) and Pearson r (0.764) on split 0. All 3D conformer-ensemble models trail by 0.02–0.04 MAE. This holds despite 3D models having access to coordinates, distances, and 50 conformers per molecule.

### 2. Among 3D models, PaiNN and EGNN lead

PaiNN leads the 4D models (MAE 0.186). EGNN follows at 0.193. GemNet trails at 0.205.

### 3. GemNet — most expressive but worst performance

GemNet uses triplet (angle-based) interactions, the most geometrically expressive of the 4 backbones. Yet it ranks last. Possible causes: harder to optimize with small data, or angular information is not useful for this property.

### 4. Pretraining hurts DMPNN on split 0

DMPNN without Delaney pretraining beats the pretrained version on split 0 (0.162 vs 0.174). This is the only split where this happens — pretrain wins on 8/9 other splits. Likely a quirk of split 0's data distribution.

## Why Does 2D Beat 3D?

### Property-level argument

PAMPA permeability is a passive membrane transport measurement. It correlates strongly with:
- Lipophilicity (cLogP) — computable from 2D structure
- Hydrogen bond donors/acceptors — computable from 2D structure
- Polar surface area — largely a 2D property
- Molecular weight — trivially 2D

Unlike steric properties (e.g., Sterimol descriptors in the Kraken dataset), permeability is not defined by 3D shape. A 2D model can capture the dominant features without conformer geometry.

### Feature-level argument

DMPNN uses 133 atom features (via RDKit/OGB) including hybridization, chirality, and atomic mass. Our 3D models use 25 atom features. However, 3D models should learn hybridization and chirality from coordinates — the question is whether they do so effectively with only 5,160 training molecules.

### Architecture-level argument

DMPNN performs directed edge-based message passing, avoiding "tottering" (messages bouncing back along the same edge). GemNet also updates edge features via triplet interactions, making it the closest 3D analogue to DMPNN. Yet GemNet performs worst among the 3D models, suggesting the edge-update mechanism doesn't transfer its 2D advantage to 3D.

### Dataset-level argument

The MARCEL benchmark (ICLR 2024) found that 2D models are preferred for smaller datasets (< ~5K molecules), while 3D models excel on larger datasets (75K+) and reaction/steric tasks. Our dataset (5,160 molecules) falls in the small-data regime.

MARCEL's Kraken dataset (1,552 molecules, smaller than ours) is an exception — 3D ensemble wins there because the targets are literal 3D shape measurements (Sterimol descriptors in Angstroms). The property type matters more than dataset size.

## Failed Experiment: Censored L1 Loss

Hypothesis: the model rarely predicts extreme values (-1.0 or 1.0) because L1 loss pushes censored samples toward the boundary rather than past it. A censored loss that zeroes out the penalty when predictions are on the "correct" side should help.

| | PaiNN L1 (baseline) | censored (no warmup) | censored (warmup 50) |
|---|---|---|---|
| Test MAE | **0.186** | 0.247 | 0.217 |
| Test Pearson r | **0.698** | 0.447 | 0.561 |
| Test R^2 | **0.480** | -1.216 | 0.098 |

Both censored variants are significantly worse. Without warmup, zeroing the loss for ~5% of samples from the start destabilizes training (R^2 = -1.2). With warmup (standard L1 for 50 epochs, then censored), the model is more stable but still degrades after the switch.

Root cause: zeroing the gradient for censored samples lets their predictions drift to extreme values, which corrupts the shared backbone representation and hurts all predictions.

Also tried output clamping (hard clip to [-1, 1] after MLP head):

| | PaiNN L1 (baseline) | + clamp [-1, 1] |
|---|---|---|
| Test MAE | **0.186** | 0.191 |
| Test Pearson r | **0.698** | 0.658 |
| Test R^2 | **0.480** | 0.400 |

Clamp kills gradients for predictions outside [-1, 1], slightly hurting performance.

Conclusion: standard L1 without modification is the best loss for this task. Attempts to handle censored targets via loss modification or output clamping all degrade performance.

## Data Sources

- DMPNN results: `experiments/dmpnn/no_pretrain/pretrain_ablation.md`
- EGNN results: `experiments/egnn/run_egnn_ensemble_aux_2env_split0/logs/csv/metrics.csv`
- PaiNN results: `experiments/painn/run_painn_ensemble_2env_split0/logs/csv/metrics.csv`
- GemNet results: `experiments/gemnet/run_gemnet_ensemble_nscc/logs/csv/metrics.csv`
- MARCEL context: `docs/experiments/marcel-benchmark-summary.md`
