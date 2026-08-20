# EnsemFormer — Project Architecture & Developer Guide

## Project Snapshot

EnsemFormer trains macrocyclic peptide membrane-permeability models on multi-source CycPeptMPDB-4D data (Kelly + Townsend + Furukawa + Naylor + Wang, ~5142 peptides).

Two training modes:
- **Single**: backbone $\to$ per-peptide feature $\to$ `ScalarHead` $\to$ predicted scalar $y$ (`PAMPA_norm`).
- **Pair**: backbone runs on both peptides $\to$ pair head (`head.kind`: `concat` / `diff_mean_cos` / `concat_hadamard` / `concat_diff_hadamard`) $\to$ model scores the pair antisymmetrically as $0.5 \times (\text{head}(f_A, f_B) - \text{head}(f_B, f_A))$. The score is read as $\Delta y$ (`censored_mse`) or as directional logit (`significance_bce`).

Modality backbones (5 options):
- 2D: `chemprop2d`, `gin_vn`, `attentivefp`, `graphgps`
- 3D/4D: `painn3d` (supports single conformer rep frame or Cartesian multi-frame ensemble averaging)

---

## Core Pipeline

```text
config/sweeps/*.yaml -> scripts/run_sweep.py
                      -> scripts/main_train_{pair,single}.py -> best_epoch_ckpt.pth
                      -> scripts/main_infer_{pair,single}.py -> per_(pair|peptide)_predictions.{pkl,csv}
                      -> scripts/main_perf.py                -> perf_metrics.csv
```

---

## Source-of-Truth Modules

### 1. Objectives & Loss (`src/objectives/`)
- `src/objectives/base.py`: Abstract `BaseObjective` interface (`training_loss`, `train_metric`, `evaluate`, `val_metric_key`).
- `src/objectives/censored_mse.py`: Universal Censored MSE math (`censored_residual`, `censored_mse`, `censored_mae`) supporting hard ($\alpha=0$) and leaky ($\alpha>0$) censoring + `SingleCensoredMseObjective` & `PairCensoredMseObjective`.
- `src/objectives/significance_bce.py`: Soft-label directional BCE (`soft_significance_label`, `pair_significance_loss`) + `PairSignificanceBceObjective`.
- `src/objectives/__init__.py`: Factory `build_objective(cfg, mode="single" | "pair")`.

### 2. Data Loading (`src/`)
- `src/peptide_table.py`: `PeptideTable` managing CSV loading, split resolution (`train_pids`, `val_pids`, `test_pids`), target tensors, and allowed pid filtering.
- `src/base_loader.py`: `PeptideLoader` abstract base class providing unified batch iteration, properties, and edge-pool loading.
- `src/chemprop_loader.py` / `src/pyg_loader.py` / `src/three_d_loader.py`: Modality-specific loaders subclassing `PeptideLoader`.
- `src/loader_factory.py`: `build_single_loader()` and `build_pair_loader()`.

### 3. Training Engine (`src/training/`)
- `src/training/epoch_loop.py`: Mode-agnostic `run_training()` and `train_one_epoch()` executing both Single and Pair training.
- `src/training/checkpoint.py`: Unified `save_checkpoint()` and `load_checkpoint()`.
- `src/training/early_stopping.py`: Early stopping with patience tracking.
- `src/training/lr_schedule.py`: Warmup + Cosine LR scheduler.
- `src/single_sampler.py`: `SinglePeptideSampler`.
- `src/pair_edge_sampler.py`: `PairEdgeSampler` and pair edge collation.

### 4. Inference & Evaluation (`src/evaluation/` & `src/`)
- `src/pair_inference.py`: Consolidated edge prediction routines (`predict_edges`, `predict_edges_significance`, `predict_edges_multiframe`).
- `src/performance_metrics.py`: Ranking & accuracy metrics (`compute_directional_accuracy`, `compute_brier_score`, `compute_hit_at_k`, `compute_mae`, `compute_spearman`, `compute_pr_auc`, `y_to_delta_y`, `delta_y_to_y`).
- `src/evaluation/change_types.py`: Subgroup stratification for lead optimization (D/L stereo-flips, methylations, sidechains).
- `src/data_paths.py`: Central dataset paths and source constants.

### 5. Scripts (`scripts/`)
- `scripts/main_train_single.py`: Single mode training composer.
- `scripts/main_train_pair.py`: Pair mode training composer.
- `scripts/main_infer_single.py`: Single mode inference on all peptides.
- `scripts/main_infer_pair.py`: Pair mode inference over edge pools.
- `scripts/main_perf.py`: Comprehensive metrics aggregator across R2/R3 regimes and mutation change types.
- `scripts/run_sweep.py`: Declarative multi-split sweep orchestrator.

---

## Commands

```bash
# Run full test suite
pytest tests/ -v

# Run single or pair training on a specific config
python scripts/main_train_single.py --config config/train.yaml
python scripts/main_train_pair.py --config config/train.yaml

# Run declarative multi-split sweep
python scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop.yaml --splits 0 1 2

# Run post-training inference and performance evaluation
python scripts/main_infer_pair.py --baseline-dir experiments/pair_chemprop2d_censored_noclip
python scripts/main_perf.py --mode pair --baseline-dir experiments/pair_chemprop2d_censored_noclip
```
