# MacroMMP — Project Architecture & Developer Guide

## Project Snapshot

MacroMMP trains macrocyclic peptide membrane-permeability models on multi-source CycPeptMPDB-4D data (Kelly + Townsend + Furukawa + Naylor + Wang, ~5142 peptides).

Two training modes:
- **Single**: backbone $\to$ per-peptide feature $\to$ `ScalarHead` $\to$ predicted scalar $y$ (`PAMPA_norm`).
- **Pair**: backbone runs on both peptides $\to$ pair head (`head.kind`: `concat` / `diff_mean_cos` / `concat_hadamard` / `concat_diff_hadamard`) $\to$ model scores the pair antisymmetrically as $0.5 \times (\text{head}(f_A, f_B) - \text{head}(f_B, f_A))$. The score is read as $\Delta y$ (`censored_mse`).

Backbones (5 options, all 2D graph encoders): `chemprop2d`, `gin_vn`, `attentivefp`, `graphgps`, `pna`.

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

### 1. Loss Objectives (`src/loss/`)
- `src/loss/base.py`: Abstract `BaseObjective` interface (`training_loss`, `train_metric`, `evaluate`, `val_metric_key`).
- `src/loss/censored.py`: Universal Censored MSE math (`censored_residual`, `censored_mse`, `censored_mae`) supporting hard ($\alpha=0$) and leaky ($\alpha>0$) censoring + `SingleCensoredMseObjective` & `PairCensoredMseObjective`.
- `src/loss/__init__.py`: Factory `build_objective(cfg, mode="single" | "pair")`.

### 2. Data Loading & Featurization (`src/loaders/`)
- `src/loaders/peptide_table.py`: `PeptideTable` managing CSV loading, split resolution (`train_pids`, `val_pids`, `test_pids`), target tensors, and allowed pid filtering.
- `src/loaders/base_loader.py`: `PeptideLoader` abstract base class providing unified batch iteration, properties, and edge-pool loading.
- `src/loaders/chemprop_loader.py`: Chemprop 2D molecular graph featurizer & collator.
- `src/loaders/pyg_loader.py`: PyG/OGB molecular graph featurizer (with RWSE support) & collator.
- `src/loaders/pair_dataset.py`: `PairEdgeDataset` (map-style over anchor peptides) + `build_pair_dataloader`, plus `load_edge_pools` and pair edge collation.
- `src/loaders/all_pairs_dataset.py`: `AllPairsDataset` + `build_all_pairs_dataloader` — Pair training sampler selected by `data.pair_sampling: all_pairs`; partner is any training peptide of the same source and ring closure (no distance limit), drawn on the fly. Validation/test still use the pair-graph pools.
- `src/loaders/single_dataset.py`: `SinglePeptideDataset` + `build_single_dataloader`.
- `src/loaders/loader_factory.py`: `build_single_loader()` and `build_pair_loader()`.

### 3. Training Engine (`src/training/`)
- `src/training/epoch_loop.py`: Mode-agnostic `run_training()` and `train_one_epoch()` executing both Single and Pair training.
- `src/training/checkpoint.py`: Unified `save_checkpoint()` and `load_checkpoint()`.
- `src/training/early_stopping.py`: Early stopping with patience tracking.
- `src/training/lr_schedule.py`: Warmup + Cosine LR scheduler.

### Archived (`archive/`)
Retired code kept for provenance; imported by nothing. See `archive/README.md`.

### 4. Inference, Metrics & Analysis (`src/metrics/` & `src/`)
- `src/pair_inference.py`: Edge prediction routine (`predict_edges`).
- `src/metrics/performance_metrics.py`: Ranking & accuracy metrics (`compute_directional_accuracy`, `compute_brier_score`, `compute_hit_at_k`, `compute_mae`, `compute_spearman`, `compute_pr_auc`, `y_to_delta_y`, `delta_y_to_y`).
- `src/metrics/change_types.py`: Subgroup stratification for lead optimization (D/L stereo-flips, methylations, sidechains).
- `src/data_paths.py`: Central dataset paths and source constants.
- `src/helm.py`: `parse_helm_connectivity` (HELM string -> ring closure), shared by the pair-graph build and `AllPairsDataset`.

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
# Every command below runs in the mmp-unified conda env (training, inference, analysis, tests).

# Run full test suite
pytest tests/ -v

# Run single or pair training on a specific config
python scripts/main_train_single.py --config config/train.yaml
python scripts/main_train_pair.py --config config/train.yaml

# Run declarative multi-split sweep
python scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_lr3e4_5674_h1024_cos1000.yaml --splits 0 1 2

# Run post-training inference and performance evaluation
python scripts/main_infer_pair.py --baseline-dir experiments/pair_chemprop2d_7sources
python scripts/main_perf.py --mode pair --baseline-dir experiments/pair_chemprop2d_7sources
```
