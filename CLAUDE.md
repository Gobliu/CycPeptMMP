# EnsemFormer — Claude Code Project Context

IMPORTANT: Where to save what:
- **Experiment conclusions, sweep results, reference docs** -> `docs/` (not auto-memory, not here)
- **Project notes, design decisions, working constraints** -> this file (`CLAUDE.md` at repo root)
- **Auto-memory (`~/.claude/.../memory/`)** -> only user preferences, env setup, feedback. Never experiment results.

**Terminology:** `single` = single-peptide model (one peptide -> predicts scalar `y`); `pair` = pair model (two peptides -> predicts `Delta_y`). The prefix lives in script names (`main_train_single.py` / `main_train_pair.py`, `main_infer_single.py` / `main_infer_pair.py`). Both modes share **one** `config/train.yaml`; the mode is selected by which script you invoke, not by a YAML field.

## Project Snapshot

EnsemFormer trains peptide membrane-permeability models on multi-source CycPeptMPDB-4D data (Kelly + Townsend + Furukawa + Naylor + Wang, ~5142 peptides). Two modes:

- **Single**: backbone -> per-peptide feature -> `ScalarHead` -> predicted `y` (PAMPA_norm).
- **Pair**: backbone runs on both peptides -> a pair head (`head.kind`: `concat` / `diff_mean_cos`) -> predicted `Delta_y` (`loss.kind: mse`) or a direction logit (`significance_bce`). Swap-augmented at train time.

Both modes share a backbone registry (5 options: `chemprop2d`, `painn3d`, `attentivefp`, `gin_vn`, `graphgps`). Heads have identical structure (3-linear MLP with `h = 2 * in_dim`); only the input width differs (single feature vs concat). Loss is MSE (regression-only).

Pipeline:
```
config/train.yaml -> main_train_{pair,single}.py -> best_epoch_ckpt.pth
                  -> main_infer_{pair,single}.py -> per_(pair|peptide)_predictions.{pkl,csv}
                  -> notebook + src/performance_metrics.py -> MAE / Spearman / PR-AUC
```

## Code Style

- **No default arguments.** Required inputs must be explicitly provided — never hidden behind defaults. A reader (or a log) should be able to tell exactly what was used without reading the source.
- **Fast-fail error handling.** Raise an error and stop. No silent `try/except`, bare `except`, `warnings.filterwarnings("ignore")`, or any mechanism that hides errors. Approved exceptions live in `docs/code/error-handling-exceptions.md`.

## Design Decisions

- **YAML-only config.** All training configuration lives in `config/train.yaml`, passed via `--config`. No CLI overrides on the train script — the YAML is the single source of truth. A copy is saved into the run directory alongside logs/checkpoints.
- **One config, mode = script choice.** Both Pair and Single train scripts accept the same `train.yaml`. Switching modes = different script invocation, not a YAML edit.
- **Single peptide pool follows the pair graphs.** At Single training time, the loader filters the CSV to peptides that appear in at least one edge of `data.sources.*.graph_pkl` (union). Toggling clip vs noclip paths in YAML therefore controls the Single training pool consistently with Pair.
- **Regression-only.** No classification mode. Loss = swap-augmented MSE on `Delta_y` (Pair) or plain MSE on `y` (Single).
- **Head widths are derived, not configured.** `_three_linear_mlp` (pair) and `ScalarHead` (single) compute `h = 2 * in_dim` internally; `head.kind` picks the pair parameterization, and that sets `in_dim`. The one exception is `head.hidden_dim`, an optional **Single-only** override (absent == derived) added for the capacity-matched Single baseline — a Pair head takes two features, so its derived `h` is quadratically larger, and matching that is the only way to rule out "the pair model is just bigger".
- **Sweep configs are auto-generated.** `scripts/patch_yaml.py` materializes a per-run YAML from `train.yaml` via `--set key.path=value` overrides + an optional `--clip` flag. The patched config goes to the run dir and the train script saves a copy as the canonical record.

## Source-of-Truth Files

Training entrypoints:
- `scripts/main_train_pair.py`: Pair train loop.
- `scripts/main_train_single.py`: Single train loop.

Loader dispatch:
- `src/loader_factory.py`: `build_pair_loader()` / `build_single_loader()` map
  `backbone.kind` to one of three data modalities (chemprop / pyg / painn3d) and
  construct the matching loader. Everything else that used to be per-backbone —
  `to_device`, `set_train_mode`, `set_eval_mode` — is a method on the loader
  classes, so no script branches on `backbone.kind`.

Inference entrypoints:
- `scripts/main_infer_pair.py`: load checkpoint, write `per_pair_predictions.pkl`
  (`regime, source, dis, id_i, id_j, delta_y_pred, delta_y_true, zone, type`).
- `scripts/main_infer_single.py`: load checkpoint, write `per_peptide_predictions.csv`
  (`CycPeptMPDB_ID, SMILES, role, true, pred`).

Preprocessing:
- `scripts/preprocess_trajectories.py`: build the painn3d 72-d cache from trajectory PDBs.
- `scripts/data_analysis/build_*_pair_graph.py`: per-source pair-graph builders.
- `scripts/data_analysis/build_noclip_pair_graphs.py`: noclip pair-graph builders.

Models:
- `src/networks/backbones.py`: 5 backbone classes + `build_backbone()` factory (shared by Single and Pair).
- `src/networks/painn_backbone.py`: raw PaiNN module.
- `src/pair_model.py`: `ConcatPairHead` + `DiffMeanCosPairHead` + `build_pair_head()` factory + `PairModel`.
- `src/single_model.py`: `ScalarHead` + `SingleModel`.

Data:
- `src/chemprop_loader.py` / `src/pyg_loader.py` / `src/three_d_loader.py`: per-modality loaders (chemprop BMG / PyG Batch / 3D dict). All accept an optional `allowed_pids` set to filter peptides, and all expose the same `collate` / `to_device` / `set_train_mode` / `set_eval_mode` surface.
- `src/pair_edge_sampler.py`: pair-graph loader (`load_edge_pools`, `load_pair_graph_pids`), `collate_edges()` for eval-side batching, and the node-uniform edge sampler.

Validation + analysis:
- `src/config_validation.py`: single `validate_config()` for both modes.
- `src/performance_metrics.py`: MAE / Spearman / PR-AUC + `y_to_delta_y` / `delta_y_to_y` reconstruction helpers. Imported from notebooks.

Sweep tooling:
- `scripts/patch_yaml.py`: apply `--set` overrides + `--clip` flag, write the patched config to a per-run path.
- `scripts/train_pair_chemprop_noclip_all_splits.sh`: example sweep template. Copy and edit the 4 knobs at the top (`MODE`, `BACKBONE`, `CLIP`, `RUN_NAME`) for new combos.

Configs:
- `config/train.yaml`: unified Pair/Single template (5 backbones switchable via `backbone.kind`).
- `config/preprocess_chemprop72d.yaml`: painn3d cache-build config (separate schema, used only by `preprocess_trajectories.py`).

## Data & Runtime Rules

- Painn3d backbone requires `paths.cache_pt` (a `.pt` cache built by `preprocess_trajectories.py`); other backbones ignore it.
- Pair graphs filter edges to `dis <= pair_dist_cutoff` at loader init.
- `data.sources` paths are the clip/noclip lever. Default `train.yaml` uses `_noclip_pair_graph.pkl` for all sources; `patch_yaml.py --clip` swaps to non-noclip variants.
- Single filtering: Single training uses `load_pair_graph_pids(data.sources)` to compute the allowed peptide set. Peptides in the CSV but absent from every pair-graph edge are dropped from Single training (so Single and Pair share the same peptide universe).
- Test held-out evaluation runs offline from saved predictions; in-training eval reports only `R{2,3}_val/MAE` for early stopping.

## Training / Inference Commands

```bash
# Single training run
python scripts/main_train_pair.py --config config/train.yaml
python scripts/main_train_single.py  --config config/train.yaml

# Inference on a trained sweep
python scripts/main_infer_pair.py --baseline-dir experiments/<run_name>
python scripts/main_infer_single.py  --baseline-dir experiments/<run_name>

# 10-split sweep (edit MODE / BACKBONE / CLIP / RUN_NAME at the top of the script)
bash scripts/train_pair_chemprop_noclip_all_splits.sh
```

## Conda Envs

- `chemprop`: required for `backbone.kind == chemprop2d` (chemprop 2.x + torch 2.11).
- `mmp-unified`: required for the other 4 backbones (painn3d, attentivefp, gin_vn, graphgps) — torch 2.10 / PyG 2.7 / CUDA 12.8 (cu128, RTX 5090).
- `ensemformer`: where `pytest` lives (9.0.2, torch 2.10+cu128) — `mmp-unified` has no pytest. Run the test suite here.

## Docs Index

### Code
- `docs/code/code-style.md`
- `docs/code/env-setup.md`
- `docs/code/error-handling-exceptions.md`

### Data Analysis
- `docs/data-analysis/csv-prep-pipeline.md`
- `docs/data-analysis/pair-data-summary.md`
- `docs/data-analysis/peptide-pair-graph-summary.md`
- `docs/data-analysis/kelly-summary.md`
- `docs/data-analysis/kelly-name-decoding.md`
- `docs/data-analysis/wang-summary.md`
- `docs/data-analysis/naylor-summary.md`
- `docs/data-analysis/furukawa-summary.md`
- `docs/data-analysis/furukawa-monomer-smiles.md`
- `docs/data-analysis/townsend-summary.md`
- `docs/data-analysis/stereo-flip-pairs.md`
- `docs/data-analysis/kelly-pdb-helm-mismatch.md`
- `docs/data-analysis/duplicated-peptides.md`
- `docs/data-analysis/length6-sources-summary.md`

### Design
- `docs/design/2d-3d-backbone-inventory.md`
- `docs/design/pair-architecture-and-sampling-design.md`
- `docs/design/peptide-pair-distance.md`
- `docs/design/pair-training-signal-and-augmentation.md`
- `docs/design/evaluation-metrics.md`

### Experiment
- `docs/experiment/pampa-clipping-effect-on-pair-graph-training.md`
- `docs/experiment/censored-peptides-hurt-single-inrange-prediction.md`
- `docs/experiment/pair-vs-single-directional-confidence-keep-outrange.md`

### Publication
- `docs/publication-readiness-pair-graph.md`

## Working Constraints
- `references/` is read-only. Inspect it only when explicitly requested; never edit.
- Keep naming aligned with current code (`backbone`, not `*_encoder`).
