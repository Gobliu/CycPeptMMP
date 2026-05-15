# EnsemFormer — Claude Code Project Context

IMPORTANT: Where to save what:
- **Experiment conclusions, sweep results, reference docs** -> `docs/` (not auto-memory, not here)
- **Project notes, design decisions, working constraints** -> this file (`CLAUDE.md` at repo root)
- **Auto-memory (`~/.claude/.../memory/`)** -> only user preferences, env setup, feedback. Never experiment results.

**Terminology:** `sp` = single-peptide model (one peptide -> predicts scalar `y`); `mmp` = matched-molecular-pair model (two peptides -> predicts `Delta_y`). The prefix lives in script names (`main_train_sp.py` / `main_train_mmp.py`, `main_infer_sp.py` / `main_infer_mmp.py`). Both modes share **one** `config/train.yaml`; the mode is selected by which script you invoke, not by a YAML field.

## Project Snapshot

EnsemFormer trains peptide membrane-permeability models on multi-source CycPeptMPDB-4D data (Kelly + Townsend + Furukawa + Naylor + Wang, ~5142 peptides). Two modes:

- **SP**: backbone -> per-peptide feature -> `ScalarHead` -> predicted `y` (PAMPA_norm).
- **MMP**: backbone runs on both peptides -> `PairHead(f_A, f_B)` -> predicted `Delta_y`. Swap-augmented at train time.

Both modes share a backbone registry (5 options: `chemprop2d`, `painn3d`, `attentivefp`, `gin_vn`, `graphgps`). Heads have identical structure (3-linear MLP with `h = 2 * in_dim`); only the input width differs (single feature vs concat). Loss is MSE (regression-only).

Pipeline:
```
config/train.yaml -> main_train_{mmp,sp}.py -> best_epoch_ckpt.pth
                  -> main_infer_{mmp,sp}.py -> per_(pair|peptide)_predictions.{pkl,csv}
                  -> notebook + src/performance_metrics.py -> MAE / Spearman / PR-AUC
```

## Code Style

- **No default arguments.** Required inputs must be explicitly provided — never hidden behind defaults. A reader (or a log) should be able to tell exactly what was used without reading the source.
- **Fast-fail error handling.** Raise an error and stop. No silent `try/except`, bare `except`, `warnings.filterwarnings("ignore")`, or any mechanism that hides errors. Approved exceptions live in `docs/code/error-handling-exceptions.md`.

## Design Decisions

- **YAML-only config.** All training configuration lives in `config/train.yaml`, passed via `--config`. No CLI overrides on the train script — the YAML is the single source of truth. A copy is saved into the run directory alongside logs/checkpoints.
- **One config, mode = script choice.** Both MMP and SP train scripts accept the same `train.yaml`. Switching modes = different script invocation, not a YAML edit.
- **SP peptide pool follows the pair graphs.** At SP training time, the loader filters the CSV to peptides that appear in at least one edge of `data.sources.*.graph_pkl` (union). Toggling clip vs noclip paths in YAML therefore controls the SP training pool consistently with MMP.
- **Regression-only.** No classification mode. Loss = swap-augmented MSE on `Delta_y` (MMP) or plain MSE on `y` (SP).
- **Head widths are derived, not configured.** Both `PairHead` and `ScalarHead` compute `h = 2 * in_dim` internally. `head.hidden_dim` is not a YAML knob.
- **Sweep configs are auto-generated.** `scripts/patch_yaml.py` materializes a per-run YAML from `train.yaml` via `--set key.path=value` overrides + an optional `--clip` flag. The patched config goes to the run dir and the train script saves a copy as the canonical record.

## Source-of-Truth Files

Training entrypoints:
- `scripts/main_train_mmp.py`: MMP train loop + per-backbone backend dispatch.
- `scripts/main_train_sp.py`: SP train loop + per-backbone backend dispatch.

Inference entrypoints:
- `scripts/main_infer_mmp.py`: load checkpoint, write `per_pair_predictions.pkl`
  (`regime, source, dis, id_i, id_j, delta_y_pred, delta_y_true, zone, type`).
- `scripts/main_infer_sp.py`: load checkpoint, write `per_peptide_predictions.csv`
  (`CycPeptMPDB_ID, SMILES, role, true, pred`).

Preprocessing:
- `scripts/preprocess_trajectories.py`: build the painn3d 72-d cache from trajectory PDBs.
- `scripts/data_analysis/build_*_pair_graph.py`: per-source pair-graph builders.
- `scripts/data_analysis/build_noclip_pair_graphs.py`: noclip pair-graph builders.

Models:
- `src/networks/backbones.py`: 5 backbone classes + `build_backbone()` factory (shared by SP and MMP).
- `src/networks/painn_backbone.py`: raw PaiNN module.
- `src/mmp_model.py`: `PairHead` + `MMPModel`.
- `src/sp_model.py`: `ScalarHead` + `SPModel`.

Data:
- `src/chemprop_loader.py` / `src/pyg_loader.py` / `src/three_d_loader.py`: per-modality loaders (chemprop BMG / PyG Batch / 3D dict). All accept an optional `allowed_pids` set to filter peptides.
- `src/mmp_edge_sampler.py`: pair-graph loader (`load_edge_pools`, `load_pair_graph_pids`) and node-uniform edge sampler.

Validation + analysis:
- `src/config_validation.py`: single `validate_config()` for both modes.
- `src/performance_metrics.py`: MAE / Spearman / PR-AUC + `y_to_delta_y` / `delta_y_to_y` reconstruction helpers. Imported from notebooks.

Sweep tooling:
- `scripts/patch_yaml.py`: apply `--set` overrides + `--clip` flag, write the patched config to a per-run path.
- `scripts/train_mmp_chemprop_noclip_all_splits.sh`: example sweep template. Copy and edit the 4 knobs at the top (`MODE`, `BACKBONE`, `CLIP`, `RUN_NAME`) for new combos.

Configs:
- `config/train.yaml`: unified MMP/SP template (5 backbones switchable via `backbone.kind`).
- `config/preprocess_chemprop72d.yaml`: painn3d cache-build config (separate schema, used only by `preprocess_trajectories.py`).

## Data & Runtime Rules

- Painn3d backbone requires `paths.cache_pt` (a `.pt` cache built by `preprocess_trajectories.py`); other backbones ignore it.
- Pair graphs filter edges to `dis <= pair_dist_cutoff` at loader init.
- `data.sources` paths are the clip/noclip lever. Default `train.yaml` uses `_noclip_pair_graph.pkl` for all sources; `patch_yaml.py --clip` swaps to non-noclip variants.
- SP filtering: SP training uses `load_pair_graph_pids(data.sources)` to compute the allowed peptide set. Peptides in the CSV but absent from every pair-graph edge are dropped from SP training (so SP and MMP share the same peptide universe).
- Test held-out evaluation runs offline from saved predictions; in-training eval reports only `R{2,3}_val/MAE` for early stopping.

## Training / Inference Commands

```bash
# Single training run
python scripts/main_train_mmp.py --config config/train.yaml
python scripts/main_train_sp.py  --config config/train.yaml

# Inference on a trained sweep
python scripts/main_infer_mmp.py --baseline-dir experiments/<run_name>
python scripts/main_infer_sp.py  --baseline-dir experiments/<run_name>

# 10-split sweep (edit MODE / BACKBONE / CLIP / RUN_NAME at the top of the script)
bash scripts/train_mmp_chemprop_noclip_all_splits.sh
```

## Conda Envs

- `chemprop`: required for `backbone.kind == chemprop2d` (chemprop 2.x + torch 2.11).
- `ensemformer`: required for the other 4 backbones (painn3d, attentivefp, gin_vn, graphgps) — DGL 2.4 / CUDA 12.4. `pytest` lives here.

## Docs Index

### Code
- `docs/code/code-style.md`
- `docs/code/env-setup.md`
- `docs/code/error-handling-exceptions.md`

### Data Analysis
- `docs/data-analysis/csv-prep-pipeline.md`
- `docs/data-analysis/matched-molecular-pair-data-summary.md`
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
- `docs/design/mmp-architecture-and-sampling-design.md`
- `docs/design/peptide-pair-distance.md`
- `docs/design/mmp-pair-training-signal-and-augmentation.md`
- `docs/design/cross-source-bias-cancellation-plan.md`
- `docs/design/evaluation-metrics.md`

### Experiment
- `docs/experiment/mmp-graph-vs-chemprop-multisource-training-kelly-eval-10splits.md`
- `docs/experiment/mmp-graph-chemprop2d-multisource-sampler-cutoff-10splits.md`
- `docs/experiment/pg-vs-cp-small-target-naylor-tec-wang-bockus-10folds.md`
- `docs/experiment/pampa-clipping-effect-on-pair-graph-training.md`

### Publication
- `docs/publication-readiness-pair-graph.md`

## Working Constraints
- `references/` is read-only. Inspect it only when explicitly requested; never edit.
- Keep naming aligned with current code (`backbone`, not `*_encoder`).
