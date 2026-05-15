# EnsemFormer

**EnsemFormer** is a framework for molecular property prediction using ensembles of 3D conformers. The core idea is to treat a set of 3D structures (e.g. from an MD trajectory or conformational search) as a sequence of tokens, processed by a Transformer encoder to produce a single molecular-level representation.

## Current Model: CycloFormer

The first instantiation of EnsemFormer is **CycloFormer**, targeting **cyclic peptide membrane permeability** prediction (regression).

### Architecture

```
Conformer 1 ──┐
Conformer 2 ──┤  [3D GNN backbone]  ->  conformer embeddings (tokens)
   ...        │                               ↓
Conformer N ──┘                    [Transformer encoder]
                                    (conformers as tokens)
                                              ↓
                                   [Readout: CLS or mean pool]
                                              ↓
                                         [MLP head]
                                              ↓
                                    Permeability value (regression)
```

- **3D GNN backbone**: Swappable per-conformer GNN (EGNN, SE(3)-Transformer, CPMP)
- **Conformer aggregation**: Transformer encoder over conformer embeddings
- **Task**: Regression (continuous permeability value, e.g. PAMPA)
- **Input**: Ensemble of 3D conformers per cyclic peptide

## Data Preprocessing

Parsing 5000+ trajectory PDB files is slow (~10–20 min for all envs). Run `preprocess_trajectories.py` once to cache the featurized molecules to disk, then all subsequent training runs load from cache instantly.

### Step 1 — preprocess trajectories (run once)

```bash
# Single env (default from config)
python scripts/preprocess_trajectories.py

# Multiple envs in one cache
python scripts/preprocess_trajectories.py --env water hexane
```

Each run produces **two** cache files — one with hydrogens removed, one with hydrogens kept:

```
data/cache_traj_water+hexane_noH.pt
data/cache_traj_water+hexane_withH.pt
```

All trajectory frames are stored per molecule, grouped by environment. `n_conformers`, `env`, and `rep_frame_only` are applied at training time.

### Step 2 — point the config to the cache

In `config/default.yaml`:

```yaml
paths:
  cache_file: data/cache_traj_water+hexane_noH.pt   # or _withH.pt
```

`cache_file` is **required** — training will not start without it.

> **Note**: regenerate the cache only if you add new envs or change `remove_h`.
> `n_conformers`, `env`, and `rep_frame_only` do **not** require a new cache.

---

## Training

### Basic usage

```bash
python scripts/main_train.py --config config/default.yaml
python scripts/main_train.py --config config/my.yaml  # custom config file
```

`--config` is required. Training is YAML-driven; edit a config file instead of
passing per-field CLI overrides.

### Common config-driven changes

```bash
cp config/default.yaml config/cpmp.yaml
# edit config/cpmp.yaml:
#   gnn.type: cpmp
#   gnn.mode: ensemble
#   training.epochs: 100
#   training.learning_rate: 5e-4
#   data.batch_size: 16
python scripts/main_train.py --config config/cpmp.yaml
```

### Ensemble vs. standalone mode

| Mode | Description |
|------|-------------|
| `ensemble` (default) | Conformer embeddings passed through a Transformer encoder; CLS or mean-pool readout |
| `standalone` | Conformer embeddings directly pooled; Transformer skipped |

`standalone` mode is equivalent to setting `rep_frame_only: true` (single representative frame) but works with any number of conformers.

Set `gnn.mode` in YAML to switch between the two modes.

### Data selection changes

```bash
cp config/default.yaml config/water_only.yaml
# edit config/water_only.yaml:
#   data.env: [water]
#   data.n_conformers: 20
#   data.rep_frame_only: false
#   data.seed: 0
python scripts/main_train.py --config config/water_only.yaml
```

### Multi-GPU (DDP)

```bash
torchrun --nproc_per_node=2 scripts/main_train.py --config config/default.yaml
```

Logs and checkpoints are written to `experiments/<gnn_type>/run_<version>/`.

---

## Vision

EnsemFormer is designed to be domain-agnostic. While CycloFormer targets cyclic peptides, the framework can be extended to other molecular property prediction tasks where conformational diversity is important.
