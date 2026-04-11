# Running EnsemFormer (GemNet + Transformer) on NSCC

## Overview

EnsemFormer trains a CycloFormer model for cyclic peptide membrane permeability
regression from multi-conformer 3D molecular inputs. The GemNet-T backbone uses
triplet (angle-based) message passing with `radius_graph` edge construction,
followed by a conformer-level Transformer in ensemble mode.

**Resource profile (measured on RTX 5090, batch_size=4, 50 conformers):**

| Metric              | Value   |
|----------------------|---------|
| Peak GPU allocated   | ~21 GB  |
| GPU reserved (CUDA)  | ~31 GB  |
| Peak RAM             | ~38 GB  |
| Time per epoch       | ~4–5 min |

A GPU with **≥32 GB VRAM** is recommended (e.g. V100-32GB, A100-40GB/80GB).
The cache file is **21 GB**, so the node needs **≥64 GB system RAM**.

---

## 1. Data to Transfer

Upload these to NSCC (e.g. under `$HOME/EnsemFormer/`):

| Item | Size | Description |
|------|------|-------------|
| Full repo (`EnsemFormer/`) | ~few MB | Code, configs, scripts |
| `data/CycPeptMPDB-4D.csv` | small | 5160 peptides, split columns, targets |
| `data/CycPeptMPDB-4D_hexane+water_noH_aux.pt` | 21 GB | Pre-built conformer cache with auxiliary targets |
| Raw trajectory dir (`CycPeptMPDB_4D/`) | 11 GB | Only needed if you want to rebuild the cache; **not required** if you transfer the `.pt` cache |

Use `rsync` or `scp` to transfer:

```bash
# From local machine
rsync -avP --exclude='experiments/' --exclude='logs/' --exclude='references/' \
    ~/GitHub/EnsemFormer/ <user>@aspire.nscc.sg:~/EnsemFormer/

# Transfer the cache file separately (large)
rsync -avP ~/GitHub/EnsemFormer/data/CycPeptMPDB-4D_hexane+water_noH_aux.pt \
    <user>@aspire.nscc.sg:~/EnsemFormer/data/
```

---

## 2. Environment Setup on NSCC

### 2a. Load NSCC modules

NSCC uses a module system. Load CUDA and conda/miniforge before creating the env:

```bash
module load cuda/12.4       # or closest available (12.1+)
module load miniforge/24.7   # or miniconda/anaconda if miniforge unavailable
# Check what's available:  module avail cuda  /  module avail conda
```

### 2b. Create the conda environment

```bash
conda create -n ensemformer python=3.10 -y
conda activate ensemformer
```

### 2c. Install PyTorch (CUDA 12.4)

Use CUDA 12.4 wheels to match NSCC's CUDA drivers (adjust if NSCC offers a
different CUDA version):

```bash
pip install torch==2.4.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

> **Why 2.4.1 and not 2.10?** PyTorch 2.10 + cu128 targets Blackwell (sm_120)
> which the RTX 5090 needs. NSCC GPUs (V100/A100) use older architectures
> (sm_70/sm_80) that are well-supported by PyTorch 2.4.x. Adjust the version to
> whatever NSCC's GPU architecture requires.

### 2d. Install PyG and sparse/scatter extensions

These must match the exact PyTorch + CUDA version. Use the PyG wheel index:

```bash
pip install torch-scatter torch-sparse torch-cluster \
    -f https://data.pyg.org/whl/torch-2.4.1+cu124.html
pip install torch-geometric==2.7.0
```

> **Critical for GemNet.** GemNet uses `torch_sparse.SparseTensor`,
> `torch_scatter.segment_coo`, `torch_scatter.segment_csr`, and
> `torch_geometric.nn.radius_graph`. If any of these fail to import, the model
> will not run.

### 2e. Install DGL (CUDA build via conda)

```bash
conda install -c dglteam/label/th24_cu124 dgl -y
```

> pip wheels silently install CPU-only DGL for newer PyTorch. Always use conda.

### 2f. Patch DGL graphbolt (if needed)

DGL's graphbolt C++ library may not match the PyTorch version. EnsemFormer does
not use graphbolt, so make the import non-fatal:

Find and edit `<conda_env>/lib/python3.10/site-packages/dgl/graphbolt/__init__.py`.
Replace the bare `load_graphbolt()` call at the bottom with:

```python
try:
    load_graphbolt()
except (FileNotFoundError, ImportError):
    import warnings
    warnings.warn(
        "DGL graphbolt C++ library not found for this PyTorch version. "
        "Graphbolt features are disabled. Core DGL graph operations still work.",
        UserWarning,
    )
```

### 2g. Install remaining dependencies

```bash
# e3nn (used by SE3-Transformer backbone; installed for completeness)
pip install e3nn

# RDKit (conda-forge is the most reliable source)
conda install -c conda-forge rdkit -y

# Other Python deps
pip install scikit-learn pandas pyyaml tqdm torchmetrics tensorboard psutil pydantic
```

### 2h. Verify the installation

```bash
python -c "
import warnings; warnings.filterwarnings('ignore')
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
import dgl; print('DGL:', dgl.__version__)
from torch_sparse import SparseTensor; print('torch_sparse: SparseTensor OK')
from torch_scatter import scatter, segment_coo, segment_csr; print('torch_scatter: OK')
from torch_geometric.nn import radius_graph; print('PyG radius_graph: OK')
import e3nn; print('e3nn:', e3nn.__version__)
from rdkit import Chem; print('RDKit: OK')
print('All OK')
"
```

---

## 3. Config Adjustments

Copy and edit the config for NSCC paths:

```bash
cp config/gemnet_ensemble_split0.yaml config/gemnet_ensemble_nscc.yaml
```

Edit `config/gemnet_ensemble_nscc.yaml`:

```yaml
paths:
  csv_path: data/CycPeptMPDB-4D.csv
  traj_dir: null                     # not needed when using pre-built cache
  log_dir: experiments/
  load_checkpoint: null
  cache_file: data/CycPeptMPDB-4D_hexane+water_noH_aux.pt

training:
  epochs: 1000                       # change from 2 (test) to production
  version: gemnet_ensemble_nscc      # descriptive run name
```

All other settings (GNN, transformer, auxiliary, etc.) can stay as-is.
Refer to `config/gemnet_ensemble_split0.yaml` for the full parameter list.

---

## 4. PBS Job Script

NSCC uses PBS Pro. Create a job script `run_gemnet.pbs`:

```bash
#!/bin/bash
#PBS -N gemnet_ensemble
#PBS -q gpu
#PBS -l select=1:ncpus=8:mem=64gb:ngpus=1
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o gemnet_ensemble.log

# Load modules
module load cuda/12.4
module load miniforge/24.7

# Activate env
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ensemformer

# Go to project directory
cd $HOME/EnsemFormer

# Run training
python scripts/main_train.py --config config/gemnet_ensemble_nscc.yaml
```

Submit:

```bash
qsub run_gemnet.pbs
```

Monitor:

```bash
qstat -u $USER          # job status
cat gemnet_ensemble.log  # stdout/stderr
```

---

## 5. Key GemNet Settings Reference

These are the settings in the config under `gnn.gemnet`:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `emb_size_atom` | 128 | Atom embedding dim = transformer `d_model` |
| `emb_size_edge` | 128 | Edge embedding dim |
| `emb_size_trip` | 64 | Triplet interaction dim |
| `emb_size_bil_trip` | 64 | Bilinear triplet dim |
| `emb_size_rbf` | 16 | Radial basis function projection dim |
| `emb_size_cbf` | 16 | Circular basis function projection dim |
| `num_spherical` | 7 | Spherical harmonics order |
| `num_radial` | 6 | Radial basis functions |
| `num_blocks` | 4 | Interaction blocks |
| `num_before_skip` | 1 | Layers before skip connection |
| `num_after_skip` | 1 | Layers after skip connection |
| `num_concat` | 1 | Concatenation layers |
| `num_atom` | 2 | Atom update layers |
| `cutoff` | 5.0 | Radius cutoff (Angstrom) for edge construction |
| `max_neighbors` | 50 | Max edges per atom in radius_graph |

Conformer Transformer: `d_model=128, n_heads=4, n_layers=2, pooling=cls`.

---

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `No kernel image available` | PyTorch CUDA arch mismatch | Match `--index-url` to NSCC GPU arch |
| `DGLError: Device API cuda is not enabled` | CPU-only DGL from pip | Use conda install (step 2e) |
| `FileNotFoundError: libgraphbolt_pytorch_*` | Graphbolt version mismatch | Apply the patch in step 2f |
| OOM on GPU | batch_size too large for VRAM | Keep batch_size=4 for 32GB; try 8 on A100-80GB |
| OOM on CPU/RAM | Cache file loading | Request ≥64 GB RAM in PBS |
| `ModuleNotFoundError: torch_sparse` | Missing or version-mismatched | Reinstall with correct PyG wheel index (step 2d) |
