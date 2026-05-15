# Environment Setup (Conda)

Tested on: RTX 5090, driver 590.48, CUDA 12.8 host, Ubuntu, miniforge3.

EnsemFormer needs **two conda envs**, picked at runtime by which
backbone you train:

| Env            | Used by `backbone.kind` ==                  | Reason                               |
| -------------- | ------------------------------------------- | ------------------------------------ |
| `chemprop`     | `chemprop2d`                                | chemprop 2.x (+ its torch)           |
| `ensemformer`  | `painn3d`, `attentivefp`, `gin_vn`, `graphgps` | torch + torch_geometric + ogb     |

`ensemformer` is also the env used for analysis (notebooks, pytest).

---

## `ensemformer` env

```bash
# 1. Create env
conda create -n ensemformer python=3.10 -y
conda activate ensemformer

# 2. PyTorch with CUDA 12.8 (supports RTX 5090 / Blackwell sm_120)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 3. PyG + extensions (matches the torch + cuda from step 2)
pip install torch_geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-2.10.0+cu128.html

# 4. OGB (for attentivefp / gin_vn / graphgps featurization)
pip install ogb

# 5. RDKit (via conda-forge — most reliable binary)
conda install -n ensemformer -c conda-forge rdkit -y

# 6. Scientific + test deps
pip install scikit-learn scipy pandas pyyaml tqdm pytest
```

### Verify

```bash
python -c "
import warnings; warnings.filterwarnings('ignore')
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
import torch_geometric; print('PyG:', torch_geometric.__version__)
import ogb; print('OGB:', ogb.__version__)
from rdkit import Chem; print('RDKit OK')
import sklearn, scipy, pandas
print('All OK')
"
```

Expected output on a GPU machine:
```
PyTorch: 2.10.0+cu128
CUDA available: True
GPU: NVIDIA GeForce RTX 5090
PyG: 2.x
OGB: 1.x
RDKit OK
All OK
```

---

## `chemprop` env

Required only when training/inferring with `backbone.kind: chemprop2d`.
chemprop pins its own torch version, so it gets its own env.

```bash
conda create -n chemprop python=3.11 -y
conda activate chemprop
pip install chemprop                     # pulls torch + RDKit transitively
pip install scikit-learn scipy pandas pyyaml tqdm
```

### Verify

```bash
python -c "
import torch; print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
import chemprop; print('chemprop:', chemprop.__version__)
from rdkit import Chem; print('RDKit OK')
"
```

---

## Quick smoke test (either env)

The validator + backbone-registry imports don't pull heavy backbone
deps, so they work in either env:

```bash
cd /path/to/EnsemFormer
python -c "
import sys; sys.path.insert(0, '.')
from src.networks.backbones import _BACKBONE_REGISTRY
import yaml
from src.config_validation import validate_config
validate_config(yaml.safe_load(open('config/train.yaml')))
print('backbone registry:', sorted(_BACKBONE_REGISTRY))
print('config/train.yaml validates OK')
"
```

To exercise a specific backbone, run in the matching env:

```bash
# chemprop2d
conda activate chemprop
python -c "from src.networks.backbones import _ChempropBackbone; print('chemprop OK')"

# painn3d / attentivefp / gin_vn / graphgps
conda activate ensemformer
python -c "from src.networks.backbones import _PaiNN3DBackbone, _AttentiveFPBackbone, _GINVNBackbone, _GraphGPSBackbone; print('all 4 OK')"
```

---

## Pitfalls

### 1. PyTorch 2.5.1 does not support RTX 5090 (Blackwell / sm_120)

The project's original target (PyTorch 2.5.1) predates Blackwell support.
Running it on an RTX 5090 gives:
`RuntimeError: CUDA error: no kernel image is available for execution on the device`.

**Fix:** use PyTorch 2.7+ with `--index-url https://download.pytorch.org/whl/cu128`.
On first run PyTorch may JIT-compile PTX for sm_120 (~30 s); it caches the result afterward.

### 2. `conda run pip install ...` uses system pip, not env pip

`conda run` can resolve to the system Python on some distros (PEP 668
externally-managed error).

**Fix:** call the env's pip directly:
```bash
/home/liuw/miniforge3/envs/ensemformer/bin/pip install ...
```

### 3. No `nvcc` on PATH — not a problem

The system `nvcc` is absent but unneeded. The pip PyTorch and PyG wheels bundle
their own CUDA runtime libraries.

### 4. PyG extension wheels must match torch + CUDA exactly

`pyg_lib`, `torch_scatter`, etc. are compiled per (torch_version, cuda_version)
combo. Using the wrong wheel produces:
`undefined symbol: _ZN3c10...` or `module compiled with CUDA X.Y but ...`.

**Fix:** install from the matching index URL — see step 3 above. Update the
URL to match your installed torch version (`torch-X.Y.Z+cuXY`).
