# Environment Setup (Conda)

Tested on: RTX 5090, driver 590.48, CUDA 13.1, Ubuntu, miniforge3.

## Step-by-step

```bash
# 1. Create env
conda create -n ensemformer python=3.10 -y
conda activate ensemformer

# 2. PyTorch with CUDA 12.8 (supports RTX 5090 / Blackwell sm_120)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 3. DGL with CUDA support (via conda — pip wheels lack CUDA)
#    The pip wheel from data.dgl.ai silently installs CPU-only builds for
#    newer PyTorch versions.  Use the conda channel instead:
conda install -n ensemformer -c dglteam/label/th24_cu124 dgl -y

# 4. Patch DGL graphbolt (see Pitfalls below)
#    Edit dgl/graphbolt/__init__.py: wrap load_graphbolt() call in try/except

# 6. e3nn (for SE3-Transformer)
pip install e3nn

# 7. RDKit (via conda-forge — most reliable binary)
conda install -n ensemformer -c conda-forge rdkit -y

# 8. Remaining deps
pip install scikit-learn pandas pyyaml tqdm torchmetrics tensorboard
```

## Verify

```bash
python -c "
import warnings; warnings.filterwarnings('ignore')
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
import dgl; print('DGL:', dgl.__version__)
import e3nn; print('e3nn:', e3nn.__version__)
from rdkit import Chem; print('RDKit OK')
import torchmetrics, sklearn, pandas
print('All OK')
"
```

Expected output on a GPU machine:
```
PyTorch: 2.10.0+cu128
CUDA available: True
GPU: NVIDIA GeForce RTX 5090
DGL: 2.4.0
e3nn: 0.6.0
RDKit OK
All OK
```

## Quick smoke test

```bash
cd /path/to/EnsemFormer
python -c "
import sys; sys.path.insert(0, '.')
from src.networks.egnn_backbone import EGNNBackbone
from src.networks.cpmp_backbone import CPMPBackbone
from src.networks.se3t_backbone import SE3TBackbone
print('All 3 backbones imported OK')
"
```

---

## Pitfalls

### 1. PyTorch 2.5.1 does not support RTX 5090 (Blackwell / sm_120)
The project's original target (PyTorch 2.5.1) predates Blackwell support.
Running it on an RTX 5090 gives: `RuntimeError: CUDA error: no kernel image is available for execution on the device`.
**Fix:** use PyTorch 2.7+ with `--index-url https://download.pytorch.org/whl/cu128`.
On first run PyTorch may JIT-compile PTX for sm_120 (~30 s); it caches the result afterward.

### 2. `conda run pip install ...` uses system pip, not env pip
`conda run` can resolve to the system Python on some distros (PEP 668 externally-managed error).
**Fix:** call the env's pip directly:
```bash
/home/liuw/miniforge3/envs/ensemformer/bin/pip install ...
```

### 3. DGL graphbolt C++ library missing for PyTorch 2.3+
DGL 2.1.0 ships precompiled graphbolt `.so` files only for PyTorch 2.0–2.2.
Running with PyTorch 2.3+ gives:
`FileNotFoundError: Cannot find DGL C++ graphbolt library at .../libgraphbolt_pytorch_2.10.0.so`
EnsemFormer's SE3T code doesn't use graphbolt at all, so the fix is to make the loader non-fatal.
**Fix:** edit `<env>/lib/python3.10/site-packages/dgl/graphbolt/__init__.py`, replace the bare `load_graphbolt()` call at the bottom with:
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
Symlinking the 2.2.x `.so` does **not** work — the ABI is incompatible.

### 4. DGL pip wheels install CPU-only builds for newer PyTorch
The pip wheel server (`data.dgl.ai/wheels/cu124/repo.html`) returns empty pages for
newer PyTorch versions, causing pip to fall back to the CPU-only wheel from PyPI.
The SE3-Transformer backbone requires DGL with CUDA support for GPU training.
**Symptom:** `DGLError: Device API cuda is not enabled. Please install the cuda version of dgl.`
**Fix:** install via conda instead of pip:
```bash
conda install -n ensemformer -c dglteam/label/th24_cu124 dgl -y
```
This installs DGL 2.4.0 built against PyTorch 2.4 / CUDA 12.4, which is
forward-compatible with PyTorch 2.10+ and CUDA 12.8 drivers.

### 5. DGL wheel also requires `pydantic` (undeclared)
DGL's `graphbolt/impl/ondisk_metadata.py` imports `pydantic` but it isn't listed as a dependency.
**Fix:** `pip install pydantic` (the conda install handles this automatically).

### 7. No `nvcc` on PATH — not a problem
The system `nvcc` is absent but unneeded. The pip PyTorch wheels bundle their own CUDA runtime libraries.
