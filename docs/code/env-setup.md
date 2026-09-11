# Environment Setup (Conda)

Tested on: RTX 5090, driver 590.48, Ubuntu, miniforge3. CUDA 12.8 comes
with the PyTorch wheels; no system CUDA toolkit is needed.

One conda env, `mmp-unified`, runs everything: training, inference,
performance evaluation, preprocessing, figure scripts and the test suite.
The sweep launchers under `scripts/sweeps/` call its interpreter directly,
`/home/liuw/miniforge3/envs/mmp-unified/bin/python`.

| Package         | Version         | Used by                                    |
| --------------- | --------------- | ------------------------------------------ |
| python          | 3.11            |                                            |
| torch           | 2.10.0+cu128    | every model                                |
| chemprop        | 2.2.3           | `backbone.kind: chemprop2d`                |
| torch_geometric | 2.7.0           | `attentivefp`, `gin_vn`, `graphgps`        |
| ogb             | 1.3.6           | atom/bond featurization for the PyG backbones |
| rdkit           | 2026.03.1       | SMILES parsing, Tanimoto, monomer-table test |
| numpy / pandas  | 2.4 / 3.0       | everywhere                                 |
| scikit-learn, scipy | 1.8 / 1.17  | metrics                                    |
| pyyaml, tqdm, matplotlib |        | configs, progress, figures                 |
| pytest          | 9.1             | `pytest tests/`                            |

---

## Create the env

Recipe reconstructed from the installed package list. Python comes from
conda, everything else from pip. The PyG extension wheels (`pyg_lib`,
`torch_scatter`, ...) are not installed and not needed: the three PyG
backbones run on `torch_geometric` alone.

```bash
# 1. Env with Python 3.11
conda create -n mmp-unified python=3.11 -y
conda activate mmp-unified

# 2. PyTorch with the CUDA 12.8 runtime (RTX 5090 / Blackwell needs torch >= 2.7)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 3. Graph libraries and chemistry
pip install torch_geometric ogb chemprop rdkit

# 4. Scientific stack and tests
pip install pandas scikit-learn scipy pyyaml tqdm matplotlib pytest
```

`chemprop` pins its own torch and lightning versions. Install torch from
the cu128 index first, as above, and check afterwards that
`torch.__version__` still ends in `+cu128`; if pip replaced it with a CPU
build, rerun step 2.

### Verify

```bash
python -c "
import torch, torch_geometric, ogb, chemprop
from rdkit import Chem
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
print('PyG:', torch_geometric.__version__, '| OGB:', ogb.__version__, '| chemprop:', chemprop.__version__)
"
```

Expected on the GPU machine:
```
PyTorch: 2.10.0+cu128 | CUDA available: True
GPU: NVIDIA GeForce RTX 5090
PyG: 2.7.0 | OGB: 1.3.6 | chemprop: 2.2.3
```

Then, from the repo root, the two checks that exercise the code itself:

```bash
# validates config/train.yaml against the schema in src/config_validation.py
python -c "
import sys, yaml; sys.path.insert(0, '.')
from src.config_validation import validate_config
validate_config(yaml.safe_load(open('config/train.yaml')))
print('config/train.yaml validates OK')
"

# full test suite; the slow monomer-table test needs data/CycPeptMPDB-4D_7sources.csv
pytest tests/ -q
```

---

## Retired envs

`chemprop` and `ensemformer` still exist under `~/miniforge3/envs/` from
the earlier two-env setup. Nothing uses them. Do not run analysis in
`ensemformer`: it is on NumPy 1.26 and cannot open pickles written under
NumPy 2, which is every pickle `mmp-unified` writes (see pitfall 5).

---

## Pitfalls

### 1. PyTorch 2.5.1 does not support RTX 5090 (Blackwell / sm_120)

Running an older torch on an RTX 5090 gives
`RuntimeError: CUDA error: no kernel image is available for execution on the device`.

**Fix:** use PyTorch 2.7+ from `--index-url https://download.pytorch.org/whl/cu128`.
On first run PyTorch may JIT-compile PTX for sm_120 (~30 s); it caches the result afterward.

### 2. `conda run pip install ...` uses system pip, not env pip

`conda run` can resolve to the system Python on some distros (PEP 668
externally-managed error).

**Fix:** call the env's pip directly:
```bash
/home/liuw/miniforge3/envs/mmp-unified/bin/pip install ...
```

### 3. No `nvcc` on PATH is not a problem

The pip PyTorch wheels bundle their own CUDA runtime libraries.

### 4. Do not install PyG extension wheels unless a new backbone needs them

`pyg_lib`, `torch_scatter` and friends are compiled per (torch, CUDA)
combination and break with `undefined symbol: ...` when they drift from the
installed torch. The current backbones do not use them.

### 5. Pickles written under NumPy 2 do not open under NumPy 1

Every pickle this env writes, pair graphs, `per_pair_predictions.pkl`,
Tanimoto side tables, carries NumPy 2 object paths. Loading one in a NumPy 1
env fails with `ModuleNotFoundError: No module named 'numpy._core.numeric'`.
The other direction works. Keep everything in `mmp-unified` and the
problem never appears.
