#!/bin/bash
# ============================================================
# EnsemFormer conda environment setup for NSCC ASPIRE2A+
# Hardware: DGX H100 (sm_90), Ubuntu 22.04
#
# Run this on the login node (has internet via proxy).
# Usage:  bash scripts/nscc_setup_env.sh
# ============================================================
set -euo pipefail

ENV_NAME="ensemformer"

# --- Proxy (required for internet on NSCC) ---
export http_proxy=http://10.104.4.124:10104
export https_proxy=http://10.104.4.124:10104
export no_proxy=localhost,127.0.0.1,10.104.0.0/21

# --- Ensure conda is activated ---
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

# --- 1. Create env ---
echo ">>> Creating conda env: $ENV_NAME (python 3.10) ..."
conda create -n "$ENV_NAME" python=3.10 -y

conda activate "$ENV_NAME"

# --- 2. PyTorch with CUDA 12.4 (H100 / sm_90) ---
echo ">>> Installing PyTorch (cu124) ..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# --- 3. DGL with CUDA (conda — pip wheels lack CUDA) ---
echo ">>> Installing DGL (conda, CUDA 12.4) ..."
conda install -n "$ENV_NAME" -c dglteam/label/th24_cu124 dgl -y

# --- 4. e3nn (SE3-Transformer dependency) ---
echo ">>> Installing e3nn ..."
pip install e3nn

# --- 5. RDKit ---
echo ">>> Installing RDKit ..."
conda install -n "$ENV_NAME" -c conda-forge rdkit -y

# --- 6. Remaining deps ---
echo ">>> Installing remaining packages ..."
pip install scikit-learn pandas pyyaml tqdm torchmetrics tensorboard numpy

# --- 7. Patch DGL graphbolt (non-fatal import) ---
echo ">>> Patching DGL graphbolt __init__.py ..."
GB_INIT="$(python -c 'import dgl; from pathlib import Path; print(Path(dgl.__file__).parent / "graphbolt" / "__init__.py")')"
if grep -q "^load_graphbolt()" "$GB_INIT" 2>/dev/null; then
    sed -i 's/^load_graphbolt()$/try:\n    load_graphbolt()\nexcept (FileNotFoundError, ImportError):\n    import warnings\n    warnings.warn(\n        "DGL graphbolt C++ library not found for this PyTorch version. "\n        "Graphbolt features are disabled. Core DGL graph operations still work.",\n        UserWarning,\n    )/' "$GB_INIT"
    echo "    Patched: $GB_INIT"
else
    echo "    Already patched or pattern not found, skipping."
fi

# --- 8. Verify ---
echo ""
echo ">>> Verifying installation ..."
python -c "
import warnings; warnings.filterwarnings('ignore')
import torch
print(f'PyTorch:        {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU:            {torch.cuda.get_device_name(0)}')
import dgl;          print(f'DGL:            {dgl.__version__}')
import e3nn;         print(f'e3nn:           {e3nn.__version__}')
from rdkit import Chem; print('RDKit:          OK')
import torchmetrics, sklearn, pandas, numpy, tqdm
print('All deps:       OK')
"

echo ""
echo ">>> Done. Activate with:  conda activate $ENV_NAME"
