"""Centralized dataset paths and source constants."""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("ENSEMFORMER_DATA_DIR", "/home/liuw/GitHub/Data/CycPeptMPDB_4D"))
if not DATA_DIR.exists():
    DATA_DIR = _REPO_ROOT / "data"

# Canonical seven-source peptide table, tracked in the repo.
SPLIT_CSV = _REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv"

SOURCE_NAMES = ("kelly", "townsend", "furukawa", "naylor", "wang", "faris", "taechalertpaisarn")

# The per-source pair graphs written by scripts/preprocessing/build_<source>_pair_graph.py.
# Censored peptides are kept at the clamp value, so their edges are present.
PAIR_GRAPH_SOURCES = {
    name: {
        "graph_pkl": str(DATA_DIR / f"{name}_pair_graph.pkl"),
        "pair_dist_cutoff": 3,
    }
    for name in SOURCE_NAMES
}
