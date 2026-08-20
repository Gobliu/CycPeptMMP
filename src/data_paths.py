"""Centralized dataset paths and source constants."""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("ENSEMFORMER_DATA_DIR", "/home/liuw/GitHub/Data/CycPeptMPDB_4D"))
if not DATA_DIR.exists():
    DATA_DIR = _REPO_ROOT / "data"

SPLIT_CSV = DATA_DIR / "CycPeptMPDB-4D_postWuXi.csv"
if not SPLIT_CSV.exists():
    # Fallback to in-repo CSV if external path is absent
    SPLIT_CSV = _REPO_ROOT / "data" / "CycPeptMPDB_Peptide_All.csv"

SOURCE_NAMES = ("kelly", "townsend", "furukawa", "naylor", "wang")

NOCLIP_SOURCES = {
    name: {
        "graph_pkl": str(DATA_DIR / f"{name}_noclip_pair_graph.pkl"),
        "pair_dist_cutoff": 3,
    }
    for name in SOURCE_NAMES
}

CLIP_SOURCES = {
    name: {
        "graph_pkl": str(DATA_DIR / f"{name}_pair_graph.pkl"),
        "pair_dist_cutoff": 3,
    }
    for name in SOURCE_NAMES
}
