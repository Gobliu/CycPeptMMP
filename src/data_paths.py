"""Centralized dataset paths and source constants."""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("ENSEMFORMER_DATA_DIR", "/home/liuw/GitHub/Data/CycPeptMPDB_4D"))
if not DATA_DIR.exists():
    DATA_DIR = _REPO_ROOT / "data"

# 7-source dataset CSV
SPLIT_CSV = DATA_DIR / "CycPeptMPDB-4D_7sources.csv"
if not SPLIT_CSV.exists():
    SPLIT_CSV = DATA_DIR / "CycPeptMPDB-4D_postWuXi.csv"
if not SPLIT_CSV.exists():
    SPLIT_CSV = _REPO_ROOT / "data" / "CycPeptMPDB_Peptide_All.csv"

SOURCE_NAMES = ("kelly", "townsend", "furukawa", "naylor", "wang", "faris", "taechalertpaisarn")


def _get_graph_path(source_name: str, noclip: bool = True) -> str:
    """Resolve graph PKL path supporting standard naming variants."""
    if noclip:
        p = DATA_DIR / f"{source_name}_noclip_pair_graph.pkl"
        if p.exists():
            return str(p)
    p = DATA_DIR / f"{source_name}_pair_graph.pkl"
    return str(p)


NOCLIP_SOURCES = {
    name: {
        "graph_pkl": _get_graph_path(name, noclip=True),
        "pair_dist_cutoff": 3,
    }
    for name in SOURCE_NAMES
}

CLIP_SOURCES = {
    name: {
        "graph_pkl": _get_graph_path(name, noclip=False),
        "pair_dist_cutoff": 3,
    }
    for name in SOURCE_NAMES
}
