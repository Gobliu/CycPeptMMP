"""Rebuild pair graphs at a distance cutoff other than the default 3.

``build_pair_graphs.py`` fixes ``THRESHOLD = 3`` for every source, which is the
cutoff the trained models use. This driver reuses that file's specs and monomer
tables unchanged, swaps in a different cutoff, and writes to its own directory
so the d <= 3 graphs stay where they are.

The distance itself does not depend on the cutoff: the builder scores every
pair and the cutoff only decides which scores become edges. A wider cutoff
therefore costs no extra compute, only a larger output file.
"""

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_REPO_ROOT))

from build_pair_graphs import SPECS, PEPTIDE_CSV  # noqa: E402
from pair_graph_builder import load_source_peptides, write_pair_graph  # noqa: E402


def build_at_cutoff(
    cutoff: int,
    sources: tuple[str, ...],
    peptide_csv: Path,
    out_dir: Path,
) -> None:
    """Write each named source's graph with ``dis <= cutoff`` into ``out_dir``."""
    unknown = [s for s in sources if s not in SPECS]
    if unknown:
        raise KeyError(f"no spec for source(s) {unknown}; known: {sorted(SPECS)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in sources:
        wide = replace(SPECS[name], threshold=cutoff)
        peptides, provenance = load_source_peptides(peptide_csv, wide.source_label)
        print(f"{name}: {len(peptides)} peptides, cutoff {cutoff} ...", flush=True)
        write_pair_graph(wide, peptides, provenance, out_dir)
        print(f"{name}: edge/node ratio "
              f"{_edge_node_ratio(out_dir, name, len(peptides)):.2f}", flush=True)


def _edge_node_ratio(out_dir: Path, name: str, n_peptides: int) -> float:
    """Edges per peptide in the graph just written for ``name``."""
    edges = pd.read_pickle(out_dir / f"{name}_pair_graph.pkl")
    return len(edges) / n_peptides


if __name__ == "__main__":
    DISTANCE_CUTOFF = 5
    SOURCES = ("wang",)
    OUT_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D_dist5")

    build_at_cutoff(DISTANCE_CUTOFF, SOURCES, PEPTIDE_CSV, OUT_DIR)
