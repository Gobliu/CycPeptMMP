"""Rebuild the seven pair graphs at a distance cutoff other than the default 3.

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

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_REPO_ROOT))

from build_pair_graphs import SPECS, PEPTIDE_CSV  # noqa: E402
from pair_graph_builder import load_source_peptides, write_pair_graph  # noqa: E402


def build_at_cutoff(cutoff: int, peptide_csv: Path, out_dir: Path) -> None:
    """Write every source's graph with ``dis <= cutoff`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in SPECS.items():
        wide = replace(spec, threshold=cutoff)
        peptides, provenance = load_source_peptides(peptide_csv, wide.source_label)
        print(f"{name}: {len(peptides)} peptides, cutoff {cutoff} ...", flush=True)
        write_pair_graph(wide, peptides, provenance, out_dir)


if __name__ == "__main__":
    DISTANCE_CUTOFF = 6
    OUT_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D_dist6")

    build_at_cutoff(DISTANCE_CUTOFF, PEPTIDE_CSV, OUT_DIR)
