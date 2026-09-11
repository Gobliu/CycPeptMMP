"""Build the Kelly peptide-pair graph.

Kelly-specific facts: 12 sequence tokens (an N-acetyl cap plus 11
amino-acid forms), every peptide is length 10 (cap + 9 residues). The distance rule and
the build itself live in pair_graph_builder.py next to this script.

Output: kelly_pair_graph.pkl + kelly_pair_graph.log under DATA_DIR.
"""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pair_graph_builder import (  # noqa: E402
    PairGraphSpec,
    Residue,
    load_split_csv_peptides,
    write_pair_graph,
)

DATA_DIR    = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
PEPTIDE_CSV = _REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv"

# Kelly's 12 distinct sequence tokens (ac- + 11 amino-acid forms).
MONOMER_TABLE: dict[str, Residue] = {
    # Capping group at sequence position 0 (always present, never varies)
    "ac-":   Residue("capping",  "n_acetyl",       None, None),
    # alpha-amino acids (chiral Calpha)
    "T":     Residue("alpha_aa", "1_hydroxyethyl", "L", False),  # Thr
    "P":     Residue("alpha_aa", "proline_ring",   "L", False),
    "dP":    Residue("alpha_aa", "proline_ring",   "D", False),
    "L":     Residue("alpha_aa", "isobutyl",       "L", False),
    "dL":    Residue("alpha_aa", "isobutyl",       "D", False),
    "meL":   Residue("alpha_aa", "isobutyl",       "L", True),
    "Me_dL": Residue("alpha_aa", "isobutyl",       "D", True),
    "A":     Residue("alpha_aa", "methyl",         "L", False),
    "dA":    Residue("alpha_aa", "methyl",         "D", False),
    "meA":   Residue("alpha_aa", "methyl",         "L", True),
    "Me_dA": Residue("alpha_aa", "methyl",         "D", True),
}


SPEC = PairGraphSpec(
    source_label="2021_Kelly",
    output_name="kelly",
    monomer_table=MONOMER_TABLE,
    peptide_lengths=frozenset({10}),
    helm_by_length=None,
    threshold=3,
)


if __name__ == "__main__":
    peptides, provenance = load_split_csv_peptides(PEPTIDE_CSV, SPEC.source_label)
    write_pair_graph(SPEC, peptides, provenance, DATA_DIR)
