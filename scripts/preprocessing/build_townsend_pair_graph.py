"""Build the Townsend peptide-pair graph.

Townsend-specific facts: 14 sequence tokens across alpha-amino acids,
two peptoids and one beta-amino acid; peptides are hexamers ("hex") or
heptamers ("hep"), and the library label is that length. The HELM ring
closure must agree with the length (1:R1-6:R2 or 1:R1-7:R2), which also
guarantees every hex<->hep pair is rejected as a topology mismatch. The
distance rule and the build itself live in
pair_graph_builder.py next to this script.

Output: townsend_pair_graph.pkl + townsend_pair_graph.log under DATA_DIR.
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

# Townsend's 14 distinct sequence tokens (from townsend-summary.md).
MONOMER_TABLE: dict[str, Residue] = {
    # alpha-amino acids
    "L":      Residue("alpha_aa", "isobutyl",      "L", False),
    "dL":     Residue("alpha_aa", "isobutyl",      "D", False),
    "meL":    Residue("alpha_aa", "isobutyl",      "L", True),
    "Me_dL":  Residue("alpha_aa", "isobutyl",      "D", True),
    "A":      Residue("alpha_aa", "methyl",        "L", False),
    "dA":     Residue("alpha_aa", "methyl",        "D", False),
    "meA":    Residue("alpha_aa", "methyl",        "L", True),
    "Me_dA":  Residue("alpha_aa", "methyl",        "D", True),
    "P":      Residue("alpha_aa", "proline_ring",  "L", False),
    "dP":     Residue("alpha_aa", "proline_ring",  "D", False),
    "F":      Residue("alpha_aa", "benzyl",        "L", False),
    # peptoids (N-substituted glycine; achiral Calpha; no separate methyl axis)
    "Bn_Gly": Residue("peptoid",  "benzyl",        None, None),
    "Pr_Gly": Residue("peptoid",  "n_propyl",      None, None),
    # beta-AA (no D/L variant in Townsend data; no methylated variant)
    "bHph":   Residue("beta_aa",  "benzyl",        None, None),
}


def townsend_library(name: str, length: int) -> str:
    """Townsend library is the ring size: 6 -> hex, 7 -> hep."""
    if length == 6:
        return "hex"
    if length == 7:
        return "hep"
    raise ValueError(f"unexpected Townsend length: {length}")


SPEC = PairGraphSpec(
    source_label="2020_Townsend",
    output_name="townsend",
    monomer_table=MONOMER_TABLE,
    peptide_lengths=frozenset({6, 7}),
    library_of=townsend_library,
    helm_by_length={6: "1:R1-6:R2", 7: "1:R1-7:R2"},
    threshold=3,
    tau=0.43,
)


if __name__ == "__main__":
    peptides, provenance = load_split_csv_peptides(PEPTIDE_CSV, SPEC.source_label)
    write_pair_graph(SPEC, peptides, provenance, DATA_DIR)
