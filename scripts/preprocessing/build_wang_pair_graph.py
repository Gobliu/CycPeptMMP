"""Build the Wang peptide-pair graph.

Wang-specific facts: 29 sequence tokens, all 62 peptides are hexamers
(HELM 1:R1-6:R2), and there is a single library, labelled "Wang". The
distance rule and the build itself live in
pair_graph_builder.py next to this script.

Output: wang_pair_graph.pkl + wang_pair_graph.log under DATA_DIR.
"""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pair_graph_builder import (  # noqa: E402
    PairGraphSpec,
    Residue,
    constant_library,
    load_split_csv_peptides,
    write_pair_graph,
)

DATA_DIR    = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
PEPTIDE_CSV = _REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv"

# Wang's 29 distinct sequence tokens.
# Sar = sarcosine = N-methyl-glycine = peptoid with methyl on N.
# Ala(indol-2-yl) = alpha-AA with 2-indolylmethyl side chain.
MONOMER_TABLE: dict[str, Residue] = {
    # alpha-AA
    "A":      Residue("alpha_aa", "methyl",            "L", False),
    "dA":     Residue("alpha_aa", "methyl",            "D", False),
    "meA":    Residue("alpha_aa", "methyl",            "L", True),
    "Me_dA":  Residue("alpha_aa", "methyl",            "D", True),
    "L":      Residue("alpha_aa", "isobutyl",          "L", False),
    "dL":     Residue("alpha_aa", "isobutyl",          "D", False),
    "meL":    Residue("alpha_aa", "isobutyl",          "L", True),
    "Me_dL":  Residue("alpha_aa", "isobutyl",          "D", True),
    "F":      Residue("alpha_aa", "benzyl",            "L", False),
    "dF":     Residue("alpha_aa", "benzyl",            "D", False),
    "meF":    Residue("alpha_aa", "benzyl",            "L", True),
    "Y":      Residue("alpha_aa", "4_hydroxybenzyl",   "L", False),
    "meY":    Residue("alpha_aa", "4_hydroxybenzyl",   "L", True),
    "T":      Residue("alpha_aa", "1_hydroxyethyl",    "L", False),
    "meT":    Residue("alpha_aa", "1_hydroxyethyl",    "L", True),
    "P":      Residue("alpha_aa", "proline_ring",      "L", False),
    "dP":     Residue("alpha_aa", "proline_ring",      "D", False),
    "V":      Residue("alpha_aa", "isopropyl",         "L", False),
    "I":      Residue("alpha_aa", "sec_butyl",         "L", False),
    "R":      Residue("alpha_aa", "guanidinopropyl",   "L", False),
    "dR":     Residue("alpha_aa", "guanidinopropyl",   "D", False),
    "K":      Residue("alpha_aa", "aminobutyl",        "L", False),
    "dK":     Residue("alpha_aa", "aminobutyl",        "D", False),
    "N":      Residue("alpha_aa", "carboxamidomethyl", "L", False),
    "G":      Residue("alpha_aa", "none",              None, False),
    "Ala(indol-2-yl)":    Residue("alpha_aa", "indol_2_yl_methyl", "L", False),
    "dAla(indol-2-yl)":   Residue("alpha_aa", "indol_2_yl_methyl", "D", False),
    "Me_Ala(indol-2-yl)": Residue("alpha_aa", "indol_2_yl_methyl", "L", True),
    # peptoid
    "Sar":    Residue("peptoid", "methyl", None, None),
}

SPEC = PairGraphSpec(
    source_label="2015_Wang",
    output_name="wang",
    monomer_table=MONOMER_TABLE,
    peptide_lengths=frozenset({6}),
    library_of=constant_library("Wang"),
    helm_by_length=None,
    threshold=3,
    tau=0.43,
)


if __name__ == "__main__":
    peptides, provenance = load_split_csv_peptides(PEPTIDE_CSV, SPEC.source_label)
    write_pair_graph(SPEC, peptides, provenance, DATA_DIR)
