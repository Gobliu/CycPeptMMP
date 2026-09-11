"""Build the Naylor peptide-pair graph.

Naylor-specific facts: 22 sequence tokens, all 54 peptides are hexamers
(HELM 1:R1-6:R2), and the library is the N-methylation scaffold family
named at the start of the original name (1NMe3 or 1NMe3perNH). The
distance rule and the build itself live in
pair_graph_builder.py next to this script.

Output: naylor_pair_graph.pkl + naylor_pair_graph.log under DATA_DIR.
"""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pair_graph_builder import (  # noqa: E402
    PairGraphSpec,
    Residue,
    load_split_csv_peptides,
    regex_library,
    write_pair_graph,
)

DATA_DIR    = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
PEPTIDE_CSV = _REPO_ROOT / "data" / "CycPeptMPDB-4D_7sources.csv"

# Naylor's 22 distinct sequence tokens.
# Cha = cyclohexyl-Ala (cyclohexylmethyl on Calpha; same atoms as cHexCH2_Gly).
# Abu = alpha-aminobutyric acid (ethyl on Calpha; same atoms as Et_Gly).
# Nva = norvaline (n-propyl on Calpha; same atoms as Pr_Gly).
MONOMER_TABLE: dict[str, Residue] = {
    "L":         Residue("alpha_aa", "isobutyl",         "L", False),
    "dL":        Residue("alpha_aa", "isobutyl",         "D", False),
    "meL":       Residue("alpha_aa", "isobutyl",         "L", True),
    "Me_dL":     Residue("alpha_aa", "isobutyl",         "D", True),
    "A":         Residue("alpha_aa", "methyl",           "L", False),
    "dA":        Residue("alpha_aa", "methyl",           "D", False),
    "meA":       Residue("alpha_aa", "methyl",           "L", True),
    "Me_dA":     Residue("alpha_aa", "methyl",           "D", True),
    "F":         Residue("alpha_aa", "benzyl",           "L", False),
    "meF":       Residue("alpha_aa", "benzyl",           "L", True),
    "Me_dF":     Residue("alpha_aa", "benzyl",           "D", True),
    "Y":         Residue("alpha_aa", "4_hydroxybenzyl",  "L", False),
    "meY":       Residue("alpha_aa", "4_hydroxybenzyl",  "L", True),
    "dP":        Residue("alpha_aa", "proline_ring",     "D", False),
    "Cha":       Residue("alpha_aa", "cyclohexylmethyl", "L", False),
    "Me_Cha":    Residue("alpha_aa", "cyclohexylmethyl", "L", True),
    "Abu":       Residue("alpha_aa", "ethyl",            "L", False),
    "dAbu":      Residue("alpha_aa", "ethyl",            "D", False),
    "Me_Abu":    Residue("alpha_aa", "ethyl",            "L", True),
    "Me_dAbu":   Residue("alpha_aa", "ethyl",            "D", True),
    "dNva":      Residue("alpha_aa", "n_propyl",         "D", False),
    "Me_dNva":   Residue("alpha_aa", "n_propyl",         "D", True),
}

SPEC = PairGraphSpec(
    source_label="2018_Naylor",
    output_name="naylor",
    monomer_table=MONOMER_TABLE,
    peptide_lengths=frozenset({6}),
    library_of=regex_library(r"^(1NMe3perNH|1NMe3)", "Naylor"),
    helm_by_length=None,
    threshold=3,
    tau=0.43,
)


if __name__ == "__main__":
    peptides, provenance = load_split_csv_peptides(PEPTIDE_CSV, SPEC.source_label)
    write_pair_graph(SPEC, peptides, provenance, DATA_DIR)
