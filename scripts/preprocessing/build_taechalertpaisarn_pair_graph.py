"""Build the Taechalertpaisarn peptide-pair graph.

All Taechalertpaisarn length-6 PAMPA peptides are head-to-tail amide
cyclic (HELM connectivity 1:R1-6:R2) and form a single library,
"Taechalertpaisarn". The distance rule and the build itself live in
pair_graph_builder.py next to this script.

Monomer chemistry sourced from Taechalertpaisarn et al., J. Med. Chem.
2022, "A New Amino Acid for Improving Permeability and Solubility in
Macrocyclic Peptides through Side Chain-to-Backbone Hydrogen Bonding"
(SI: jm2c00010_si_001.pdf). The four specialty residues Pye / Gln(NMe2)
/ Asn(Pyr) / Asn(NMe2) are all Glu/Asp side-chain amide variants, not
pyridyl-alanines (the original token "Pye" abbreviates 'pyrrolidinyl
glutamate', not pyridyl-Glu).

Naming-discrepancy note: CycPeptMPDB tokenizes the paper's "Asn(Pyr)"
as "dAsp(pyrrol-1-yl)". Chemistry is identical (Asp side chain with
pyrrolidine amide on the carboxyl), only the token differs.

PAMPA_norm is read from the canonical 7-sources CSV. Two
Structurally_Unique_ID pairs in the raw dump share name, sequence and
SMILES with PAMPA differing by ~0.05 log (repeat measurements);
``generate_7sources_csv.py`` averages them and applies the project's
clip-then-rescale transform before this script sees them. The edges MUST
carry the normalised value, because TAU, the clamp test
(|PAMPA_norm| == 1) and the significance loss all assume that scale.

Output: taechalertpaisarn_pair_graph.pkl + .log under DATA_DIR.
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

PEPTIDE_LENGTH = 6

# 17 unique monomer tokens used across the Taechalertpaisarn length-6 peptides.
# Standard alpha-amino acids inherit conventions from the Wang/Naylor/Furukawa
# tables. Specialty residues (Pye, Gln/Asn amide variants) sourced from the
# Taechalertpaisarn 2022 SI: they are NOT pyridyl-alanines, they are
# Glu/Asp side-chain amide modifications.
MONOMER_TABLE: dict[str, Residue] = {
    # standard alpha-AAs (matched to existing per-source tables)
    "L":     Residue("alpha_aa", "isobutyl",          "L", False),
    "dL":    Residue("alpha_aa", "isobutyl",          "D", False),
    "dP":    Residue("alpha_aa", "proline_ring",      "D", False),
    "A":     Residue("alpha_aa", "methyl",            "L", False),
    "dA":    Residue("alpha_aa", "methyl",            "D", False),
    "Abu":   Residue("alpha_aa", "ethyl",             "L", False),
    "Nal":   Residue("alpha_aa", "naphthylmethyl",    "L", False),
    "Cha":   Residue("alpha_aa", "cyclohexylmethyl",  "L", False),
    "dCha":  Residue("alpha_aa", "cyclohexylmethyl",  "D", False),
    # phenyl-containing variants distinct from Phe (benzyl)
    "Phg":   Residue("alpha_aa", "phenyl",            "L", False),  # C-alpha directly on phenyl
    "Hph":   Residue("alpha_aa", "phenylethyl",       "L", False),  # one extra CH2 vs Phe
    # specialty side-chain amides from the 2022 paper. Pye/dPye share
    # side_chain_id (differ only in stereo); Pye (Glu-derived, 5-carbon side
    # chain) and Asn-class residues (Asp-derived, 4-carbon side chain) use
    # distinct side_chain_ids per user decision.
    "Pye":                Residue("alpha_aa", "Glu_NPyrr", "L", False),
    "dPye":               Residue("alpha_aa", "Glu_NPyrr", "D", False),
    "dGlu(OMe)":          Residue("alpha_aa", "Glu_OMe",   "D", False),
    "dGln(Me2)":          Residue("alpha_aa", "Gln_NMe2",  "D", False),
    "dAsp(pyrrol-1-yl)":  Residue("alpha_aa", "Asn_NPyrr", "D", False),  # = paper's D-Asn(Pyr)
    "dAsn(Me2)":          Residue("alpha_aa", "Asn_NMe2",  "D", False),
}

SPEC = PairGraphSpec(
    source_label="2022_Taechalertpaisarn",
    output_name="taechalertpaisarn",
    monomer_table=MONOMER_TABLE,
    peptide_lengths=frozenset({PEPTIDE_LENGTH}),
    library_of=constant_library("Taechalertpaisarn"),
    helm_by_length=None,
    threshold=3,
    tau=0.43,
)


if __name__ == "__main__":
    peptides, provenance = load_split_csv_peptides(PEPTIDE_CSV, SPEC.source_label)
    write_pair_graph(SPEC, peptides, provenance, DATA_DIR)
