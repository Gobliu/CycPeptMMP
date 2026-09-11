"""Build the Faris peptide-pair graph.

All 234 Faris length-9 PAMPA peptides are head-to-tail amide cyclic
(HELM connectivity 1:R1-9:R2) and form a single library, "Faris". The
distance rule and the build itself live in
pair_graph_builder.py next to this script.

Monomer chemistry sourced from Faris et al. 2024. The library is a
stereochemistry / N-alkylation scan over a length-9 macrocycle, so the
tokens split into two families:

  alpha-amino acids   L / dL, Abu / dAbu, Nva / dNva, P / dP, Cha, and the
                      N-methylated meA, Me_dA, Me_Abu, Me_Nva. Stereo and
                      N-methyl vary at the scanned positions.
  peptoids            Sar, Et_Gly, Pr_Gly, iBu_Gly: N-substituted
                      glycines. The C-alpha carries no side chain, so what
                      distinguishes them is the N-substituent, recorded in
                      ``side_chain_id``. They have no stereocentre, hence
                      ``stereo=None``, and ``n_methyl=None`` because the
                      alpha-AA N-methyl axis does not apply (the nitrogen
                      is substituted by definition).

``Mono115`` is the CycPeptMPDB id of the ring-closing unit: N-methyl-L-cysteine
as its ethyl ester, with the sulfur alkylated by the acetyl bridge that
acylates residue 1 (read from the SMILES by tests/test_monomer_tables.py).
Its entry never moves an edge: the token sits at position 8 in all 234
peptides and appears exactly once each, so it only ever compares against
itself and contributes 0 to every pair distance.

PAMPA_norm is read from the canonical 7-sources CSV (clip raw PAMPA to
[-8, -4], map linearly onto [-1, +1]); peptides beyond the assay limits
are KEPT at the clamp value, matching the pair graphs of the other
sources. 37 of the 234 sit at the -1 floor; those censored edges are what
``loss.kind: significance_bce`` consumes.

Output: faris_pair_graph.pkl + faris_pair_graph.log under DATA_DIR.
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

PEPTIDE_LENGTH = 9

# 18 unique monomer tokens across the 234 Faris length-9 peptides.
MONOMER_TABLE: dict[str, Residue] = {
    # alpha-amino acids: stereo and N-methyl are the scanned axes
    "L":       Residue("alpha_aa", "isobutyl",         "L", False),
    "dL":      Residue("alpha_aa", "isobutyl",         "D", False),
    "Abu":     Residue("alpha_aa", "ethyl",            "L", False),
    "dAbu":    Residue("alpha_aa", "ethyl",            "D", False),
    "Me_Abu":  Residue("alpha_aa", "ethyl",            "L", True),
    "Nva":     Residue("alpha_aa", "n_propyl",         "L", False),
    "dNva":    Residue("alpha_aa", "n_propyl",         "D", False),
    "Me_Nva":  Residue("alpha_aa", "n_propyl",         "L", True),
    "Cha":     Residue("alpha_aa", "cyclohexylmethyl", "L", False),
    "meA":     Residue("alpha_aa", "methyl",           "L", True),
    "Me_dA":   Residue("alpha_aa", "methyl",           "D", True),
    "P":       Residue("alpha_aa", "proline_ring",     "L", False),
    "dP":      Residue("alpha_aa", "proline_ring",     "D", False),
    # peptoids: N-substituted glycines; the substituent is the identity
    "Sar":     Residue("peptoid", "methyl",   None, None),
    "Et_Gly":  Residue("peptoid", "ethyl",    None, None),
    "Pr_Gly":  Residue("peptoid", "n_propyl", None, None),
    "iBu_Gly": Residue("peptoid", "isobutyl", None, None),
    # N-methyl-L-cysteine ethyl ester whose sulfur carries the acetyl bridge
    # that closes the ring; constant at position 8 in every peptide, see the
    # module docstring
    "Mono115": Residue("alpha_aa", "cys_thioether_bridge", "L", True),
}

SPEC = PairGraphSpec(
    source_label="2024_Faris",
    output_name="faris",
    monomer_table=MONOMER_TABLE,
    peptide_lengths=frozenset({PEPTIDE_LENGTH}),
    library_of=constant_library("Faris"),
    helm_by_length=None,
    threshold=3,
    tau=0.43,
)


if __name__ == "__main__":
    peptides, provenance = load_split_csv_peptides(PEPTIDE_CSV, SPEC.source_label)
    write_pair_graph(SPEC, peptides, provenance, DATA_DIR)
