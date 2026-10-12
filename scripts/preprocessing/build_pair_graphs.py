"""Build the seven peptide-pair graphs, one per literature source.

Reads ``data/CycPeptMPDB-4D_7sources.csv`` and writes
``<source>_pair_graph.pkl`` plus ``<source>_pair_graph.log`` into DATA_DIR.
The distance rule and the build itself live in ``pair_graph_builder.py``
next to this script; this file holds only what differs per source: its
monomer table, the sequence lengths it must contain, and the ring closure
expected at each length.

The seven monomer tables are kept separate on purpose. Each is the
vocabulary of one paper, with that paper's chemistry notes beside it. The
tokens are CycPeptMPDB's database-wide symbols, so a token that appears in
several tables must carry the same ``Residue`` in all of them;
``tests/test_monomer_tables.py`` checks that, and checks every table
against the peptides' own SMILES.

Sections, in the order the sources joined the dataset:
Kelly, Townsend, Furukawa, Naylor, Wang, Faris, Taechalertpaisarn.

Adding a source: add a section with its table and spec, and list the spec in
``SPECS``.
"""

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import DATA_DIR, SPLIT_CSV
from pair_graph_builder import (  # noqa: E402
    PairGraphSpec,
    Residue,
    load_source_peptides,
    write_pair_graph,
)

PEPTIDE_CSV = SPLIT_CSV
THRESHOLD   = 3   # largest pair distance kept as an edge, for every source


def build_pair_graphs(sources: tuple[str, ...], peptide_csv: Path, out_dir: Path) -> None:
    """Build and write the graph of every source named in ``sources``."""
    unknown = [s for s in sources if s not in SPECS]
    if unknown:
        raise KeyError(f"no spec for source(s) {unknown}; known: {sorted(SPECS)}")
    for source in sources:
        spec = SPECS[source]
        peptides, provenance = load_source_peptides(peptide_csv, spec.source_label)
        write_pair_graph(spec, peptides, provenance, out_dir)


# ===========================================================================
# Kelly (2021)
#
# 12 sequence tokens: an N-acetyl cap plus 11 amino-acid forms. Every peptide
# is length 10 (cap + 9 residues). The lariats close in three different ways
# at that one length, so no ring-closure check is applied.
# ===========================================================================
KELLY_MONOMER_TABLE: dict[str, Residue] = {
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
    # L5 diversity library alpha-amino acids
    "Abu":           Residue("alpha_aa", "ethyl",             "L", False),
    "dAbu":          Residue("alpha_aa", "ethyl",             "D", False),
    "Nva":           Residue("alpha_aa", "n_propyl",          "L", False),
    "dNva":          Residue("alpha_aa", "n_propyl",          "D", False),
    "dCha":          Residue("alpha_aa", "cyclohexylmethyl",  "D", False),
    "F":             Residue("alpha_aa", "benzyl",            "L", False),
    "dF":            Residue("alpha_aa", "benzyl",            "D", False),
    "Hph":           Residue("alpha_aa", "phenylethyl",       "L", False),
    "Phe(4-F)":      Residue("alpha_aa", "4_fluorobenzyl",    "L", False),
    "dPhe(4-F)":     Residue("alpha_aa", "4_fluorobenzyl",    "D", False),
    "dPhe(3,4-diF)": Residue("alpha_aa", "3_4_difluorobenzyl", "D", False),
    "Phe(4-NO2)":    Residue("alpha_aa", "4_nitrobenzyl",     "L", False),
    "Tyr(Me)":       Residue("alpha_aa", "4_methoxybenzyl",   "L", False),
    "d1-Nal":        Residue("alpha_aa", "1_naphthylmethyl",  "D", False),
}

KELLY_SPEC = PairGraphSpec(
    source_label="2021_Kelly",
    output_name="kelly",
    monomer_table=KELLY_MONOMER_TABLE,
    peptide_lengths=frozenset({10}),
    helm_by_length=None,
    threshold=THRESHOLD,
)


# ===========================================================================
# Townsend (2020)
#
# 14 sequence tokens across alpha-amino acids, two peptoids and one
# beta-amino acid; peptides are hexamers or heptamers. The HELM ring closure
# must agree with the length (1:R1-6:R2 or 1:R1-7:R2), which also guarantees
# every hex<->hep pair is rejected as a topology mismatch.
# ===========================================================================
TOWNSEND_MONOMER_TABLE: dict[str, Residue] = {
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

TOWNSEND_SPEC = PairGraphSpec(
    source_label="2020_Townsend",
    output_name="townsend",
    monomer_table=TOWNSEND_MONOMER_TABLE,
    peptide_lengths=frozenset({6, 7}),
    helm_by_length={6: "1:R1-6:R2", 7: "1:R1-7:R2"},
    threshold=THRESHOLD,
)


# ===========================================================================
# Furukawa (2016)
#
# 32 sequence tokens: alpha-amino acids, named peptoids, and opaque
# CycPeptMPDB peptoid ids. Every peptide is a hexamer (HELM 1:R1-6:R2, so the
# topology guard never fires).
#
# Side-chain ids are canonical chemistry keys (e.g. Bn_Gly's N-benzyl shares
# "benzyl" with L-Phe's Calpha-benzyl) so isomeric matches across main chains score
# correctly. Mono1 / Mono34..45 are CycPeptMPDB-internal opaque peptoid
# identifiers mapped to SI codes A01..A20; docs/data-analysis/
# furukawa-monomer-smiles.md resolves their chemistry and shows each is
# distinct from the named peptoids, so each keeps its own side_chain_id.
# ===========================================================================
FURUKAWA_MONOMER_TABLE: dict[str, Residue] = {
    # alpha-amino acids
    "L":      Residue("alpha_aa", "isobutyl",        "L", False),
    "dL":     Residue("alpha_aa", "isobutyl",        "D", False),
    "meL":    Residue("alpha_aa", "isobutyl",        "L", True),
    "Me_dL":  Residue("alpha_aa", "isobutyl",        "D", True),
    "A":      Residue("alpha_aa", "methyl",          "L", False),
    "dA":     Residue("alpha_aa", "methyl",          "D", False),
    "F":      Residue("alpha_aa", "benzyl",          "L", False),
    "dF":     Residue("alpha_aa", "benzyl",          "D", False),
    "Nal":    Residue("alpha_aa", "naphthylmethyl",  "L", False),
    "Nle":    Residue("alpha_aa", "n_butyl",         "L", False),
    "P":      Residue("alpha_aa", "proline_ring",    "L", False),
    "dP":     Residue("alpha_aa", "proline_ring",    "D", False),
    # peptoids (named) -- side_chain_id is the canonical chemistry key
    "Bn_Gly":             Residue("peptoid", "benzyl",            None, None),
    "Bn(4-Cl)_Gly":       Residue("peptoid", "4_chlorobenzyl",    None, None),
    "Et_Gly":             Residue("peptoid", "ethyl",             None, None),
    "iBu_Gly":            Residue("peptoid", "isobutyl",          None, None),
    "Pr_Gly":             Residue("peptoid", "n_propyl",          None, None),
    "pentyl_Gly":         Residue("peptoid", "n_pentyl",          None, None),
    "cHexCH2_Gly":        Residue("peptoid", "cyclohexylmethyl",  None, None),
    "PhPr_Gly":           Residue("peptoid", "phenylpropyl",      None, None),
    "MeOEt_Gly":          Residue("peptoid", "methoxyethyl",      None, None),
    "3-pyridylethyl_Gly": Residue("peptoid", "3_pyridylethyl",    None, None),
    # peptoids (opaque CycPeptMPDB internal IDs)
    "Mono1":  Residue("peptoid", "mono_1",  None, None),
    "Mono34": Residue("peptoid", "mono_34", None, None),
    "Mono38": Residue("peptoid", "mono_38", None, None),
    "Mono39": Residue("peptoid", "mono_39", None, None),
    "Mono40": Residue("peptoid", "mono_40", None, None),
    "Mono41": Residue("peptoid", "mono_41", None, None),
    "Mono42": Residue("peptoid", "mono_42", None, None),
    "Mono43": Residue("peptoid", "mono_43", None, None),
    "Mono44": Residue("peptoid", "mono_44", None, None),
    "Mono45": Residue("peptoid", "mono_45", None, None),
}

FURUKAWA_SPEC = PairGraphSpec(
    source_label="2016_Furukawa",
    output_name="furukawa",
    monomer_table=FURUKAWA_MONOMER_TABLE,
    peptide_lengths=frozenset({6}),
    helm_by_length=None,
    threshold=THRESHOLD,
)


# ===========================================================================
# Naylor (2018)
#
# 22 sequence tokens; all 54 peptides are hexamers (HELM 1:R1-6:R2), spanning
# two N-methylation scaffold families (1NMe3 and 1NMe3perNH).
#   Cha = cyclohexyl-Ala (cyclohexylmethyl on Calpha; same atoms as cHexCH2_Gly).
#   Abu = alpha-aminobutyric acid (ethyl on Calpha; same atoms as Et_Gly).
#   Nva = norvaline (n-propyl on Calpha; same atoms as Pr_Gly).
# ===========================================================================
NAYLOR_MONOMER_TABLE: dict[str, Residue] = {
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

NAYLOR_SPEC = PairGraphSpec(
    source_label="2018_Naylor",
    output_name="naylor",
    monomer_table=NAYLOR_MONOMER_TABLE,
    peptide_lengths=frozenset({6}),
    helm_by_length=None,
    threshold=THRESHOLD,
)


# ===========================================================================
# Wang (2015)
#
# 29 sequence tokens; all 62 peptides are hexamers (HELM 1:R1-6:R2).
#   Sar = sarcosine = N-methyl-glycine = peptoid with methyl on N.
#   Ala(indol-2-yl) = alpha-AA with 2-indolylmethyl side chain.
# ===========================================================================
WANG_MONOMER_TABLE: dict[str, Residue] = {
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

WANG_SPEC = PairGraphSpec(
    source_label="2015_Wang",
    output_name="wang",
    monomer_table=WANG_MONOMER_TABLE,
    peptide_lengths=frozenset({6}),
    helm_by_length=None,
    threshold=THRESHOLD,
)


# ===========================================================================
# Faris (2024)
#
# All 234 length-9 PAMPA peptides are head-to-tail amide cyclic (HELM
# 1:R1-9:R2). Monomer chemistry from Faris et al. 2024. The library is a
# stereochemistry / N-alkylation scan over a length-9 macrocycle, so the
# tokens split into two families:
#
#   alpha-amino acids   L / dL, Abu / dAbu, Nva / dNva, P / dP, Cha, and the
#                       N-methylated meA, Me_dA, Me_Abu, Me_Nva. Stereo and
#                       N-methyl vary at the scanned positions.
#   peptoids            Sar, Et_Gly, Pr_Gly, iBu_Gly: N-substituted glycines.
#                       The C-alpha carries no side chain, so what
#                       distinguishes them is the N-substituent, recorded in
#                       side_chain_id. No stereocentre, hence stereo=None, and
#                       n_methyl=None because the alpha-AA N-methyl axis does
#                       not apply (the nitrogen is substituted by definition).
#
# Mono115 is the CycPeptMPDB id of the ring-closing unit: N-methyl-L-cysteine
# as its ethyl ester, with the sulfur alkylated by the acetyl bridge that
# acylates residue 1 (read from the SMILES by tests/test_monomer_tables.py).
# Because its side chain forms the ring closure and its exocyclic ester anchors
# the sequence numbering, it sets anchors_ring=True, which switches cyclic
# rotation off for this source. Its entry only ever compares against itself at
# position 8 and contributes 0 to every pair distance.
#
# 37 of the 234 peptides sit at the -1 PAMPA_norm floor; those censored edges
# are what censored_mse's one-sided residual consumes.
# ===========================================================================
FARIS_MONOMER_TABLE: dict[str, Residue] = {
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
    # the ring-closing unit; constant at position 8 in every peptide, see above
    "Mono115": Residue("alpha_aa", "cys_thioether_bridge", "L", True, anchors_ring=True),
}

FARIS_SPEC = PairGraphSpec(
    source_label="2024_Faris",
    output_name="faris",
    monomer_table=FARIS_MONOMER_TABLE,
    peptide_lengths=frozenset({9}),
    helm_by_length=None,
    threshold=THRESHOLD,
)


# ===========================================================================
# Taechalertpaisarn (2022)
#
# All length-6 PAMPA peptides are head-to-tail amide cyclic (HELM 1:R1-6:R2).
# Monomer chemistry from Taechalertpaisarn et al., J. Med. Chem. 2022, "A New
# Amino Acid for Improving Permeability and Solubility in Macrocyclic Peptides
# through Side Chain-to-Backbone Hydrogen Bonding" (SI: Taechalertpaisarn_2022_amino_acid_si.pdf).
# The four specialty residues Pye / Gln(NMe2) / Asn(Pyr) / Asn(NMe2) are all
# Glu/Asp side-chain amide variants, not pyridyl-alanines (the original token
# "Pye" abbreviates 'pyrrolidinyl glutamate', not pyridyl-Glu).
#
# Naming-discrepancy note: CycPeptMPDB tokenizes the paper's "Asn(Pyr)" as
# "dAsp(pyrrol-1-yl)". Chemistry is identical (Asp side chain with pyrrolidine
# amide on the carboxyl), only the token differs.
#
# Two Structurally_Unique_ID pairs in CycPeptMPDB_Peptide_All.csv share name,
# sequence and SMILES with PAMPA differing by ~0.05 log (repeat measurements);
# generate_7sources_csv.py averages them before this script sees them.
# ===========================================================================
TAECHALERTPAISARN_MONOMER_TABLE: dict[str, Residue] = {
    # standard alpha-AAs (matched to the other tables)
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

TAECHALERTPAISARN_SPEC = PairGraphSpec(
    source_label="2022_Taechalertpaisarn",
    output_name="taechalertpaisarn",
    monomer_table=TAECHALERTPAISARN_MONOMER_TABLE,
    peptide_lengths=frozenset({6}),
    helm_by_length=None,
    threshold=THRESHOLD,
)


# ===========================================================================
# Registry: output name -> spec
# ===========================================================================
SPECS: dict[str, PairGraphSpec] = {
    spec.output_name: spec
    for spec in (
        KELLY_SPEC,
        TOWNSEND_SPEC,
        FURUKAWA_SPEC,
        NAYLOR_SPEC,
        WANG_SPEC,
        FARIS_SPEC,
        TAECHALERTPAISARN_SPEC,
    )
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build peptide-pair graphs for the 7 sources.")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=sorted(SPECS.keys()),
        default=list(SPECS.keys()),
        help="Sources to build (default: all seven)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Output directory for graph PKL/log files (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--peptide-csv",
        type=Path,
        default=PEPTIDE_CSV,
        help=f"Input 7-sources CSV (default: {PEPTIDE_CSV})",
    )
    args = parser.parse_args()
    build_pair_graphs(tuple(args.sources), args.peptide_csv, args.out_dir)

