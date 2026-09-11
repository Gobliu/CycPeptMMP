"""Build the Furukawa peptide-pair graph.

Furukawa-specific facts: 32 sequence tokens (alpha-amino acids, named
peptoids, and opaque CycPeptMPDB peptoid ids), every peptide is a hexamer
(HELM 1:R1-6:R2, so the topology guard never fires), and the library is
the leading digit of the `<library>.<sublib>-<cpd>[H|Me]` name. The
distance rule and the build itself live in
pair_graph_builder.py next to this script.

Output: furukawa_pair_graph.pkl + furukawa_pair_graph.log under DATA_DIR.
"""

import re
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

# Furukawa's full vocabulary (per furukawa-summary.md). Side-chain ids are
# canonical chemistry keys (e.g. Bn_Gly's N-benzyl shares "benzyl" with
# L-Phe's Calpha-benzyl) so cross-family isomeric matches score correctly.
#
# Mono1 / Mono34..45 are CycPeptMPDB-internal opaque peptoid identifiers
# mapped to SI codes A01..A20. Without the SMILES lookup we treat each as
# its own opaque side_chain_id ("mono_<n>"); cross-naming pairs against
# the named peptoids may therefore over-count distance (see design doc).
MONOMER_TABLE: dict[str, Residue] = {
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


_NAME_RE = re.compile(r"^(\d+)\.(\d+)-(\d+)([HM]e?)?$")


def furukawa_library(name: str, length: int) -> str:
    """Furukawa library is the leading digit of `<library>.<sublib>-<cpd>[H|Me]`."""
    m = _NAME_RE.match(name)
    if m is None:
        raise ValueError(f"cannot parse Furukawa library from name: {name!r}")
    return f"L{m.group(1)}"


SPEC = PairGraphSpec(
    source_label="2016_Furukawa",
    output_name="furukawa",
    monomer_table=MONOMER_TABLE,
    peptide_lengths=frozenset({6}),
    library_of=furukawa_library,
    helm_by_length=None,
    threshold=3,
    tau=0.43,
)


if __name__ == "__main__":
    peptides, provenance = load_split_csv_peptides(PEPTIDE_CSV, SPEC.source_label)
    write_pair_graph(SPEC, peptides, provenance, DATA_DIR)
