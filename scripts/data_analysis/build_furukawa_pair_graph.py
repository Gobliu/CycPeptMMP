"""Build the Furukawa peptide-pair graph.

Implements the distance rule documented in
docs/design/peptide-pair-distance.md. For every ordered pair (i, j) of
Furukawa peptides with i < j, we:

  1. Reject if HELM ring connectivity differs (in Furukawa every row is
     1:R1-6:R2, so this guard never fires; kept for parity with Kelly /
     Townsend builders).
  2. Compute dis(A, B) = sum over positions of d(rA, rB).
  3. Emit as an edge if dis <= THRESHOLD.

Output: furukawa_pair_graph.pkl + furukawa_pair_graph.log.
"""

import ast
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR  = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH  = DATA_DIR / "CycPeptMPDB-4D_postWuXi.csv"
OUT_PATH  = DATA_DIR / "furukawa_pair_graph.pkl"
LOG_PATH  = DATA_DIR / "furukawa_pair_graph.log"

THRESHOLD = 3            # max dis to be considered a graph edge
TAU       = 0.43         # zone threshold for sign_zone (NEG / HARD / POS)

NAME_RE = re.compile(r"^(\d+)\.(\d+)-(\d+)([HM]e?)?$")


# ---------------------------------------------------------------------------
# Residue classification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Residue:
    family:        str                     # alpha_aa | peptoid
    side_chain_id: str                     # canonical key, same atoms => same id
    stereo:        Optional[str]           # "L" | "D" | None (axis absent)
    n_methyl:      Optional[bool]          # True | False | None (axis absent)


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


# ---------------------------------------------------------------------------
# Distance functions (per docs/design/peptide-pair-distance.md)
# ---------------------------------------------------------------------------
def per_pos_dis(rA: Residue, rB: Residue) -> tuple[int, list[str]]:
    """Per-position distance plus the list of axes that changed."""
    if rA == rB:
        return 0, []

    if rA.family != rB.family:
        events = ["family_swap"]
        if rA.side_chain_id != rB.side_chain_id:
            events.append("side_chain")
        return len(events), events

    events: list[str] = []
    if rA.side_chain_id != rB.side_chain_id:
        events.append("side_chain")
    if rA.stereo is not None and rB.stereo is not None and rA.stereo != rB.stereo:
        events.append("stereo")
    if rA.n_methyl is not None and rB.n_methyl is not None and rA.n_methyl != rB.n_methyl:
        events.append("methyl")
    return len(events), events


def pair_dis(tokens_A: list[str], tokens_B: list[str],
             seq_A: list[Residue], seq_B: list[Residue]) -> tuple[int, list[dict]]:
    """Total pair distance plus per-position event breakdown."""
    if len(seq_A) != len(seq_B):
        raise ValueError(f"sequence length mismatch: {len(seq_A)} vs {len(seq_B)}")
    total = 0
    breakdown: list[dict] = []
    for i, (a, b) in enumerate(zip(seq_A, seq_B)):
        d, events = per_pos_dis(a, b)
        total += d
        if events:
            breakdown.append({"pos": i, "axes": events,
                              "from_token": tokens_A[i], "to_token": tokens_B[i]})
    return total, breakdown


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_helm_connectivity(helm: str) -> str:
    """Extract the bare ring-closure spec (e.g. '1:R1-6:R2') from a HELM string."""
    parts = helm.split("$")
    if len(parts) < 2:
        raise ValueError(f"no connectivity block in HELM: {helm}")
    return parts[1].split(",")[-1]


def parse_library(name: str) -> str:
    """Furukawa library is the leading digit of `<library>.<sublib>-<cpd>[H|Me]`."""
    m = NAME_RE.match(name)
    if m is None:
        raise ValueError(f"cannot parse Furukawa library from name: {name!r}")
    return f"L{m.group(1)}"


def sign_zone(diff: float, tau: float) -> str:
    if diff >  tau: return "POS"
    if diff < -tau: return "NEG"
    return "HARD"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    df = pd.read_csv(CSV_PATH)
    furukawa = df[df.Source == "2016_Furukawa"].copy().reset_index(drop=True)
    n_pep = len(furukawa)
    print(f"Furukawa peptides: {n_pep}")

    sequences = [ast.literal_eval(s) for s in furukawa.Sequence]

    # Fast-fail: every observed token must be in MONOMER_TABLE.
    all_tokens = {tok for seq in sequences for tok in seq}
    unknown = all_tokens - set(MONOMER_TABLE)
    if unknown:
        raise ValueError(f"unknown Furukawa tokens not in MONOMER_TABLE: {sorted(unknown)}")

    res_seqs   = [[MONOMER_TABLE[tok] for tok in seq] for seq in sequences]
    helm_conns = [parse_helm_connectivity(h) for h in furukawa.HELM]
    libraries  = [parse_library(n) for n in furukawa.Original_Name_in_Source_Literature]
    ids        = furukawa.CycPeptMPDB_ID.tolist()
    pampas     = furukawa.PAMPA_norm.tolist()

    # Validate length consistency: Furukawa is always 6.
    seq_lens = {len(s) for s in res_seqs}
    if seq_lens != {6}:
        raise ValueError(f"Furukawa sequences have inconsistent lengths: {seq_lens}")

    # All-pairs enumeration
    edges: list[dict] = []
    n_topology_skip = 0
    n_over_thresh   = 0
    for i in range(n_pep):
        for j in range(i + 1, n_pep):
            if helm_conns[i] != helm_conns[j]:
                n_topology_skip += 1
                continue
            d, breakdown = pair_dis(sequences[i], sequences[j],
                                    res_seqs[i], res_seqs[j])
            if d > THRESHOLD:
                n_over_thresh += 1
                continue
            if d == 0:
                raise ValueError(f"duplicate sequence at indices {i}, {j} (ids {ids[i]}, {ids[j]})")
            diff = pampas[i] - pampas[j]
            edges.append({
                "id_i": ids[i],
                "id_j": ids[j],
                "dis":  d,
                "n_pos_changed":     len(breakdown),
                "events":            breakdown,
                "pampa_i":           pampas[i],
                "pampa_j":           pampas[j],
                "pampa_diff":        diff,
                "zone":              sign_zone(diff, TAU),
                "helm_connectivity": helm_conns[i],
                "library_i":         libraries[i],
                "library_j":         libraries[j],
            })

    df_edges = pd.DataFrame(edges)
    OUT_PATH.write_bytes(pickle.dumps(df_edges))

    # ---- Summary log ----
    n_pairs_total = n_pep * (n_pep - 1) // 2
    log_lines = [
        f"Furukawa peptide-pair graph",
        f"===========================",
        f"Distance rule: docs/design/peptide-pair-distance.md",
        f"Threshold:     dis <= {THRESHOLD}",
        f"Zone tau:      |pampa_diff| > {TAU}",
        "",
        f"Peptides:                     {n_pep}",
        f"All ordered pairs:            {n_pairs_total}",
        f"Skipped (different topology): {n_topology_skip}",
        f"Skipped (dis > {THRESHOLD}):           {n_over_thresh}",
        f"Edges (dis <= {THRESHOLD}):            {len(df_edges)}",
        "",
        f"By dis:",
    ]
    for d in sorted(df_edges.dis.unique()):
        log_lines.append(f"  dis = {d}: {(df_edges.dis == d).sum()}")

    log_lines += ["", f"By n_pos_changed:"]
    for n in sorted(df_edges.n_pos_changed.unique()):
        log_lines.append(f"  n_pos_changed = {n}: {(df_edges.n_pos_changed == n).sum()}")

    log_lines += ["", f"By zone (tau={TAU}):"]
    for z, c in df_edges.zone.value_counts().items():
        log_lines.append(f"  {z}: {c}")

    log_lines += ["", f"By library pair:"]
    df_edges["lib_pair"] = df_edges.apply(
        lambda r: tuple(sorted((r.library_i, r.library_j))), axis=1)
    for lp, c in df_edges.lib_pair.value_counts().items():
        log_lines.append(f"  {lp[0]} <-> {lp[1]}: {c}")

    h1 = df_edges[df_edges.n_pos_changed == 1]
    log_lines += ["", f"Hamming-1 subset: {len(h1)} pairs", f"  by dis:"]
    for d in sorted(h1.dis.unique()):
        log_lines.append(f"    dis = {d}: {(h1.dis == d).sum()}")

    log = "\n".join(log_lines)
    LOG_PATH.write_text(log + "\n")
    print(log)


if __name__ == "__main__":
    main()
