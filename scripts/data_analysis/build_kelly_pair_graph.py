"""Build the Kelly peptide-pair graph.

Implements the distance rule documented in
docs/design/peptide-pair-distance.md. For every ordered pair (i, j) of
Kelly peptides with i < j, we:

  1. Reject if HELM ring connectivity differs.
  2. Compute dis(A, B) = sum over positions of d(rA, rB).
  3. Emit as an edge if dis <= THRESHOLD.

Output: kelly_pair_graph.pkl + kelly_pair_graph.log.
"""

import ast
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR  = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH  = DATA_DIR / "CycPeptMPDB-4D.csv"
OUT_PATH  = DATA_DIR / "kelly_pair_graph.pkl"
LOG_PATH  = DATA_DIR / "kelly_pair_graph.log"

THRESHOLD = 3            # max dis to be considered a graph edge
TAU       = 0.43         # zone threshold for sign_zone (NEG / HARD / POS)


# ---------------------------------------------------------------------------
# Residue classification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Residue:
    family:        str                     # alpha_aa | peptoid | beta_aa | capping
    side_chain_id: str                     # canonical key, same atoms => same id
    stereo:        Optional[str]           # "L" | "D" | None (axis absent)
    n_methyl:      Optional[bool]          # True | False | None (axis absent)


# Kelly's 12 distinct sequence tokens (ac- + 11 amino-acid forms).
MONOMER_TABLE: dict[str, Residue] = {
    # Capping group at sequence position 0 (always present, never varies)
    "ac-":   Residue("capping",  "n_acetyl",     None, None),
    # α-amino acids (chiral Cα)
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


# ---------------------------------------------------------------------------
# Distance functions (per docs/design/peptide-pair-distance.md)
# ---------------------------------------------------------------------------
def per_pos_dis(rA: Residue, rB: Residue) -> tuple[int, list[str]]:
    """Per-position distance plus the list of axes that changed.

    Returns (d, events) where d ∈ {0, 1, 2, 3} and events is a list of
    axis names ("family_swap", "side_chain", "stereo", "methyl").
    """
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
    """Total pair distance plus per-position event breakdown.

    Different lengths (different ring topology) raises — caller should
    have already excluded those via the HELM connectivity check.

    Breakdown rows store the original token strings (`from_token`,
    `to_token`) rather than `Residue` instances, so the resulting pickle
    is portable and loads without needing the `Residue` class on hand.
    """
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
    """Extract the bare ring-closure spec (e.g. '2:R3-10:R2') from a HELM string.

    HELM connectivity block looks like 'PEPTIDE7067,PEPTIDE7067,2:R3-10:R2'.
    The trailing token after the last comma is the bare connectivity spec.
    """
    parts = helm.split("$")
    if len(parts) < 2:
        raise ValueError(f"no connectivity block in HELM: {helm}")
    return parts[1].split(",")[-1]


def parse_library(name: str) -> str:
    """Kelly library is encoded as the prefix of Original_Name (e.g. 'L1_...')."""
    if name.startswith("L1_"): return "L1"
    if name.startswith("L2_"): return "L2"
    if name.startswith("L3_"): return "L3"
    if name.startswith("L4_"): return "L4"
    raise ValueError(f"cannot parse Kelly library from name: {name!r}")


def sign_zone(diff: float, tau: float) -> str:
    if diff >  tau: return "POS"
    if diff < -tau: return "NEG"
    return "HARD"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    df = pd.read_csv(CSV_PATH)
    kelly = df[df.Source == "2021_Kelly"].copy().reset_index(drop=True)
    n_pep = len(kelly)
    print(f"Kelly peptides: {n_pep}")

    sequences = [ast.literal_eval(s) for s in kelly.Sequence]

    # Fast-fail: every observed token must be in MONOMER_TABLE.
    all_tokens = {tok for seq in sequences for tok in seq}
    unknown = all_tokens - set(MONOMER_TABLE)
    if unknown:
        raise ValueError(f"unknown Kelly tokens not in MONOMER_TABLE: {sorted(unknown)}")

    res_seqs   = [[MONOMER_TABLE[tok] for tok in seq] for seq in sequences]
    helm_conns = [parse_helm_connectivity(h) for h in kelly.HELM]
    libraries  = [parse_library(n) for n in kelly.Original_Name_in_Source_Literature]
    ids        = kelly.CycPeptMPDB_ID.tolist()
    pampas     = kelly.PAMPA_norm.tolist()

    split_cols = [c for c in kelly.columns if c.startswith("strat_split_")]
    splits     = {c: kelly[c].tolist() for c in split_cols}

    # Validate length consistency: Kelly is always 10 (ac- + 9 residues).
    seq_lens = {len(s) for s in res_seqs}
    if seq_lens != {10}:
        raise ValueError(f"Kelly sequences have inconsistent lengths: {seq_lens}")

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
                # Identical sequences shouldn't appear in the dataset; flag.
                raise ValueError(f"duplicate sequence at indices {i}, {j} (ids {ids[i]}, {ids[j]})")
            diff = pampas[i] - pampas[j]
            cotest_split_indices = [
                int(c.rsplit("_", 1)[-1])
                for c in split_cols
                if splits[c][i] == "test" and splits[c][j] == "test"
            ]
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
                "cotest_splits":     cotest_split_indices,
                "cotest_any":        bool(cotest_split_indices),
            })

    df_edges = pd.DataFrame(edges)

    OUT_PATH.write_bytes(pickle.dumps(df_edges))

    # ---- Summary log ----
    n_pairs_total = n_pep * (n_pep - 1) // 2
    log_lines = [
        f"Kelly peptide-pair graph",
        f"========================",
        f"Distance rule: docs/design/peptide-pair-distance.md",
        f"Threshold:     dis <= {THRESHOLD}",
        f"Zone tau:      |pampa_diff| > {TAU}",
        "",
        f"Peptides:                   {n_pep}",
        f"All ordered pairs:          {n_pairs_total}",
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

    log_lines += ["", f"Cotest_any: {df_edges.cotest_any.sum()} / {len(df_edges)} edges "
                      f"({df_edges.cotest_any.mean():.1%})"]

    log = "\n".join(log_lines)
    LOG_PATH.write_text(log + "\n")
    print(log)


if __name__ == "__main__":
    main()
