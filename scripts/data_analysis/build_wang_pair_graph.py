"""Build the Wang peptide-pair graph.

Implements the distance rule documented in
docs/design/peptide-pair-distance.md. All 62 Wang peptides are length-6
head-to-tail amide cyclic (HELM connectivity 1:R1-6:R2).

Output: wang_pair_graph.pkl + wang_pair_graph.log.
"""

import ast
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

DATA_DIR  = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH  = DATA_DIR / "CycPeptMPDB-4D_postWuXi.csv"
OUT_PATH  = DATA_DIR / "wang_pair_graph.pkl"
LOG_PATH  = DATA_DIR / "wang_pair_graph.log"

THRESHOLD = 3
TAU       = 0.43


@dataclass(frozen=True)
class Residue:
    family:        str
    side_chain_id: str
    stereo:        Optional[str]
    n_methyl:      Optional[bool]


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


def per_pos_dis(rA: Residue, rB: Residue) -> tuple[int, list[str]]:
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


def pair_dis(tokens_A, tokens_B, seq_A, seq_B):
    if len(seq_A) != len(seq_B):
        raise ValueError(f"length mismatch: {len(seq_A)} vs {len(seq_B)}")
    total = 0
    breakdown = []
    for i, (a, b) in enumerate(zip(seq_A, seq_B)):
        d, events = per_pos_dis(a, b)
        total += d
        if events:
            breakdown.append({"pos": i, "axes": events,
                              "from_token": tokens_A[i], "to_token": tokens_B[i]})
    return total, breakdown


def parse_helm_connectivity(helm: str) -> str:
    parts = helm.split("$")
    if len(parts) < 2:
        raise ValueError(f"no connectivity block in HELM: {helm}")
    return parts[1].split(",")[-1]


def sign_zone(diff: float, tau: float) -> str:
    if diff >  tau: return "POS"
    if diff < -tau: return "NEG"
    return "HARD"


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    wang = df[df.Source == "2015_Wang"].copy().reset_index(drop=True)
    n_pep = len(wang)
    print(f"Wang peptides: {n_pep}")

    sequences = [ast.literal_eval(s) for s in wang.Sequence]
    all_tokens = {tok for seq in sequences for tok in seq}
    unknown = all_tokens - set(MONOMER_TABLE)
    if unknown:
        raise ValueError(f"unknown Wang tokens not in MONOMER_TABLE: {sorted(unknown)}")

    res_seqs   = [[MONOMER_TABLE[tok] for tok in seq] for seq in sequences]
    helm_conns = [parse_helm_connectivity(h) for h in wang.HELM]
    ids        = wang.CycPeptMPDB_ID.tolist()
    pampas     = wang.PAMPA_norm.tolist()

    if {len(s) for s in res_seqs} != {6}:
        raise ValueError(f"Wang sequences not all length 6")

    edges = []
    n_topology_skip = 0
    n_over_thresh   = 0
    for i in range(n_pep):
        for j in range(i + 1, n_pep):
            if helm_conns[i] != helm_conns[j]:
                n_topology_skip += 1
                continue
            d, breakdown = pair_dis(sequences[i], sequences[j], res_seqs[i], res_seqs[j])
            if d > THRESHOLD:
                n_over_thresh += 1
                continue
            if d == 0:
                raise ValueError(f"duplicate sequence at {i},{j} (ids {ids[i]},{ids[j]})")
            diff = pampas[i] - pampas[j]
            edges.append({
                "id_i": ids[i], "id_j": ids[j],
                "dis":  d, "n_pos_changed": len(breakdown), "events": breakdown,
                "pampa_i": pampas[i], "pampa_j": pampas[j], "pampa_diff": diff,
                "zone": sign_zone(diff, TAU),
                "helm_connectivity": helm_conns[i],
                "library_i": "Wang", "library_j": "Wang",
            })

    df_edges = pd.DataFrame(edges)
    OUT_PATH.write_bytes(pickle.dumps(df_edges))

    log_lines = [
        f"Wang peptide-pair graph",
        f"=======================",
        f"Distance rule: docs/design/peptide-pair-distance.md",
        f"Threshold:     dis <= {THRESHOLD}",
        f"Zone tau:      |pampa_diff| > {TAU}",
        "",
        f"Peptides:                     {n_pep}",
        f"All ordered pairs:            {n_pep*(n_pep-1)//2}",
        f"Skipped (different topology): {n_topology_skip}",
        f"Skipped (dis > {THRESHOLD}):           {n_over_thresh}",
        f"Edges (dis <= {THRESHOLD}):            {len(df_edges)}",
        "",
        "By dis:",
    ]
    for d in sorted(df_edges.dis.unique()):
        log_lines.append(f"  dis = {d}: {(df_edges.dis == d).sum()}")
    log_lines += ["", "By n_pos_changed:"]
    for n in sorted(df_edges.n_pos_changed.unique()):
        log_lines.append(f"  n_pos_changed = {n}: {(df_edges.n_pos_changed == n).sum()}")
    log_lines += ["", f"By zone (tau={TAU}):"]
    for z, c in df_edges.zone.value_counts().items():
        log_lines.append(f"  {z}: {c}")
    h1 = df_edges[df_edges.n_pos_changed == 1]
    log_lines += ["", f"Hamming-1 subset: {len(h1)} pairs", "  by dis:"]
    for d in sorted(h1.dis.unique()):
        log_lines.append(f"    dis = {d}: {(h1.dis == d).sum()}")
    log = "\n".join(log_lines)
    LOG_PATH.write_text(log + "\n")
    print(log)


if __name__ == "__main__":
    main()
