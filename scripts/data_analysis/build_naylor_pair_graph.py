"""Build the Naylor peptide-pair graph.

Implements the distance rule documented in
docs/design/peptide-pair-distance.md. All 54 Naylor peptides are length-6
head-to-tail amide cyclic (HELM connectivity 1:R1-6:R2), split across two
N-methylation-pattern scaffold families (1NMe3, 1NMe3perNH).

Output: naylor_pair_graph.pkl + naylor_pair_graph.log.
"""

import ast
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

DATA_DIR  = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH  = DATA_DIR / "CycPeptMPDB-4D_7sources.csv"
OUT_PATH  = DATA_DIR / "naylor_pair_graph.pkl"
LOG_PATH  = DATA_DIR / "naylor_pair_graph.log"

THRESHOLD = 3
TAU       = 0.43


@dataclass(frozen=True)
class Residue:
    family:        str
    side_chain_id: str
    stereo:        Optional[str]
    n_methyl:      Optional[bool]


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

NAME_RE = re.compile(r"^(1NMe3perNH|1NMe3)")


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


def parse_library(name: str) -> str:
    m = NAME_RE.match(name)
    if m is None:
        raise ValueError(f"cannot parse Naylor scaffold from name: {name!r}")
    return m.group(1)


def sign_zone(diff: float, tau: float) -> str:
    if diff >  tau: return "POS"
    if diff < -tau: return "NEG"
    return "HARD"


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    naylor = df[df.Source == "2018_Naylor"].copy().reset_index(drop=True)
    n_pep = len(naylor)
    print(f"Naylor peptides: {n_pep}")

    sequences = [ast.literal_eval(s) for s in naylor.Sequence]
    all_tokens = {tok for seq in sequences for tok in seq}
    unknown = all_tokens - set(MONOMER_TABLE)
    if unknown:
        raise ValueError(f"unknown Naylor tokens not in MONOMER_TABLE: {sorted(unknown)}")

    res_seqs   = [[MONOMER_TABLE[tok] for tok in seq] for seq in sequences]
    helm_conns = [parse_helm_connectivity(h) for h in naylor.HELM]
    libraries  = [parse_library(n) for n in naylor.Original_Name_in_Source_Literature]
    ids        = naylor.CycPeptMPDB_ID.tolist()
    pampas     = naylor.PAMPA_norm.tolist()

    if {len(s) for s in res_seqs} != {6}:
        raise ValueError(f"Naylor sequences not all length 6")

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
                "library_i": libraries[i], "library_j": libraries[j],
            })

    df_edges = pd.DataFrame(edges)
    OUT_PATH.write_bytes(pickle.dumps(df_edges))

    log_lines = [
        f"Naylor peptide-pair graph",
        f"=========================",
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
    log_lines += ["", "By library pair:"]
    df_edges["lib_pair"] = df_edges.apply(
        lambda r: tuple(sorted((r.library_i, r.library_j))), axis=1)
    for lp, c in df_edges.lib_pair.value_counts().items():
        log_lines.append(f"  {lp[0]} <-> {lp[1]}: {c}")
    h1 = df_edges[df_edges.n_pos_changed == 1]
    log_lines += ["", f"Hamming-1 subset: {len(h1)} pairs", "  by dis:"]
    for d in sorted(h1.dis.unique()):
        log_lines.append(f"    dis = {d}: {(h1.dis == d).sum()}")
    log = "\n".join(log_lines)
    LOG_PATH.write_text(log + "\n")
    print(log)


if __name__ == "__main__":
    main()
