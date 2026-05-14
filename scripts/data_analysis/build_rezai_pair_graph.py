"""Build the Rezai peptide-pair graph (Rezai_1 + Rezai_2 merged).

Both Rezai_1 (2006) and Rezai_2 (2006) are from the Lokey lab at UCSF and
use the same PAMPA assay protocol. Merging gives n=16 length-6 cyclic
hexapeptides with the same PAMPA scale.

Chemistry:
  Rezai_1 (9 peptides): pattern [L/dL × 4]  + [P/dP] + [Y]
                        (Y always at position 6)
  Rezai_2 (7 peptides): pattern [Tyr(Me)] + [P/dP] + [L/dL × 4]
                        (Tyr(Me) at position 1, P/dP at position 2)

Monomer chemistry sourced from the Lokey 2006 PNAS / J. Med. Chem. papers
(N-methylation studies of cyclic hexapeptides). All residues are standard
alpha-amino acids; Tyr(Me) is O-methyl tyrosine, a side-chain methyl
modification (not the N-alpha methyl shown by 'me' tokens elsewhere).

Cross-R1/R2 pairs: since R1 always carries Y and R2 carries Tyr(Me),
plus they differ on the prolyl-position alignment, cross-pairs incur
multiple axis changes per cyclic rotation, putting them at dis >= 4 in
practice -- they fall out at cutoff <= 3 of the standard filter.

Output: rezai_pair_graph.pkl + .log under /home/liuw/GitHub/Data/CycPeptMPDB_4D.
"""

import ast
import pickle
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

INPUT_CSV    = Path("/home/liuw/GitHub/EnsemFormer/data/CycPeptMPDB_Peptide_All.csv")
DATA_DIR     = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
OUT_PATH     = DATA_DIR / "rezai_pair_graph.pkl"
LOG_PATH     = DATA_DIR / "rezai_pair_graph.log"

SOURCE_FILTER = ["2006_Rezai_1", "2006_Rezai_2"]
MERGED_LABEL  = "2006_Rezai"
PEP_LENGTH    = 6
TAU           = 0.43
PAMPA_COLUMN  = "PAMPA"   # raw PAMPA; this source isn't in the postWuXi pipeline.


@dataclass(frozen=True)
class Residue:
    family:        str
    side_chain_id: str
    stereo:        Optional[str]
    n_methyl:      Optional[bool]


# 6 unique monomer tokens used across Rezai_1+2. All alpha-AAs. Tyr(Me) is
# O-methyl tyrosine (side-chain methylation; structurally distinct from Y).
MONOMER_TABLE: dict[str, Residue] = {
    "L":       Residue("alpha_aa", "isobutyl",     "L", False),
    "dL":      Residue("alpha_aa", "isobutyl",     "D", False),
    "P":       Residue("alpha_aa", "proline_ring", "L", False),
    "dP":      Residue("alpha_aa", "proline_ring", "D", False),
    "Y":       Residue("alpha_aa", "hydroxybenzyl", "L", False),  # tyrosine (OH)
    "Tyr(Me)": Residue("alpha_aa", "methoxybenzyl", "L", False),  # O-methyl tyrosine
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
    """Position-by-position distance over equal-length sequences.

    Cyclic peptides have rotational equivalence at the structure level, but
    the HELM annotation in this dataset preserves the lab's chosen position
    numbering. Pair distance is computed without rotation-alignment search
    -- pairs across mismatched position numbering get high dis (which is
    correct: the model needs the chemistry signal at the annotation level,
    and cross-R1/R2 pairs are filtered out by the cutoff).
    """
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
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    sub = df[df.Source.isin(SOURCE_FILTER) &
             (df.Monomer_Length == PEP_LENGTH) &
             (df[PAMPA_COLUMN].notna())].copy().reset_index(drop=True)
    n_raw = len(sub)
    print(f"{SOURCE_FILTER} length-{PEP_LENGTH} PAMPA rows: {n_raw}")
    print(f"  by source: {sub.Source.value_counts().to_dict()}")

    # SUI dedup (none expected for Rezai; just be defensive)
    pampa_mean = sub.groupby("Structurally_Unique_ID")[PAMPA_COLUMN].mean()
    sub = sub.drop_duplicates("Structurally_Unique_ID", keep="first").copy()
    sub[PAMPA_COLUMN] = sub["Structurally_Unique_ID"].map(pampa_mean)
    sub = sub.reset_index(drop=True)
    if len(sub) != n_raw:
        print(f"  collapsed {n_raw - len(sub)} duplicate-SUI rows")

    # Apply the project-wide PAMPA_norm transform; the loader expects this scale.
    sub["PAMPA_norm"] = np.clip(0.5 * sub[PAMPA_COLUMN] + 3, -1, 1)

    # Track original sub-source (Rezai_1 vs Rezai_2) before re-labeling.
    sub["library_orig"] = sub["Source"]
    # The pair-graph loader keys by the source name passed to it; we use the
    # merged label so the loader sees one source called "rezai".
    sub["Source"] = MERGED_LABEL
    sub = sub.sort_values("CycPeptMPDB_ID").reset_index(drop=True)

    sequences = [ast.literal_eval(s) for s in sub.Sequence]
    all_tokens = {tok for seq in sequences for tok in seq}
    unknown = all_tokens - set(MONOMER_TABLE)
    if unknown:
        raise ValueError(
            f"unknown tokens not in MONOMER_TABLE: {sorted(unknown)}"
        )

    res_seqs   = [[MONOMER_TABLE[tok] for tok in seq] for seq in sequences]
    helm_conns = [parse_helm_connectivity(h) for h in sub.HELM]
    ids        = sub.CycPeptMPDB_ID.tolist()
    libs       = sub.library_orig.tolist()
    y_norms    = sub.PAMPA_norm.tolist()

    rows = []
    for (a, b) in combinations(range(len(sub)), 2):
        dis, breakdown = pair_dis(
            sequences[a], sequences[b], res_seqs[a], res_seqs[b]
        )
        # Match the chemistry-aware builders' field schema.
        events = breakdown  # list of {pos, axes, from_token, to_token}
        n_pos_changed = len(events)
        # Total dis counts axes, not positions. Use it as the canonical
        # 'distance' filter for the loader.
        rows.append({
            "id_i": ids[a], "id_j": ids[b],
            "dis": dis,
            "n_pos_changed": n_pos_changed,
            "events": events,
            "pampa_i": y_norms[a], "pampa_j": y_norms[b],
            "pampa_diff": y_norms[a] - y_norms[b],
            "zone": sign_zone(y_norms[a] - y_norms[b], TAU),
            "helm_connectivity": helm_conns[a],
            "library_i": libs[a], "library_j": libs[b],
        })

    pkl = pd.DataFrame(rows)
    print(f"\nTotal candidate pairs: {len(pkl)} (= C({len(sub)}, 2))")
    print(f"  dis distribution: {pkl.dis.value_counts().sort_index().to_dict()}")
    print(f"  zone (any-dis): {pkl.zone.value_counts().to_dict()}")
    print(f"  cross R1/R2 pairs: {((pkl.library_i!=pkl.library_j)).sum()}")
    cross = pkl[pkl.library_i != pkl.library_j]
    print(f"  cross R1/R2 pairs at dis<=3: {(cross.dis<=3).sum()}")
    pkl.to_pickle(OUT_PATH)
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
