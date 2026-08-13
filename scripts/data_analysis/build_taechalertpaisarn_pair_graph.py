"""Build the Taechalertpaisarn peptide-pair graph.

Implements the distance rule documented in
docs/design/peptide-pair-distance.md. All 52 Taechalertpaisarn length-6
PAMPA peptides are head-to-tail amide cyclic (HELM connectivity
1:R1-6:R2).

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

Output: taechalertpaisarn_pair_graph.pkl + .log under
/home/liuw/GitHub/Data/CycPeptMPDB_4D.
"""

import ast
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

_REPO_ROOT   = Path(__file__).resolve().parent.parent.parent

INPUT_CSV    = _REPO_ROOT / "data" / "CycPeptMPDB_Peptide_All.csv"
DATA_DIR     = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
OUT_PATH     = DATA_DIR / "taechalertpaisarn_pair_graph.pkl"
LOG_PATH     = DATA_DIR / "taechalertpaisarn_pair_graph.log"

SOURCE_NAME  = "2022_Taechalertpaisarn"
LIBRARY      = "Taechalertpaisarn"
PEP_LENGTH   = 6
THRESHOLD    = 3
TAU          = 0.43
# Raw PAMPA is read, then converted to the project's [-1, 1] PAMPA_norm scale
# below. This source is not in CycPeptMPDB-4D_postWuXi.csv, so the column has
# to be derived rather than read — but the edges MUST carry the normalised
# value, because TAU, the clamp test (|PAMPA_norm| == 1) and the significance
# loss all assume that scale.
PAMPA_COLUMN  = "PAMPA"
PAMPA_CLIP_LO = -8.0
PAMPA_CLIP_HI = -4.0


@dataclass(frozen=True)
class Residue:
    family:        str
    side_chain_id: str
    stereo:        Optional[str]
    n_methyl:      Optional[bool]


# 17 unique monomer tokens used across 52 Taechalertpaisarn length-6 peptides.
# Standard alpha-amino acids inherit conventions from the Wang/Naylor/Furukawa
# tables. Specialty residues (Pye, Gln/Asn amide variants) sourced from the
# Taechalertpaisarn 2022 SI -- they are NOT pyridyl-alanines, they are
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


def pampa_norm(raw: pd.Series, clip_lo: float, clip_hi: float) -> pd.Series:
    """Clip raw PAMPA to [clip_lo, clip_hi], then rescale linearly to [-1, +1].

    The project-wide target transform. Clipping the INPUT (not the output) is
    the form the pool builder uses; for a linear monotone map the two agree,
    but this is the one that is written down.
    """
    clipped = raw.clip(lower=clip_lo, upper=clip_hi)
    return 2.0 * (clipped - clip_lo) / (clip_hi - clip_lo) - 1.0


def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    sub = df[(df.Source == SOURCE_NAME) &
             (df.Monomer_Length == PEP_LENGTH) &
             (df[PAMPA_COLUMN].notna())].copy().reset_index(drop=True)
    n_raw = len(sub)
    print(f"{SOURCE_NAME} length-{PEP_LENGTH} PAMPA rows: {n_raw}")

    # Collapse intra-source duplicates (same Structurally_Unique_ID) by
    # averaging PAMPA. Two SUI pairs in Taechalertpaisarn length-6 share
    # name+sequence+SMILES with PAMPA differing by ~0.05 log -- repeat
    # measurements; averaging is the honest combination.
    pampa_mean = sub.groupby('Structurally_Unique_ID')[PAMPA_COLUMN].mean()
    sub = sub.drop_duplicates('Structurally_Unique_ID', keep='first').copy()
    sub[PAMPA_COLUMN] = sub['Structurally_Unique_ID'].map(pampa_mean)
    sub = sub.reset_index(drop=True)
    n_pep = len(sub)
    n_collapsed = n_raw - n_pep
    print(f"  after SUI averaging: {n_pep} peptides ({n_collapsed} duplicate rows collapsed)")

    sub["PAMPA_norm"] = pampa_norm(sub[PAMPA_COLUMN], PAMPA_CLIP_LO, PAMPA_CLIP_HI)
    n_lo = int((sub.PAMPA_norm <= -1.0).sum())
    n_hi = int((sub.PAMPA_norm >= 1.0).sum())
    print(f"  clamped: {n_lo} at -1 (below PAMPA {PAMPA_CLIP_LO}), "
          f"{n_hi} at +1 (above {PAMPA_CLIP_HI})")

    sub = sub.sort_values("ID").reset_index(drop=True)
    sequences = [ast.literal_eval(s) for s in sub.Sequence]
    all_tokens = {tok for seq in sequences for tok in seq}
    unknown = all_tokens - set(MONOMER_TABLE)
    if unknown:
        raise ValueError(
            f"unknown tokens not in MONOMER_TABLE: {sorted(unknown)}"
        )

    res_seqs   = [[MONOMER_TABLE[tok] for tok in seq] for seq in sequences]
    helm_conns = [parse_helm_connectivity(h) for h in sub.HELM]
    ids        = sub.ID.tolist()
    pampas     = sub.PAMPA_norm.tolist()

    if {len(s) for s in res_seqs} != {PEP_LENGTH}:
        raise ValueError(
            f"{SOURCE_NAME} sequences not all length {PEP_LENGTH}"
        )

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
                raise ValueError(
                    f"duplicate sequence at {i},{j} (ids {ids[i]},{ids[j]})"
                )
            diff = pampas[i] - pampas[j]
            edges.append({
                "id_i": ids[i], "id_j": ids[j],
                "dis":  d, "n_pos_changed": len(breakdown), "events": breakdown,
                "pampa_i": pampas[i], "pampa_j": pampas[j], "pampa_diff": diff,
                "zone": sign_zone(diff, TAU),
                "helm_connectivity": helm_conns[i],
                "library_i": LIBRARY, "library_j": LIBRARY,
            })

    df_edges = pd.DataFrame(edges)
    OUT_PATH.write_bytes(pickle.dumps(df_edges))

    log_lines = [
        f"{SOURCE_NAME} peptide-pair graph (length-{PEP_LENGTH})",
        f"{'=' * (40 + len(SOURCE_NAME))}",
        f"Distance rule: docs/design/peptide-pair-distance.md",
        f"PAMPA source:  PAMPA_norm derived from raw {PAMPA_COLUMN} in {INPUT_CSV.name}",
        f"               clip to [{PAMPA_CLIP_LO}, {PAMPA_CLIP_HI}] -> rescale to [-1, 1]",
        f"               clipped peptides KEPT (clip graph)",
        f"Threshold:     dis <= {THRESHOLD}",
        f"Zone tau:      |pampa_diff| > {TAU}",
        "",
        f"Raw PAMPA rows:               {n_raw}",
        f"SUI-collapsed peptides:       {n_pep} ({n_collapsed} duplicate rows averaged)",
        f"Clamped at -1 / +1:           {n_lo} / {n_hi}",
        f"All ordered pairs:            {n_pep*(n_pep-1)//2}",
        f"Skipped (different topology): {n_topology_skip}",
        f"Skipped (dis > {THRESHOLD}):           {n_over_thresh}",
        f"Edges (dis <= {THRESHOLD}):            {len(df_edges)}",
        "",
        "By dis:",
    ]
    if len(df_edges) > 0:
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
