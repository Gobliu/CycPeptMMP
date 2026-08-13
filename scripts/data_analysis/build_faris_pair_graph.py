"""Build the Faris peptide-pair graph.

Implements the distance rule documented in
docs/design/peptide-pair-distance.md. All 234 Faris length-9 PAMPA
peptides are head-to-tail amide cyclic (HELM connectivity 1:R1-9:R2).

Monomer chemistry sourced from Faris et al. 2024. The library is a
stereochemistry / N-alkylation scan over a length-9 macrocycle, so the
tokens split into two families:

  alpha-amino acids   L / dL, Abu / dAbu, Nva / dNva, P / dP, Cha, and the
                      N-methylated meA, Me_dA, Me_Abu, Me_Nva. Stereo and
                      N-methyl vary at the scanned positions.
  peptoids            Sar, Et_Gly, Pr_Gly, iBu_Gly — N-substituted
                      glycines. The C-alpha carries no side chain, so what
                      distinguishes them is the N-substituent, recorded in
                      ``side_chain_id``. They have no stereocentre, hence
                      ``stereo=None``, and ``n_methyl=None`` because the
                      alpha-AA N-methyl axis does not apply (the nitrogen
                      is substituted by definition).

``Mono115`` is an opaque CycPeptMPDB monomer id, and this builder does not
resolve its structure. It does not need to: the token sits at position 8 in
all 234 peptides and appears exactly once each, so it only ever compares
against itself and contributes 0 to every pair distance. Its table entry
exists so the token lookup does not fail; changing its chemistry would not
move a single edge.

PAMPA_norm is computed here rather than read, because these peptides are
not in ``CycPeptMPDB-4D_postWuXi.csv``. The transform is the project's
clip-then-rescale (see ``add_pampa_norm`` in mmp_cyclic_pept's
build_multisource_pool_csv.py, and src/censored_loss.py): clip raw PAMPA to
[-8, -4], then map linearly onto [-1, +1]. Peptides beyond the assay limits
are KEPT at the clamp value, matching the clip pair graphs of the other five
sources — 38 of the 234 sit at the -1 floor, and those censored edges are
what ``loss.kind: significance_bce`` consumes.

Output: faris_pair_graph.pkl + .log under /home/liuw/GitHub/Data/CycPeptMPDB_4D.
"""

import ast
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

INPUT_CSV = _REPO_ROOT / "data" / "CycPeptMPDB_Peptide_All.csv"
DATA_DIR  = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
OUT_PATH  = DATA_DIR / "faris_pair_graph.pkl"
LOG_PATH  = DATA_DIR / "faris_pair_graph.log"

SOURCE_NAME  = "2024_Faris"
LIBRARY      = "Faris"
PEP_LENGTH   = 9
THRESHOLD    = 3
TAU          = 0.43
PAMPA_COLUMN = "PAMPA"        # raw; PAMPA_norm is derived below
PAMPA_CLIP_LO = -8.0
PAMPA_CLIP_HI = -4.0


@dataclass(frozen=True)
class Residue:
    family:        str
    side_chain_id: str
    stereo:        Optional[str]
    n_methyl:      Optional[bool]


# 18 unique monomer tokens across the 234 Faris length-9 peptides.
MONOMER_TABLE: dict[str, Residue] = {
    # alpha-amino acids — stereo and N-methyl are the scanned axes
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
    # peptoids — N-substituted glycines; the substituent is the identity
    "Sar":     Residue("peptoid", "methyl",   None, None),
    "Et_Gly":  Residue("peptoid", "ethyl",    None, None),
    "Pr_Gly":  Residue("peptoid", "n_propyl", None, None),
    "iBu_Gly": Residue("peptoid", "isobutyl", None, None),
    # constant at position 8 in every peptide — see the module docstring
    "Mono115": Residue("peptoid", "mono_115", None, None),
}


# ---------------------------------------------------------------------------
# Distance rule
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def main() -> None:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    sub = df[(df.Source == SOURCE_NAME) &
             (df.Monomer_Length == PEP_LENGTH) &
             (df[PAMPA_COLUMN].notna())].copy().reset_index(drop=True)
    n_raw = len(sub)
    print(f"{SOURCE_NAME} length-{PEP_LENGTH} PAMPA rows: {n_raw}")

    # Collapse intra-source duplicates (same Structurally_Unique_ID) by
    # averaging raw PAMPA, matching the other per-source builders.
    pampa_mean = sub.groupby("Structurally_Unique_ID")[PAMPA_COLUMN].mean()
    sub = sub.drop_duplicates("Structurally_Unique_ID", keep="first").copy()
    sub[PAMPA_COLUMN] = sub["Structurally_Unique_ID"].map(pampa_mean)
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
        raise ValueError(f"unknown tokens not in MONOMER_TABLE: {sorted(unknown)}")

    res_seqs   = [[MONOMER_TABLE[tok] for tok in seq] for seq in sequences]
    helm_conns = [parse_helm_connectivity(h) for h in sub.HELM]
    ids        = sub.ID.tolist()
    y_norms    = sub.PAMPA_norm.tolist()

    if {len(s) for s in res_seqs} != {PEP_LENGTH}:
        raise ValueError(f"{SOURCE_NAME} sequences not all length {PEP_LENGTH}")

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
            diff = y_norms[i] - y_norms[j]
            edges.append({
                "id_i": ids[i], "id_j": ids[j],
                "dis":  d, "n_pos_changed": len(breakdown), "events": breakdown,
                "pampa_i": y_norms[i], "pampa_j": y_norms[j], "pampa_diff": diff,
                "zone": sign_zone(diff, TAU),
                "helm_connectivity": helm_conns[i],
                "library_i": LIBRARY, "library_j": LIBRARY,
            })

    df_edges = pd.DataFrame(edges)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_bytes(pickle.dumps(df_edges))
    LOG_PATH.write_text(_build_log(df_edges, n_raw, n_pep, n_collapsed,
                                   n_lo, n_hi, n_topology_skip, n_over_thresh) + "\n")
    print(LOG_PATH.read_text())
    print(f"saved {OUT_PATH}")


def _build_log(df_edges, n_raw, n_pep, n_collapsed, n_lo, n_hi,
               n_topology_skip, n_over_thresh) -> str:
    lines = [
        f"{SOURCE_NAME} peptide-pair graph (length-{PEP_LENGTH})",
        "=" * (40 + len(SOURCE_NAME)),
        "Distance rule: docs/design/peptide-pair-distance.md",
        f"PAMPA source:  PAMPA_norm derived from raw {PAMPA_COLUMN} in "
        f"{INPUT_CSV.name}",
        f"               clip to [{PAMPA_CLIP_LO}, {PAMPA_CLIP_HI}] -> rescale to [-1, 1]",
        f"               clipped peptides KEPT (clip graph)",
        f"Threshold:     dis <= {THRESHOLD}",
        f"Zone tau:      |pampa_diff| > {TAU}",
        "",
        f"Raw PAMPA rows:               {n_raw}",
        f"SUI-collapsed peptides:       {n_pep} ({n_collapsed} duplicate rows averaged)",
        f"Clamped at -1 / +1:           {n_lo} / {n_hi}",
        f"All ordered pairs:            {n_pep * (n_pep - 1) // 2}",
        f"Skipped (different topology): {n_topology_skip}",
        f"Skipped (dis > {THRESHOLD}):           {n_over_thresh}",
        f"Edges (dis <= {THRESHOLD}):            {len(df_edges)}",
        "",
        "By dis:",
    ]
    if len(df_edges) == 0:
        return "\n".join(lines)
    for d in sorted(df_edges.dis.unique()):
        lines.append(f"  dis = {d}: {(df_edges.dis == d).sum()}")
    lines += ["", "By n_pos_changed:"]
    for n in sorted(df_edges.n_pos_changed.unique()):
        lines.append(f"  n_pos_changed = {n}: {(df_edges.n_pos_changed == n).sum()}")
    lines += ["", f"By zone (tau={TAU}):"]
    for z, c in df_edges.zone.value_counts().items():
        lines.append(f"  {z}: {c}")
    h1 = df_edges[df_edges.n_pos_changed == 1]
    axis_counts: dict[str, int] = {}
    for ev in h1.events:
        axes = ev[0]["axes"]
        if len(axes) == 1:
            axis_counts[axes[0]] = axis_counts.get(axes[0], 0) + 1
    lines += ["", f"Hamming-1 subset: {len(h1)} pairs", "dist=1 single-axis breakdown:"]
    for ax, c in sorted(axis_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {ax}: {c}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
