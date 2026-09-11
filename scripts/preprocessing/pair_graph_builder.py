"""Shared engine for the per-source peptide-pair graphs.

Implements the distance rule documented in
docs/design/peptide-pair-distance.md exactly once. Each
``scripts/preprocessing/build_<source>_pair_graph.py`` supplies only a
``PairGraphSpec`` (monomer table, library rule, allowed lengths) plus the
input CSV, and the engine does the rest. For every unordered pair (i, j)
of one source's peptides it:

  1. Rejects the pair if the HELM ring connectivity differs.
  2. Computes dis(A, B) = sum over positions of the per-position distance.
  3. Emits an edge if dis <= spec.threshold. dis == 0 means a duplicate
     sequence and raises.

``load_split_csv_peptides`` reads one source's rows from the canonical
7-sources CSV, which already carries ``PAMPA_norm`` (clip raw PAMPA to
[-8, -4], rescale to [-1, +1]; repeat measurements averaged by
``generate_7sources_csv.py``), and returns the ``PEPTIDE_COLUMNS`` layout
that ``build_pair_graph`` consumes.

Edge schema, in column order:
    id_i, id_j, dis, n_pos_changed, events, pampa_i, pampa_j, pampa_diff,
    zone, helm_connectivity, library_i, library_j
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import pandas as pd


@dataclass(frozen=True)
class Residue:
    """One monomer's position on the four mutation axes."""
    family:        str             # alpha_aa | peptoid | beta_aa | capping
    side_chain_id: str             # canonical chemistry key; same atoms => same id
    stereo:        Optional[str]   # "L" | "D" | None when the axis is absent
    n_methyl:      Optional[bool]  # True | False | None when the axis is absent


@dataclass(frozen=True)
class PairGraphSpec:
    """Everything that differs between one source's builder and another's."""
    source_label:    str                        # value of the ``Source`` column, e.g. "2021_Kelly"
    output_name:     str                        # writes <output_name>_pair_graph.pkl and .log
    monomer_table:   dict[str, Residue]
    peptide_lengths: frozenset[int]             # the set of sequence lengths the source must have
    library_of:      Callable[[str, int], str]  # (original name, sequence length) -> library label
    helm_by_length:  Optional[dict[int, str]]   # expected ring closure per length; None skips the check
    threshold:       int                        # keep edges with dis <= threshold
    tau:             float                      # |pampa_diff| > tau separates POS / NEG from HARD


PEPTIDE_COLUMNS = ("peptide_id", "name", "sequence", "helm_connectivity", "pampa_norm")
EDGE_COLUMNS = (
    "id_i", "id_j", "dis", "n_pos_changed", "events", "pampa_i", "pampa_j",
    "pampa_diff", "zone", "helm_connectivity", "library_i", "library_j",
)


# ---------------------------------------------------------------------------
# Build + write
# ---------------------------------------------------------------------------
def write_pair_graph(
    spec: PairGraphSpec,
    peptides: pd.DataFrame,
    provenance_lines: list[str],
    out_dir: Path,
) -> Path:
    """Build the graph, write ``<name>_pair_graph.pkl`` and ``.log`` into ``out_dir``."""
    edges, log = build_pair_graph(spec, peptides, provenance_lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = out_dir / f"{spec.output_name}_pair_graph.pkl"
    edges.to_pickle(pkl_path)
    (out_dir / f"{spec.output_name}_pair_graph.log").write_text(log + "\n")
    print(log)
    print(f"saved {pkl_path}")
    return pkl_path


def build_pair_graph(
    spec: PairGraphSpec,
    peptides: pd.DataFrame,
    provenance_lines: list[str],
) -> tuple[pd.DataFrame, str]:
    """All-pairs edge table for one source plus a human-readable summary log."""
    _require_columns(peptides, PEPTIDE_COLUMNS, "peptides")

    sequences = [list(seq) for seq in peptides["sequence"]]
    unknown = {tok for seq in sequences for tok in seq} - set(spec.monomer_table)
    if unknown:
        raise ValueError(
            f"{spec.source_label}: tokens not in monomer table: {sorted(unknown)}"
        )
    lengths = {len(seq) for seq in sequences}
    if lengths != set(spec.peptide_lengths):
        raise ValueError(
            f"{spec.source_label}: sequence lengths {sorted(lengths)} != "
            f"expected {sorted(spec.peptide_lengths)}"
        )

    residue_seqs = [[spec.monomer_table[tok] for tok in seq] for seq in sequences]
    helm_conns   = [str(h) for h in peptides["helm_connectivity"]]
    ids          = [int(p) for p in peptides["peptide_id"]]
    pampas       = [float(p) for p in peptides["pampa_norm"]]
    libraries    = [
        spec.library_of(str(name), len(seq))
        for name, seq in zip(peptides["name"], sequences)
    ]

    if spec.helm_by_length is not None:
        bad = [
            (ids[k], len(sequences[k]), helm_conns[k])
            for k in range(len(ids))
            if helm_conns[k] != spec.helm_by_length[len(sequences[k])]
        ]
        if bad:
            raise ValueError(
                f"{spec.source_label}: HELM/length mismatch in {len(bad)} rows; first: {bad[0]}"
            )

    edges, n_topology_skip, n_over_thresh = _enumerate_edges(
        spec, ids, sequences, residue_seqs, helm_conns, pampas, libraries,
    )
    if not edges:
        raise ValueError(f"{spec.source_label}: no pair passed the dis <= {spec.threshold} filter")
    df_edges = pd.DataFrame(edges, columns=list(EDGE_COLUMNS))

    log = _summary_log(
        spec, df_edges, provenance_lines,
        n_peptides=len(ids), n_topology_skip=n_topology_skip, n_over_thresh=n_over_thresh,
    )
    return df_edges, log


# ---------------------------------------------------------------------------
# Peptide-table loader (returns the PEPTIDE_COLUMNS layout)
# ---------------------------------------------------------------------------
def load_split_csv_peptides(
    csv_path: Path,
    source_label: str,
) -> tuple[pd.DataFrame, list[str]]:
    """One source's rows of the canonical split CSV, which already has ``PAMPA_norm``."""
    table = pd.read_csv(csv_path)
    _require_columns(
        table,
        ("Source", "CycPeptMPDB_ID", "Original_Name_in_Source_Literature",
         "Sequence", "HELM", "PAMPA_norm"),
        csv_path.name,
    )
    rows = table[table["Source"] == source_label].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"{csv_path.name}: no rows with Source == {source_label!r}")

    peptides = _standard_peptide_table(
        ids=rows["CycPeptMPDB_ID"],
        names=rows["Original_Name_in_Source_Literature"],
        sequences=rows["Sequence"],
        helms=rows["HELM"],
        pampa_norm=rows["PAMPA_norm"],
    )
    provenance = [f"PAMPA source:  PAMPA_norm read from {csv_path.name}"]
    return peptides, provenance


# ---------------------------------------------------------------------------
# Library-label rules shared by more than one source
# ---------------------------------------------------------------------------
def constant_library(label: str) -> Callable[[str, int], str]:
    """Library rule for sources with a single library: every peptide gets ``label``."""
    def library_of(name: str, length: int) -> str:
        return label
    return library_of


def regex_library(pattern: str, source_label: str) -> Callable[[str, int], str]:
    """Library rule that returns group 1 of ``pattern`` matched at the start of the name."""
    name_re = re.compile(pattern)

    def library_of(name: str, length: int) -> str:
        m = name_re.match(name)
        if m is None:
            raise ValueError(f"cannot parse {source_label} library from name: {name!r}")
        return m.group(1)
    return library_of


# ---------------------------------------------------------------------------
# Distance rule (docs/design/peptide-pair-distance.md)
# ---------------------------------------------------------------------------
def per_pos_dis(rA: Residue, rB: Residue) -> tuple[int, list[str]]:
    """Per-position distance plus the list of axes that changed.

    Returns (d, events) where d is in {0, 1, 2, 3} and events lists the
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


def pair_dis(
    tokens_A: list[str], tokens_B: list[str],
    seq_A: list[Residue], seq_B: list[Residue],
) -> tuple[int, list[dict]]:
    """Total pair distance plus per-position event breakdown.

    Breakdown rows store the original token strings (``from_token``,
    ``to_token``) rather than ``Residue`` instances, so the pickle loads
    without this module on hand.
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


def parse_helm_connectivity(helm: str) -> str:
    """Bare ring-closure spec (e.g. '1:R1-6:R2') from a HELM string.

    The connectivity block looks like 'PEPTIDE7067,PEPTIDE7067,2:R3-10:R2';
    the trailing token after the last comma is the bare spec.
    """
    parts = helm.split("$")
    if len(parts) < 2:
        raise ValueError(f"no connectivity block in HELM: {helm}")
    return parts[1].split(",")[-1]


def sign_zone(diff: float, tau: float) -> str:
    if diff > tau:
        return "POS"
    if diff < -tau:
        return "NEG"
    return "HARD"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _enumerate_edges(
    spec: PairGraphSpec,
    ids: list[int],
    sequences: list[list[str]],
    residue_seqs: list[list[Residue]],
    helm_conns: list[str],
    pampas: list[float],
    libraries: list[str],
) -> tuple[list[dict], int, int]:
    """All unordered pairs i < j; returns (edges, n_topology_skip, n_over_thresh)."""
    edges: list[dict] = []
    n_topology_skip = 0
    n_over_thresh = 0
    n_pep = len(ids)
    for i in range(n_pep):
        for j in range(i + 1, n_pep):
            if helm_conns[i] != helm_conns[j]:
                n_topology_skip += 1
                continue
            d, breakdown = pair_dis(sequences[i], sequences[j], residue_seqs[i], residue_seqs[j])
            if d > spec.threshold:
                n_over_thresh += 1
                continue
            if d == 0:
                raise ValueError(
                    f"{spec.source_label}: duplicate sequence at indices {i}, {j} "
                    f"(ids {ids[i]}, {ids[j]})"
                )
            diff = pampas[i] - pampas[j]
            edges.append({
                "id_i":              ids[i],
                "id_j":              ids[j],
                "dis":               d,
                "n_pos_changed":     len(breakdown),
                "events":            breakdown,
                "pampa_i":           pampas[i],
                "pampa_j":           pampas[j],
                "pampa_diff":        diff,
                "zone":              sign_zone(diff, spec.tau),
                "helm_connectivity": helm_conns[i],
                "library_i":         libraries[i],
                "library_j":         libraries[j],
            })
    return edges, n_topology_skip, n_over_thresh


def _standard_peptide_table(
    ids: pd.Series,
    names: pd.Series,
    sequences: pd.Series,
    helms: pd.Series,
    pampa_norm: pd.Series,
) -> pd.DataFrame:
    """Assemble the PEPTIDE_COLUMNS frame: parsed token lists and bare HELM ring closures."""
    return pd.DataFrame({
        "peptide_id":        [int(p) for p in ids],
        "name":              [str(n) for n in names],
        "sequence":          [ast.literal_eval(s) for s in sequences],
        "helm_connectivity": [parse_helm_connectivity(h) for h in helms],
        "pampa_norm":        [float(y) for y in pampa_norm],
    })


def _summary_log(
    spec: PairGraphSpec,
    df_edges: pd.DataFrame,
    provenance_lines: list[str],
    n_peptides: int,
    n_topology_skip: int,
    n_over_thresh: int,
) -> str:
    title = f"{spec.source_label} peptide-pair graph"
    lines = [
        title,
        "=" * len(title),
        "Distance rule: docs/design/peptide-pair-distance.md",
        *provenance_lines,
        f"Threshold:     dis <= {spec.threshold}",
        f"Zone tau:      |pampa_diff| > {spec.tau}",
        "",
        f"Peptides:                     {n_peptides}",
        f"All unordered pairs:          {n_peptides * (n_peptides - 1) // 2}",
        f"Skipped (different topology): {n_topology_skip}",
        f"Skipped (dis > {spec.threshold}):           {n_over_thresh}",
        f"Edges (dis <= {spec.threshold}):            {len(df_edges)}",
        "",
        "By dis:",
    ]
    for d in sorted(df_edges["dis"].unique()):
        lines.append(f"  dis = {d}: {(df_edges['dis'] == d).sum()}")

    lines += ["", "By n_pos_changed:"]
    for n in sorted(df_edges["n_pos_changed"].unique()):
        lines.append(f"  n_pos_changed = {n}: {(df_edges['n_pos_changed'] == n).sum()}")

    lines += ["", f"By zone (tau={spec.tau}):"]
    for z, c in df_edges["zone"].value_counts().items():
        lines.append(f"  {z}: {c}")

    lines += ["", "By library pair:"]
    lib_pairs = [
        tuple(sorted((a, b))) for a, b in zip(df_edges["library_i"], df_edges["library_j"])
    ]
    for lp, c in pd.Series(lib_pairs).value_counts().items():
        lines.append(f"  {lp[0]} <-> {lp[1]}: {c}")

    h1 = df_edges[df_edges["n_pos_changed"] == 1]
    lines += ["", f"Hamming-1 subset: {len(h1)} pairs", "  by dis:"]
    for d in sorted(h1["dis"].unique()):
        lines.append(f"    dis = {d}: {(h1['dis'] == d).sum()}")
    return "\n".join(lines)


def _require_columns(table: pd.DataFrame, columns: tuple[str, ...], where: str) -> None:
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise KeyError(f"{where}: missing required column(s) {missing}")
