"""Shared engine that builds one peptide-pair graph per literature source.

``scripts/preprocessing/build_pair_graphs.py`` defines one ``PairGraphSpec``
per source (monomer table, expected lengths, ring closures, distance
threshold) and calls ``load_source_peptides`` then ``write_pair_graph``.
Everything else lives here, so the distance rule in
docs/design/peptide-pair-distance.md is implemented exactly once.

For every unordered pair of one source's peptides, the engine:

  1. Skips the pair if the two rings close differently (their HELM
     connectivity differs).
  2. Scores the pair as the sum of per-position distances over the four
     mutation axes (``per_pos_dis``). A head-to-tail ring has no first
     residue, so for those the score is the smallest over every rotation
     of one peptide against the other (``ring_pair_dis``).
  3. Keeps the pair as an edge if that score is at most ``spec.threshold``.
     A score of 0 means the two peptides are the same and stops the build.

Train / val / test splits play no part: a source's graph is built once and
every split reuses it. The output is a pickled edge table with the columns
of ``EDGE_COLUMNS``, one row per edge, plus a plain-text summary log.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class Residue:
    """One monomer, described by its value on each of the four mutation axes.

    Each build script's monomer table maps every sequence token to a
    ``Residue``, and ``per_pos_dis`` compares two of them field by field.

    Attributes:
        main_chain_id: Main-chain unit: ``"alpha_aa"``, ``"peptoid"``,
            ``"beta_aa"``, or ``"capping"`` for an N-terminal cap such as
            acetyl. A change is recorded as a ``main_chain`` event. D/L and
            N-methyl are kept off this value: D/L is the chirality of the
            alpha carbon and the methyl is a substituent on the backbone
            nitrogen, so each has its own axis below. A peptoid keeps
            glycine's N-C-C(=O) skeleton and only moves the side chain onto
            the nitrogen, but it counts as a different main chain here, as
            it does in the literature.
        side_chain_id: Canonical key for the side-chain chemistry. Monomers
            with the same side-chain atoms share a key even when the chain
            hangs off a different backbone atom, so L-Phe and the peptoid
            Bn_Gly are both ``"benzyl"``. A change is a ``side_chain`` event.
        stereo: ``"L"`` or ``"D"`` for a chiral alpha carbon, or ``None``
            where the axis does not exist: peptoids, glycine, beta amino
            acids and caps. A change is a ``stereo`` event.
        n_methyl: Whether the backbone nitrogen carries a methyl, or ``None``
            where the axis does not exist: peptoids, whose nitrogen always
            carries the side chain, caps, and the one beta amino acid in the
            current tables (Townsend's bHph). A change is a ``methyl`` event.
        anchors_ring: Whether this residue physically anchors sequence numbering
            (e.g. Faris's Mono115 sidechain thioether bridge unit). Peptides
            containing an anchored residue are not rotated during pair comparisons.
    """
    main_chain_id: str
    side_chain_id: str
    stereo:        Optional[str]
    n_methyl:      Optional[bool]
    anchors_ring:  bool = False


@dataclass(frozen=True)
class PairGraphSpec:
    """Everything that differs between one source's graph build and another's.

    Attributes:
        source_label: Value of the ``Source`` column in the 7-sources CSV that
            selects this source's rows, e.g. ``"2021_Kelly"``.
        output_name: File stem. The build writes ``<output_name>_pair_graph.pkl``
            and ``<output_name>_pair_graph.log``.
        monomer_table: Maps every sequence token of this source to its
            ``Residue``. A token missing from the table stops the build.
        peptide_lengths: The sequence lengths this source must contain,
            counted in tokens including any cap. The build stops if the
            lengths actually present differ from this set in either direction.
        helm_by_length: Expected ring closure for each length, e.g.
            ``{6: "1:R1-6:R2", 7: "1:R1-7:R2"}``, checked on every peptide.
            ``None`` skips the check, as for Kelly, whose lariats close in
            three different ways at the same length.
        threshold: Largest pair distance kept as an edge.
    """
    source_label:    str
    output_name:     str
    monomer_table:   dict[str, Residue]
    peptide_lengths: frozenset[int]
    helm_by_length:  Optional[dict[int, str]]
    threshold:       int


# Input to ``build_pair_graph``: one row per peptide, as returned by
# ``load_source_peptides``.
#   peptide_id         CycPeptMPDB_ID, the key every downstream table uses
#   sequence           list of monomer tokens, one per position
#   helm_connectivity  bare ring closure, e.g. "1:R1-6:R2" (see parse_helm_connectivity)
#   pampa_norm         normalized permeability in [-1, 1]
PEPTIDE_COLUMNS = ("peptide_id", "sequence", "helm_connectivity", "pampa_norm")

# Output of ``build_pair_graph``: one row per edge. i and j follow the row
# order of the input table, so which peptide is i carries no meaning.
#   id_i, id_j         CycPeptMPDB_IDs of the two peptides
#   dis                pair distance: the sum of per-position distances
#   rotation           offset aligning j's numbering with i's (see ring_pair_dis);
#                      0 unless both are head-to-tail rings stored from different starts
#   n_pos_changed      number of positions that differ at all
#   events             per-position breakdown, a list of dicts (see pair_dis);
#                      "pos" counts i's positions
#   pampa_i, pampa_j   normalized permeability of each peptide
#   pampa_diff         pampa_i - pampa_j
#   helm_connectivity  the ring closure both peptides share
EDGE_COLUMNS = (
    "id_i", "id_j", "dis", "rotation", "n_pos_changed", "events", "pampa_i",
    "pampa_j", "pampa_diff", "helm_connectivity",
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
    """Build one source's pair graph and write it to disk.

    Runs ``build_pair_graph``, saves the edge table as
    ``<out_dir>/<output_name>_pair_graph.pkl`` and the summary as
    ``<out_dir>/<output_name>_pair_graph.log``, overwriting any existing
    files, and prints the summary.

    Args:
        spec: The source's build settings.
        peptides: Peptide table in the ``PEPTIDE_COLUMNS`` layout, normally
            from ``load_source_peptides``.
        provenance_lines: Lines saying where the peptides came from; copied
            into the log header.
        out_dir: Directory for the two files; created if missing.

    Returns:
        Path of the written pickle.
    """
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
    """Build one source's edge table and a plain-text summary of it.

    Checks the input before pairing anything: every sequence token must be
    in ``spec.monomer_table``, the lengths present must equal
    ``spec.peptide_lengths``, and, when ``spec.helm_by_length`` is given,
    each peptide's ring closure must match the one expected for its length.
    Then every unordered pair is compared (see ``_enumerate_edges``).

    Args:
        spec: The source's build settings.
        peptides: Peptide table in the ``PEPTIDE_COLUMNS`` layout.
        provenance_lines: Lines for the log header.

    Returns:
        The edge table, with the columns of ``EDGE_COLUMNS``, and the
        summary text that ``write_pair_graph`` saves as the log.

    Raises:
        KeyError: A column of ``PEPTIDE_COLUMNS`` is missing.
        ValueError: An input check fails, two peptides score distance 0, or
            no pair is within the threshold.
    """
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
        spec, ids, sequences, residue_seqs, helm_conns, pampas,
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
def load_source_peptides(
    csv_path: Path,
    source_label: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Read one source's peptides from the 7-sources CSV.

    Selects the rows whose ``Source`` equals ``source_label`` and converts
    them to the ``PEPTIDE_COLUMNS`` layout. The ``Sequence`` cell, stored as
    a Python list literal, becomes a list of tokens, and the ``HELM`` string
    is reduced to its bare ring closure. ``PAMPA_norm`` is used as is: the
    CSV has already clipped, rescaled and averaged it. The split columns are
    not read.

    Args:
        csv_path: The 7-sources CSV.
        source_label: Value of the ``Source`` column to select, e.g.
            ``"2021_Kelly"``.

    Returns:
        The peptide table, in CSV row order, and a one-line provenance note
        naming the CSV, for the log header.

    Raises:
        KeyError: A required column is missing from the CSV.
        ValueError: No row has this source label.
    """
    table = pd.read_csv(csv_path)
    _require_columns(
        table,
        ("Source", "CycPeptMPDB_ID", "Sequence", "HELM", "PAMPA_norm"),
        csv_path.name,
    )
    rows = table[table["Source"] == source_label].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"{csv_path.name}: no rows with Source == {source_label!r}")

    peptides = _standard_peptide_table(
        ids=rows["CycPeptMPDB_ID"],
        sequences=rows["Sequence"],
        helms=rows["HELM"],
        pampa_norm=rows["PAMPA_norm"],
    )
    provenance = [f"PAMPA source:  PAMPA_norm read from {csv_path.name}"]
    return peptides, provenance


# ---------------------------------------------------------------------------
# Distance rule (docs/design/peptide-pair-distance.md)
# ---------------------------------------------------------------------------
def per_pos_dis(rA: Residue, rB: Residue) -> tuple[int, list[str]]:
    """Distance between the two monomers at one position, and which axes changed.

    Identical monomers score 0. Otherwise:

      * Same main chain: one point per differing axis among side chain, D/L
        and N-methyl, so at most 3. D/L and N-methyl count only when both
        monomers have the axis, that is, neither value is ``None``.
      * Different main chain: one point for the main-chain change, plus one
        if the side chains also differ, so 1 or 2. D/L and N-methyl are not
        compared: they exist on only one side, and the main-chain change
        absorbs them.

    Args:
        rA: Monomer at this position in peptide A.
        rB: Monomer at this position in peptide B.

    Returns:
        ``(d, axes)``: the distance, and the names of the changed axes, drawn
        from ``"main_chain"``, ``"side_chain"``, ``"stereo"`` and ``"methyl"``.
    """
    if rA == rB:
        return 0, []

    if rA.main_chain_id != rB.main_chain_id:
        events = ["main_chain"]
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
    """Distance between two peptides of equal length, with a per-position breakdown.

    Applies ``per_pos_dis`` at every position and sums the results.

    Args:
        tokens_A: Peptide A as token strings.
        tokens_B: Peptide B as token strings.
        seq_A: Peptide A as ``Residue`` objects, aligned with ``tokens_A``.
        seq_B: Peptide B as ``Residue`` objects, aligned with ``tokens_B``.

    Returns:
        ``(total, breakdown)``. ``breakdown`` holds one dict per position that
        changed: ``{"pos": 0-based position, "axes": changed axis names,
        "from_token": token in A, "to_token": token in B}``. Tokens are kept
        as strings rather than ``Residue`` objects so the pickle loads
        without this module.

    Raises:
        ValueError: The two peptides differ in length.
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


def is_head_to_tail(helm_connectivity: str, residues: list[Residue]) -> bool:
    """Whether a peptide is a plain, unanchored head-to-tail ring.

    True when:
      1. The HELM closure joins N-terminus 1 to C-terminus L (``1:R1-L:R2``).
      2. The sequence contains no capping group (e.g. ``ac-`` in Kelly) and
         no anchoring residue (``r.anchors_ring``, e.g. ``Mono115`` in Faris),
         which physically anchor the macrocycle's numbering.
    """
    length = len(residues)
    if helm_connectivity != f"1:R1-{length}:R2":
        return False
    return not any(r.main_chain_id == "capping" or r.anchors_ring for r in residues)


def ring_pair_dis(
    tokens_A: list[str], tokens_B: list[str],
    seq_A: list[Residue], seq_B: list[Residue],
    head_to_tail: bool,
) -> tuple[int, int, list[dict]]:
    """Pair distance that respects the symmetry of the ring.

    A head-to-tail ring has no first residue: CycPeptMPDB numbers it from
    wherever the source paper started, so the same ring can be written from
    any of its L residues. For such pairs, B is rotated through all L
    starting points and the smallest ``pair_dis`` is kept. Other peptides
    are compared as stored, because an exocyclic tail, capping group, or
    sidechain bridge fixes its numbering. No reversal is tried for either:
    B read backwards is the retro peptide, with every amide bond flipped,
    which is a different molecule.

    Ties go to the smallest rotation, so a pair already best aligned as
    stored keeps rotation 0.

    Args:
        tokens_A: Peptide A as token strings.
        tokens_B: Peptide B as token strings.
        seq_A: Peptide A as ``Residue`` objects, aligned with ``tokens_A``.
        seq_B: Peptide B as ``Residue`` objects, aligned with ``tokens_B``.
        head_to_tail: Whether both peptides are head-to-tail rings (see
            ``is_head_to_tail``).

    Returns:
        ``(total, rotation, breakdown)``. Position i of A is compared with
        position ``(i + rotation) % L`` of B. ``breakdown`` is as in
        ``pair_dis``, with ``"pos"`` counting A's positions.

    Raises:
        ValueError: The two peptides differ in length.
    """
    total, breakdown = pair_dis(tokens_A, tokens_B, seq_A, seq_B)
    best = (total, 0, breakdown)
    if not head_to_tail:
        return best
    for r in range(1, len(seq_B)):
        total, breakdown = pair_dis(
            tokens_A, tokens_B[r:] + tokens_B[:r], seq_A, seq_B[r:] + seq_B[:r],
        )
        if total < best[0]:
            best = (total, r, breakdown)
    return best


def parse_helm_connectivity(helm: str) -> str:
    """Extract the bare ring closure from a HELM string.

    In ``PEPTIDE7067{...}$PEPTIDE7067,PEPTIDE7067,2:R3-10:R2$$$`` the block
    between the first and second ``$`` lists the connections, and its last
    comma-separated field, ``2:R3-10:R2``, is the closure. Each end reads
    ``position:attachment point``, with positions counted from 1 including
    any cap, and R1 = N-terminus, R2 = C-terminus, R3 = side chain. So
    ``1:R1-6:R2`` is a head-to-tail ring of six, and ``2:R3-10:R2`` is a
    lariat whose position-2 side chain closes onto the C-terminus of
    position 10.

    Assumes a single connection per peptide, which holds for every peptide
    in the 7-sources CSV.

    Raises:
        ValueError: The string has no connection block.
    """
    parts = helm.split("$")
    if len(parts) < 2:
        raise ValueError(f"no connectivity block in HELM: {helm}")
    return parts[1].split(",")[-1]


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
) -> tuple[list[dict], int, int]:
    """Compare every unordered pair of peptides and collect the edges.

    Pairs are visited as i < j in input-table order. A pair is skipped if
    the ring closures differ or its distance (``ring_pair_dis``) exceeds
    ``spec.threshold``; otherwise it becomes an edge dict with the keys of
    ``EDGE_COLUMNS``. The work grows with the square of the number of
    peptides, times the ring length for head-to-tail rings.

    Args:
        spec: The source's build settings; supplies the threshold and label.
        ids: CycPeptMPDB_ID of each peptide.
        sequences: Token list of each peptide.
        residue_seqs: ``Residue`` list of each peptide, aligned with
            ``sequences``.
        helm_conns: Bare ring closure of each peptide.
        pampas: Normalized permeability of each peptide.

    Returns:
        ``(edges, n_topology_skip, n_over_thresh)``: the edge dicts, the
        number of pairs skipped for different ring closures, and the number
        skipped for exceeding the threshold. The two counts go into the log.

    Raises:
        ValueError: Two peptides score distance 0, meaning they are the same
            peptide under the monomer table, possibly written from different
            starting residues.
    """
    edges: list[dict] = []
    n_topology_skip = 0
    n_over_thresh = 0
    n_pep = len(ids)
    head_to_tail = [
        is_head_to_tail(h, r)
        for h, r in zip(helm_conns, residue_seqs)
    ]
    for i in range(n_pep):
        for j in range(i + 1, n_pep):
            if helm_conns[i] != helm_conns[j]:
                n_topology_skip += 1
                continue
            d, rotation, breakdown = ring_pair_dis(
                sequences[i], sequences[j], residue_seqs[i], residue_seqs[j],
                head_to_tail[i] and head_to_tail[j],
            )
            if d > spec.threshold:
                n_over_thresh += 1
                continue
            if d == 0:
                raise ValueError(
                    f"{spec.source_label}: duplicate peptide at indices {i}, {j} "
                    f"(ids {ids[i]}, {ids[j]}, rotation {rotation})"
                )
            diff = pampas[i] - pampas[j]
            edges.append({
                "id_i":              ids[i],
                "id_j":              ids[j],
                "dis":               d,
                "rotation":          rotation,
                "n_pos_changed":     len(breakdown),
                "events":            breakdown,
                "pampa_i":           pampas[i],
                "pampa_j":           pampas[j],
                "pampa_diff":        diff,
                "helm_connectivity": helm_conns[i],
            })
    return edges, n_topology_skip, n_over_thresh


def _standard_peptide_table(
    ids: pd.Series,
    sequences: pd.Series,
    helms: pd.Series,
    pampa_norm: pd.Series,
) -> pd.DataFrame:
    """Assemble the ``PEPTIDE_COLUMNS`` table from raw CSV columns.

    Casts IDs to int and permeabilities to float, parses each sequence
    string, a Python list literal, into a list of tokens, and reduces each
    HELM string to its bare ring closure with ``parse_helm_connectivity``.
    """
    return pd.DataFrame({
        "peptide_id":        [int(p) for p in ids],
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
    """Write the plain-text summary that ``write_pair_graph`` saves as the log.

    Lists the provenance lines and threshold, then counts peptides, all
    unordered pairs, pairs skipped for different ring closures, pairs
    skipped for distance, edges, and edges that needed a ring rotation to
    align. Edges are then broken down by distance,
    by number of changed positions, and, for single-position edges, by
    distance again.
    """
    title = f"{spec.source_label} peptide-pair graph"
    lines = [
        title,
        "=" * len(title),
        "Distance rule: docs/design/peptide-pair-distance.md",
        *provenance_lines,
        f"Threshold:     dis <= {spec.threshold}",
        "",
        f"Peptides:                     {n_peptides}",
        f"All unordered pairs:          {n_peptides * (n_peptides - 1) // 2}",
        f"Skipped (different topology): {n_topology_skip}",
        f"Skipped (dis > {spec.threshold}):           {n_over_thresh}",
        f"Edges (dis <= {spec.threshold}):            {len(df_edges)}",
        f"  aligned by ring rotation:   {(df_edges['rotation'] != 0).sum()}",
        "",
        "By dis:",
    ]
    for d in sorted(df_edges["dis"].unique()):
        lines.append(f"  dis = {d}: {(df_edges['dis'] == d).sum()}")

    lines += ["", "By n_pos_changed:"]
    for n in sorted(df_edges["n_pos_changed"].unique()):
        lines.append(f"  n_pos_changed = {n}: {(df_edges['n_pos_changed'] == n).sum()}")

    h1 = df_edges[df_edges["n_pos_changed"] == 1]
    lines += ["", f"Hamming-1 subset: {len(h1)} pairs", "  by dis:"]
    for d in sorted(h1["dis"].unique()):
        lines.append(f"    dis = {d}: {(h1['dis'] == d).sum()}")
    return "\n".join(lines)


def _require_columns(table: pd.DataFrame, columns: tuple[str, ...], where: str) -> None:
    """Raise ``KeyError`` naming every column of ``columns`` absent from ``table``.

    ``where`` names the table in the error message.
    """
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise KeyError(f"{where}: missing required column(s) {missing}")
