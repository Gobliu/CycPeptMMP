"""Compute Morgan-count Tanimoto similarity for every edge in the pair graphs.

One output file per source, written alongside the graph it mirrors:

    <source>_pair_graph.pkl   ->   <source>_pair_tanimoto.pkl  +  .log

The pickle is a DataFrame of ``id_i, id_j, tanimoto`` in the same row order as
the graph, so it joins on ``(id_i, id_j)`` or concatenates positionally. It is
kept OUT of the graph pickle deliberately: those files are read by every
trained run and by inference, ``load_edge_pools`` concatenates all seven and
would fail on any schema mismatch between them, and a similarity column would
have to be added to all seven at once or none. A side file has the same read
cost and cannot break a run.

Fingerprint settings
--------------------
``radius=3``            RDKit's own default. Note the field convention ECFP4 is
                        radius 2 — neither is "the" default, so it is stated.
``includeChirality``    These libraries are largely stereochemistry scans:
                        7,678 of the 17,487 single-edit pairs are pure D/L
                        inversions. Without chirality those pairs are Tanimoto
                        1.0 — literally invisible.
``GetCountFingerprint`` Counts, not bits. A binary fingerprint records whether
                        an environment is present, not how often, and these
                        libraries are positional scans over a small monomer
                        alphabet, so the SET of environments barely varies while
                        the COUNTS do. Measured on Kelly 6848 vs 6830, a single
                        D/L inversion: bit vectors differ in 2 of 111 positions
                        (Tanimoto 0.982) while 18 environments differ in
                        multiplicity (0.926). The binary form understated an
                        ordinary edit tenfold.
``fpSize=8192``         Folding collides distinct environments onto shared
                        slots, which biases similarity UPWARD — and these pairs
                        are near-identical, so the signal is a few features
                        against a large shared background. At ~110 nonzero
                        features per peptide against 8192 slots collisions are
                        rare; on the pair above, folded and unfolded counts
                        agree exactly. The log reports how far the folded
                        values drift from unfolded on a sample, so the choice
                        stays checkable rather than assumed.
"""

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import DATA_DIR, SOURCE_NAMES, SPLIT_CSV


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------
def pair_tanimoto_build(
    *,
    graph_dir: pathlib.Path,
    sources: tuple[str, ...],
    peptide_csv: pathlib.Path,
    radius: int,
    fp_size: int,
    fold_check_n: int,
) -> None:
    """Write ``<source>_pair_tanimoto.pkl`` + ``.log`` for each source."""
    smiles = _smiles_by_id(peptide_csv)
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=fp_size, includeChirality=True
    )
    sparse_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, includeChirality=True
    )

    for source in sources:
        graph_pkl = graph_dir / f"{source}_pair_graph.pkl"
        edges = pd.read_pickle(graph_pkl)
        pids = sorted(set(edges.id_i) | set(edges.id_j))
        fps = _fingerprints(pids, smiles, gen)

        sim = np.array([
            DataStructs.TanimotoSimilarity(fps[i], fps[j])
            for i, j in zip(edges.id_i, edges.id_j)
        ])
        out = pd.DataFrame({
            "id_i": edges.id_i.values,
            "id_j": edges.id_j.values,
            "tanimoto": sim,
        })
        out_pkl = graph_dir / f"{source}_pair_tanimoto.pkl"
        out.to_pickle(out_pkl)

        drift = _folding_drift(edges, pids, smiles, sparse_gen, sim, fold_check_n)
        log = _build_log(source, graph_pkl, edges, pids, sim, radius, fp_size, drift)
        (graph_dir / f"{source}_pair_tanimoto.log").write_text(log + "\n")
        print(log)
        print()


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------
def _fingerprints(pids, smiles: dict[int, str], gen) -> dict:
    """One count fingerprint per peptide — computed once, reused across edges."""
    missing = [p for p in pids if p not in smiles]
    if missing:
        raise KeyError(
            f"{len(missing)} peptide ids in the graph have no SMILES in the "
            f"peptide table, e.g. {missing[:5]}"
        )
    fps = {}
    for p in pids:
        mol = Chem.MolFromSmiles(smiles[p])
        if mol is None:
            raise ValueError(f"SMILES failed to parse for peptide id {p}")
        fps[p] = gen.GetCountFingerprint(mol)
    return fps


def _folding_drift(edges, pids, smiles, sparse_gen, folded_sim, n_check) -> dict:
    """How far the folded values sit from unfolded counts, on a sample of edges.

    Folding is the only approximation in the pipeline; this makes its size a
    reported number rather than an assumption. Sampling is deterministic (first
    ``n_check`` edges) so the log is reproducible.
    """
    k = min(n_check, len(edges))
    if k == 0:
        return {"n": 0, "mean_abs": float("nan"), "max_abs": float("nan")}
    sub = edges.iloc[:k]
    sub_pids = sorted(set(sub.id_i) | set(sub.id_j))
    sparse = {p: sparse_gen.GetSparseCountFingerprint(Chem.MolFromSmiles(smiles[p]))
              for p in sub_pids}
    exact = np.array([
        DataStructs.TanimotoSimilarity(sparse[i], sparse[j])
        for i, j in zip(sub.id_i, sub.id_j)
    ])
    d = np.abs(folded_sim[:k] - exact)
    return {"n": k, "mean_abs": float(d.mean()), "max_abs": float(d.max())}


def _smiles_by_id(peptide_csv: pathlib.Path) -> dict[int, str]:
    """SMILES per peptide id from the canonical seven-source CSV."""
    table = pd.read_csv(peptide_csv)
    missing = [c for c in ("CycPeptMPDB_ID", "SMILES") if c not in table.columns]
    if missing:
        raise KeyError(f"{peptide_csv.name}: missing required column(s) {missing}")
    return dict(zip(table["CycPeptMPDB_ID"].astype(int), table["SMILES"]))


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------
def _build_log(source, graph_pkl, edges, pids, sim, radius, fp_size, drift) -> str:
    lines = [
        f"{source} pair Tanimoto similarity",
        "=" * (30 + len(source)),
        f"Graph:        {graph_pkl.name}",
        f"Fingerprint:  Morgan count, radius={radius}, fpSize={fp_size}, "
        f"includeChirality=True",
        f"              rdFingerprintGenerator.GetMorganGenerator(...)"
        f".GetCountFingerprint(mol)",
        f"RDKit:        {rdkit.__version__}",
        "",
        f"Peptides fingerprinted:       {len(pids)}",
        f"Edges scored:                 {len(edges)}",
        "",
        "Tanimoto:",
        f"  mean    {sim.mean():.4f}",
        f"  median  {np.median(sim):.4f}",
        f"  min     {sim.min():.4f}",
        f"  max     {sim.max():.4f}",
        f"  at 1.0  {int((sim >= 1.0).sum())}   (fingerprint cannot separate the pair)",
        "",
        "By dis:",
    ]
    for d in sorted(edges.dis.unique()):
        s = sim[(edges.dis == d).values]
        lines.append(f"  dis = {d}: n={len(s):6d}  median {np.median(s):.4f}")
    lines += [
        "",
        f"Folding check vs unfolded counts (first {drift['n']} edges):",
        f"  mean |diff|  {drift['mean_abs']:.6f}",
        f"  max  |diff|  {drift['max_abs']:.6f}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute Morgan-count Tanimoto similarity for pair graphs."
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=SOURCE_NAMES,
        default=list(SOURCE_NAMES),
        help="Sources to compute (default: all seven)",
    )
    parser.add_argument(
        "--graph-dir",
        type=pathlib.Path,
        default=DATA_DIR,
        help=f"Directory containing graph PKLs and to save tanimoto PKLs (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--peptide-csv",
        type=pathlib.Path,
        default=SPLIT_CSV,
        help=f"Input 7-sources CSV (default: {SPLIT_CSV})",
    )
    parser.add_argument(
        "--radius",
        type=int,
        default=3,
        help="Morgan fingerprint radius (default: 3)",
    )
    parser.add_argument(
        "--fp-size",
        type=int,
        default=8192,
        help="Count fingerprint size (default: 8192)",
    )
    parser.add_argument(
        "--fold-check-n",
        type=int,
        default=2000,
        help="Number of edges to check folding drift on (default: 2000)",
    )
    args = parser.parse_args()

    pair_tanimoto_build(
        graph_dir=args.graph_dir,
        sources=tuple(args.sources),
        peptide_csv=args.peptide_csv,
        radius=args.radius,
        fp_size=args.fp_size,
        fold_check_n=args.fold_check_n,
    )
