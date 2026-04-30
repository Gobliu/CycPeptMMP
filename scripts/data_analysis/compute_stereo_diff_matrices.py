"""Compute per-cluster pair matrices: L/D flip counts and PAMPA differences.

For each multi-member cluster from `topology_clusters.csv` (peptides sharing a
2D topology, differing only in stereochemistry), build two matrices:

    flip_matrix[i, j]        : int,   # stereocenters that differ between i and j
    pampa_diff_matrix[i, j]  : float, PAMPA[i] - PAMPA[j]

Atom alignment across stereoisomers uses
`Chem.CanonicalRankAtoms(mol, includeChirality=False)` so the same carbon has
the same canonical index in every cluster member.

Input:
    /home/liuw/GitHub/Data/CycPeptMPDB_4D/topology_clusters.csv

Output (pickle):
    /home/liuw/GitHub/Data/CycPeptMPDB_4D/stereo_diff_matrices.pkl

Pickle format:
    dict[cluster_id] -> {
        'ids':                list[int],   CycPeptMPDB_ID per matrix row
        'sources':            list[str],   Source per matrix row
        'pampa':              np.ndarray (N,)    PAMPA per matrix row
        'flip_matrix':        np.ndarray (N, N)  int
        'pampa_diff_matrix':  np.ndarray (N, N)  float (antisymmetric)
    }
Only clusters with >= 2 members are included.
"""
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from rdkit import Chem


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CLUSTER_CSV = DATA_DIR / "topology_clusters.csv"
OUT_PKL = DATA_DIR / "stereo_diff_matrices.pkl"


def main() -> None:
    if not CLUSTER_CSV.exists():
        raise FileNotFoundError(
            f"{CLUSTER_CSV} not found. Run cluster_by_topology.py first."
        )

    df = pd.read_csv(CLUSTER_CSV)
    print(f"Loaded {len(df)} rows from {CLUSTER_CSV}")

    multi = df[df["cluster_size"] >= 2]
    cluster_ids = sorted(multi["cluster_id"].unique())
    print(f"Multi-member clusters: {len(cluster_ids)}  ({len(multi)} peptides)")

    out: dict[int, dict] = {}
    for cid in cluster_ids:
        cdf = multi[multi["cluster_id"] == cid].reset_index(drop=True)
        out[int(cid)] = build_cluster_matrices(cdf)

    with open(OUT_PKL, "wb") as f:
        pickle.dump(out, f)
    print(f"Wrote {len(out)} clusters to {OUT_PKL}")

    print_summary(out)


def build_cluster_matrices(cdf: pd.DataFrame) -> dict:
    """Compute flip and PAMPA-diff matrices for one cluster (in row order of cdf)."""
    chirality_vectors = [canonical_chirality_vector(s) for s in cdf["SMILES"]]

    lengths = {len(v) for v in chirality_vectors}
    if len(lengths) != 1:
        raise ValueError(
            f"Cluster has members with different atom counts after canonical "
            f"ordering: {lengths}. This should not happen within a topology cluster."
        )

    vectors = np.array(chirality_vectors, dtype=np.int16)  # (N, L)
    N = vectors.shape[0]

    flip_matrix = np.zeros((N, N), dtype=np.int32)
    for i in range(N):
        flip_matrix[i] = (vectors[i] != vectors).sum(axis=1)

    pampa = cdf["PAMPA"].values.astype(np.float32)
    pampa_diff_matrix = pampa[:, None] - pampa[None, :]

    return {
        "ids": cdf["CycPeptMPDB_ID"].tolist(),
        "sources": cdf["Source"].tolist(),
        "pampa": pampa,
        "flip_matrix": flip_matrix,
        "pampa_diff_matrix": pampa_diff_matrix,
    }


def canonical_chirality_vector(smiles: str) -> list[int]:
    """Return chirality tags in chirality-independent canonical atom order.

    The order is stable across stereoisomers of the same topology, so
    position-wise vector comparison is a valid flip count.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    ranks = list(Chem.CanonicalRankAtoms(mol, includeChirality=False))
    ordered_atom_idx = sorted(range(mol.GetNumAtoms()), key=lambda i: ranks[i])
    return [int(mol.GetAtomWithIdx(i).GetChiralTag()) for i in ordered_atom_idx]


def print_summary(out: dict) -> None:
    print("\n=== Summary ===")
    sizes = [m["flip_matrix"].shape[0] for m in out.values()]
    print(f"  Cluster count:        {len(out)}")
    print(f"  Size min/median/max:  {min(sizes)} / {int(np.median(sizes))} / {max(sizes)}")

    n_flips_all = []
    abs_pampa_diffs_all = []
    for m in out.values():
        N = m["flip_matrix"].shape[0]
        iu = np.triu_indices(N, k=1)
        n_flips_all.append(m["flip_matrix"][iu])
        abs_pampa_diffs_all.append(np.abs(m["pampa_diff_matrix"][iu]))
    n_flips = np.concatenate(n_flips_all)
    abs_diff = np.concatenate(abs_pampa_diffs_all)

    print(f"  Total unordered pairs:   {len(n_flips)}")
    print(f"  Max flip count:          {int(n_flips.max())}")
    for k in (1, 2, 3, 4, 5):
        n_k = int((n_flips == k).sum())
        if n_k == 0:
            continue
        mean_d = float(abs_diff[n_flips == k].mean())
        print(f"  n_flips == {k}: {n_k:>6} pairs, mean |ΔPAMPA| = {mean_d:.3f}")
    n_ge6 = int((n_flips >= 6).sum())
    if n_ge6 > 0:
        mean_d = float(abs_diff[n_flips >= 6].mean())
        print(f"  n_flips >= 6: {n_ge6:>6} pairs, mean |ΔPAMPA| = {mean_d:.3f}")


if __name__ == "__main__":
    main()
