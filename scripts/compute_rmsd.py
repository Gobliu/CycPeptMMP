"""Compute average pairwise Kabsch RMSD from cache conformers and compare with 4D.csv.

Usage:
    # Test on a few molecules
    python scripts/compute_rmsd.py --n_mols 5

    # All molecules
    python scripts/compute_rmsd.py

    # Specific environment
    python scripts/compute_rmsd.py --env water --n_mols 10
"""

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

# Atomic masses (a.m.u.) keyed by atomic number.
# node_feat columns 0..10 are one-hot for: [B(5), C(6), N(7), O(8), F(9),
#   P(15), S(16), Cl(17), Br(35), I(53), other(999)]
_ELEMENT_Z = [5, 6, 7, 8, 9, 15, 16, 17, 35, 53, 0]
_ATOMIC_MASS = {
    5: 10.81, 6: 12.01, 7: 14.01, 8: 16.00, 9: 19.00,
    15: 30.97, 16: 32.07, 17: 35.45, 35: 79.90, 53: 126.90,
    0: 12.01,  # fallback for "other" bucket
}


def node_feat_to_masses(node_feat: np.ndarray) -> np.ndarray:
    """Extract per-atom masses from one-hot node features.

    Parameters
    ----------
    node_feat : np.ndarray (N_atoms, 25)
        First 11 columns are one-hot atomic number.

    Returns
    -------
    np.ndarray (N_atoms,)
        Atomic masses in a.m.u.
    """
    element_idx = node_feat[:, :11].argmax(axis=1)  # index into _ELEMENT_Z
    return np.array([_ATOMIC_MASS[_ELEMENT_Z[i]] for i in element_idx])


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Compute RMSD between two (N, 3) coordinate sets after optimal superposition.

    Uses the Kabsch algorithm: center both, SVD on cross-covariance, optimal rotation.

    Parameters
    ----------
    P, Q : np.ndarray (N, 3)
    weights : np.ndarray (N,) or None
        Per-atom weights (e.g. atomic masses). If None, uniform weighting.
    """
    if weights is None:
        w = np.ones(len(P))
    else:
        w = weights
    w_norm = w / w.sum()

    # Weighted centers
    p_center = (w_norm[:, None] * P).sum(axis=0)
    q_center = (w_norm[:, None] * Q).sum(axis=0)
    p = P - p_center
    q = Q - q_center

    # Weighted cross-covariance
    H = (p * w_norm[:, None]).T @ q

    # SVD
    U, S, Vt = np.linalg.svd(H)

    # Correct reflection
    d = np.linalg.det(Vt.T @ U.T)
    sign_matrix = np.diag([1.0, 1.0, np.sign(d)])

    # Optimal rotation
    R = Vt.T @ sign_matrix @ U.T

    # Apply rotation and compute weighted RMSD
    p_rotated = p @ R.T
    sq_dev = ((p_rotated - q) ** 2).sum(axis=1)
    return np.sqrt((w_norm * sq_dev).sum())


def avg_pairwise_rmsd(conformers: list, weights: np.ndarray | None = None) -> float:
    """Compute average pairwise Kabsch RMSD over all conformer pairs.

    Parameters
    ----------
    conformers : list of (dist, coords) tuples
        coords is np.ndarray (N_atoms, 3).
    weights : np.ndarray (N_atoms,) or None
        Per-atom weights (e.g. atomic masses).

    Returns
    -------
    float
        Average pairwise RMSD. Returns 0.0 if fewer than 2 conformers.
    """
    coords_list = [c[1] for c in conformers]  # extract coords from (dist, coords)
    n = len(coords_list)
    if n < 2:
        return 0.0

    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += kabsch_rmsd(coords_list[i], coords_list[j], weights)
            count += 1

    return total / count


def main():
    parser = argparse.ArgumentParser(description="Compute avg pairwise Kabsch RMSD from cache")
    parser.add_argument(
        "--cache",
        type=str,
        default=str(_REPO_ROOT / "data" / "thumbnail_traj_hexane+water_noH.pt"),
        help="Path to preprocessed cache .pt file.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=str(_REPO_ROOT / "data" / "CycPeptMPDB-4D.csv"),
        help="Path to 4D CSV file.",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Environment to compute RMSD for (water/hexane). Default: both.",
    )
    parser.add_argument(
        "--n_mols",
        type=int,
        default=None,
        help="Number of molecules to process (for testing). Default: all.",
    )
    parser.add_argument(
        "--csv_out",
        type=str,
        default=None,
        help="Path to write pivoted CSV (one row per peptide). Default: None (print table only).",
    )
    args = parser.parse_args()

    print(f"Loading cache: {args.cache}")
    raw_cache = torch.load(args.cache, weights_only=False)
    all_mols = raw_cache["molecules"]
    df = pd.read_csv(args.csv)

    envs = [args.env] if args.env else ["water", "hexane"]
    mols = all_mols[: args.n_mols] if args.n_mols else all_mols

    print(f"Processing {len(mols)} molecules, envs={envs}")
    print()

    ANG_TO_NM = 0.1  # 1 Å = 0.1 nm

    results = []
    for mol in mols:
        mol_id = str(mol["CycPeptMPDB_ID"])
        row = df[df["CycPeptMPDB_ID"].astype(str) == mol_id]
        masses = node_feat_to_masses(mol["node_feat"])

        for env in envs:
            col = f"{env.capitalize()}_avgRMSD_All"
            if env not in mol.get("envs", {}):
                continue

            conformers = mol["envs"][env]
            computed = avg_pairwise_rmsd(conformers, masses) * ANG_TO_NM

            csv_val = row[col].values[0] if len(row) > 0 and col in row.columns else None

            results.append({
                "CycPeptMPDB_ID": mol_id,
                "env": env,
                "computed_avgRMSD": round(computed, 6),
                "csv_avgRMSD": csv_val,
                "diff": round(computed - csv_val, 6) if csv_val is not None else None,
            })

    # Print table
    print(f"{'ID':>8}  {'env':>7}  {'computed':>10}  {'csv':>10}  {'diff':>10}")
    print("-" * 52)
    for r in results:
        csv_str = f"{r['csv_avgRMSD']:.6f}" if r["csv_avgRMSD"] is not None else "N/A"
        diff_str = f"{r['diff']:+.6f}" if r["diff"] is not None else "N/A"
        print(
            f"{r['CycPeptMPDB_ID']:>8}  {r['env']:>7}  "
            f"{r['computed_avgRMSD']:>10.6f}  {csv_str:>10}  {diff_str:>10}"
        )

    if results:
        diffs = [r["diff"] for r in results if r["diff"] is not None]
        if diffs:
            print()
            print(f"Mean abs diff: {np.mean(np.abs(diffs)):.6f}")
            print(f"Max abs diff:  {np.max(np.abs(diffs)):.6f}")
            print(f"Correlation:   {np.corrcoef([r['computed_avgRMSD'] for r in results if r['diff'] is not None], [r['csv_avgRMSD'] for r in results if r['diff'] is not None])[0, 1]:.4f}")

    if args.csv_out and results:
        res_df = pd.DataFrame(results)
        pivoted = res_df.pivot(index="CycPeptMPDB_ID", columns="env")
        pivoted.columns = [f"{col}_{env}" for col, env in pivoted.columns]
        pivoted = pivoted.reset_index()
        pivoted.to_csv(args.csv_out, index=False)
        print(f"\nCSV written: {args.csv_out} ({len(pivoted)} rows)")


if __name__ == "__main__":
    main()
