"""Cluster peptides by 2D topology (interpretation A: same skeleton, any stereo difference).

Two peptides are in the same cluster if and only if their SMILES strings produce
the same canonical SMILES after all stereochemistry (atom chirality + bond E/Z)
is stripped. Within a cluster, members are stereoisomers of each other.

Input:
    /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv

Output:
    /home/liuw/GitHub/Data/CycPeptMPDB_4D/topology_clusters.csv

Output columns:
    CycPeptMPDB_ID, cluster_id, cluster_size, Source, PAMPA, SMILES, topology_smiles
"""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH = DATA_DIR / "CycPeptMPDB-4D.csv"
OUT_PATH = DATA_DIR / "topology_clusters.csv"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found at {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows from {CSV_PATH}")

    df["topology_smiles"] = df["SMILES"].apply(canonical_topology_smiles)

    # Deterministic cluster_id: sort topology SMILES alphabetically.
    unique_topos = sorted(df["topology_smiles"].unique())
    topo_to_id = {topo: i for i, topo in enumerate(unique_topos)}
    df["cluster_id"] = df["topology_smiles"].map(topo_to_id).astype(int)
    df["cluster_size"] = df.groupby("cluster_id")["cluster_id"].transform("count")

    out = df[[
        "CycPeptMPDB_ID",
        "cluster_id",
        "cluster_size",
        "Source",
        "PAMPA",
        "SMILES",
        "topology_smiles",
    ]].copy()
    out = out.sort_values(["cluster_id", "CycPeptMPDB_ID"]).reset_index(drop=True)

    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(out)} rows × {len(out.columns)} columns to {OUT_PATH}")

    print_cluster_summary(out)


def canonical_topology_smiles(smiles: str) -> str:
    """Return canonical SMILES with all stereochemistry stripped."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True)


def print_cluster_summary(out: pd.DataFrame) -> None:
    n_clusters = out["cluster_id"].nunique()
    n_peptides = len(out)
    size_counts = out.groupby("cluster_id").size().value_counts().sort_index()
    singletons = int((size_counts.index == 1).sum() and size_counts.get(1, 0))
    multi_member = n_clusters - singletons
    multi_peptides = n_peptides - singletons

    print("\n=== Cluster summary ===")
    print(f"  Total peptides:             {n_peptides}")
    print(f"  Total clusters:             {n_clusters}")
    print(f"  Singleton clusters (n=1):   {singletons}")
    print(f"  Multi-member clusters:      {multi_member}  ({multi_peptides} peptides)")
    print(f"  Largest cluster size:       {out['cluster_size'].max()}")
    print(f"  Mean cluster size:          {n_peptides / n_clusters:.2f}")
    print(f"  Median cluster size:        {np.median(out.groupby('cluster_id').size()):.0f}")

    print("\n  Cluster size histogram (size → # clusters):")
    bins = [1, 2, 5, 10, 25, 50, 100, 1000]
    sizes = out.groupby("cluster_id").size().values
    for lo, hi in zip(bins[:-1], bins[1:]):
        n = int(((sizes >= lo) & (sizes < hi)).sum())
        print(f"    [{lo:>3}, {hi:>4}): {n}")
    n_top = int((sizes >= bins[-1]).sum())
    print(f"    [{bins[-1]:>3}, inf ): {n_top}")


if __name__ == "__main__":
    main()
