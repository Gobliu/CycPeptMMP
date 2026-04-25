"""Enumerate within-source test-test near-twin pairs via MCS.

A pair (i, j) is included if:
  - same Source
  - there exists at least one strat_split_0..9 in which both peptides are 'test'
    (the pair can serve as a test-test ranking example in that split)
  - different topology cluster (pure stereoisomers in stereo_diff_matrices.pkl)
  - |heavy_i - heavy_j| <= 3 (algebraic bound: k2 >= |Δheavy|)
  - MCS-computed k2 in {1, 2, 3}
    where k2 = heavy_i + heavy_j - 2 * |MCS(i, j)|

MCS depends only on the peptides, not the split, so we compute k2 once per
unique pair. Per-split test-test intersection is derivable post-hoc by joining
with the split columns in CycPeptMPDB-4D.csv.

Input:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/topology_clusters.csv

Output:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/mcs_test_test_pairs.pkl
    pandas DataFrame columns:
      id_i, id_j, source, heavy_i, heavy_j, mcs_n_atoms, k2,
      pampa_i, pampa_j, pampa_diff, mcs_canceled, mcs_smarts
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/mcs_test_test_pairs.log
    progress log.
"""
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFMCS


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH = DATA_DIR / "CycPeptMPDB-4D.csv"
TOPO_PATH = DATA_DIR / "topology_clusters.csv"
OUT_PATH = DATA_DIR / "mcs_test_test_pairs.pkl"
LOG_PATH = DATA_DIR / "mcs_test_test_pairs.log"

MCS_TIMEOUT_S = 3
K2_MAX = 3
HEAVY_DIFF_MAX = 3
PROGRESS_EVERY = 500
# Restrict tonight's run to the three small sources; Kelly + Townsend wait
# until the parallel version.
SOURCES_TO_RUN = ("2018_Naylor", "2015_Wang", "2016_Furukawa")


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    df_topo = pd.read_csv(TOPO_PATH)
    id_to_cluster = dict(zip(df_topo["CycPeptMPDB_ID"], df_topo["cluster_id"]))

    cluster_ids = np.array([id_to_cluster[i] for i in df["CycPeptMPDB_ID"]])
    mols = [Chem.MolFromSmiles(s) for s in df["SMILES"]]
    heavy = np.array([m.GetNumHeavyAtoms() for m in mols])
    sources = df["Source"].values
    pids = df["CycPeptMPDB_ID"].values
    pampa = df["PAMPA"].values

    # Per-peptide test-membership mask across the 10 strat_splits.
    # test_mask[i] is a bool vector of length 10: True at position k iff
    # peptide i is in test of strat_split_k.
    split_cols = [f"strat_split_{i}" for i in range(10)]
    test_mask = np.stack(
        [(df[col].values == "test") for col in split_cols], axis=1
    )  # shape (N, 10)
    ever_test = test_mask.any(axis=1)

    mcs_params = dict(
        timeout=MCS_TIMEOUT_S,
        matchValences=True,
        ringMatchesRingOnly=True,
        # completeRingsOnly=False: macrocyclic peptides are one giant ring;
        # requiring full-ring match would force MCS to drop the whole backbone
        # when even one atom differs, giving absurdly inflated k2.
        completeRingsOnly=False,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
    )

    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    log(f"Loaded {len(df)} peptides from {CSV_PATH}")
    log(f"Peptides ever in any test split: {int(ever_test.sum())}")
    log(f"MCS timeout = {MCS_TIMEOUT_S}s, k2 <= {K2_MAX}, |Δheavy| <= {HEAVY_DIFF_MAX}")

    # Enumerate candidates per source, then process smallest -> largest.
    # A pair is a candidate only if there exists a split where both peptides
    # are in test — otherwise we cannot use the pair in any test-test metric.
    per_source_cands: dict[str, list[tuple[int, int]]] = {}
    for source in SOURCES_TO_RUN:
        src_mask = (sources == source) & ever_test
        idx = np.where(src_mask)[0]
        per_source_cands[source] = enumerate_candidate_pairs(
            idx, heavy, cluster_ids, test_mask, HEAVY_DIFF_MAX
        )
    order = sorted(per_source_cands, key=lambda s: len(per_source_cands[s]))
    log("Processing order (by candidate pair count):")
    for source in order:
        log(f"  {source}: {len(per_source_cands[source])} pairs")

    t_start = time.time()
    rows: list[tuple] = []
    total_timeout = 0

    for source in order:
        cands = per_source_cands[source]
        log(f"\n[{source}] start  ({len(cands)} pairs)")
        src_t0 = time.time()
        src_timeout = 0
        src_keep = 0
        for n, (i, j) in enumerate(cands, 1):
            res = rdFMCS.FindMCS([mols[i], mols[j]], **mcs_params)
            if res.canceled:
                src_timeout += 1
            k2 = int(heavy[i] + heavy[j] - 2 * res.numAtoms)
            if 1 <= k2 <= K2_MAX:
                rows.append((
                    int(pids[i]), int(pids[j]), source,
                    int(heavy[i]), int(heavy[j]),
                    int(res.numAtoms), k2,
                    float(pampa[i]), float(pampa[j]), float(pampa[i] - pampa[j]),
                    bool(res.canceled), res.smartsString,
                ))
                src_keep += 1
            if n % PROGRESS_EVERY == 0:
                dt = (time.time() - src_t0) / 60
                log(f"  [{source}] {n}/{len(cands)} processed, "
                    f"timeouts={src_timeout} kept={src_keep} elapsed={dt:.1f}min")
                save_rows(rows, OUT_PATH)

        total_timeout += src_timeout
        dt_src = (time.time() - src_t0) / 60
        log(f"[{source}] done in {dt_src:.1f}min  timeouts={src_timeout}  kept={src_keep}")
        save_rows(rows, OUT_PATH)
        log(f"  checkpoint saved ({len(rows)} pairs total)")

    total_dt = (time.time() - t_start) / 60
    save_rows(rows, OUT_PATH)
    log(f"\nAll sources done in {total_dt:.1f} min")
    log(f"  total kept:     {len(rows)}")
    log(f"  total timeouts: {total_timeout}")

    logf.close()


def enumerate_candidate_pairs(
    idx: np.ndarray,
    heavy: np.ndarray,
    cluster_ids: np.ndarray,
    test_mask: np.ndarray,
    heavy_diff_max: int,
) -> list[tuple[int, int]]:
    """List (i, j) pairs that pass cheap pre-filters:
    different topology cluster, |Δheavy| <= threshold, and co-test in at least
    one strat_split (test_mask[i] & test_mask[j] has any True across splits).
    """
    pairs = []
    for ii, i in enumerate(idx):
        for j in idx[ii + 1:]:
            if cluster_ids[i] == cluster_ids[j]:
                continue
            if abs(heavy[i] - heavy[j]) > heavy_diff_max:
                continue
            if not (test_mask[i] & test_mask[j]).any():
                continue
            pairs.append((int(i), int(j)))
    return pairs


def save_rows(rows: list[tuple], path: Path) -> None:
    df_out = pd.DataFrame(rows, columns=[
        "id_i", "id_j", "source",
        "heavy_i", "heavy_j", "mcs_n_atoms", "k2",
        "pampa_i", "pampa_j", "pampa_diff",
        "mcs_canceled", "mcs_smarts",
    ])
    with open(path, "wb") as f:
        pickle.dump(df_out, f)


if __name__ == "__main__":
    main()
