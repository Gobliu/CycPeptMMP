"""Enumerate Kelly methyl pairs (single N-methyl add/remove between two peptides).

Two passes:

Pass A — within-library Hamming-1: two peptides in the same library (L1-L4)
  whose numeric name fields differ at exactly one index. Catches methyl
  changes at variable positions 4-7. All within-library Hamming-1 Δheavy=1
  pairs have element-diff signature (C, +1) and are disjoint from the
  existing stereo flip set.

Pass B — cross-library L2 <-> L3 same suffix: L2 and L3 scaffolds differ at
  exactly one fixed position (position 3: L2 = D-MeLeu, L3 = D-Leu), so any
  L2/L3 row with identical numeric suffix is a single-methyl pair at that
  scaffold position. All 49 L2/L3 same-suffix pairs have element-diff
  signature (C, -1).

Other library combinations (L1<->{L2,L3,L4}, L2<->L4, L3<->L4) differ at
multiple scaffold positions and are not single-modification pairs.

Filters: |pampa_diff| >= PAMPA_DIFF_MIN, abs(heavy_i - heavy_j) == 1.

Stereo pairs (same atoms, different D/L pattern) are NOT included here —
they are already enumerated in stereo_diff_matrices.pkl
(see docs/experiments/stereo-flip-pairs.md).

Input:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv
Output:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_methyl_pairs.pkl
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_methyl_pairs.log

Output columns:
  id_i, id_j, name_i, name_j,
  library_i, library_j, name_field_idx, value_i, value_j,
  heavy_i, heavy_j, pampa_i, pampa_j, pampa_diff,
  cotest_any, cotest_splits

For cross-library L2<->L3 rows, name_field_idx = -1 and value_i = value_j = 0
(no numeric field changes; the difference is at fixed scaffold position 3).
"""
from pathlib import Path
import pickle
import re
import time

import numpy as np
import pandas as pd
from rdkit import Chem


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH = DATA_DIR / "CycPeptMPDB-4D.csv"
OUT_PATH = DATA_DIR / "kelly_methyl_pairs.pkl"
LOG_PATH = DATA_DIR / "kelly_methyl_pairs.log"

PAMPA_DIFF_MIN = 0.3
SOURCE = "2021_Kelly"
NAME_RE = re.compile(r"^(L\d+)_(.+)$")


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df = pd.read_csv(CSV_PATH)
    kelly = df[df["Source"] == SOURCE].reset_index(drop=True)
    log(f"Loaded {len(kelly)} Kelly peptides from {CSV_PATH}")

    parsed = kelly["Original_Name_in_Source_Literature"].str.extract(NAME_RE)
    if parsed.isna().any().any():
        bad = kelly.loc[parsed.isna().any(axis=1), "Original_Name_in_Source_Literature"]
        raise ValueError(f"{len(bad)} Kelly names do not match L<n>_... pattern, e.g. {list(bad.head())}")
    kelly["library"] = parsed[0]
    kelly["fields"] = parsed[1].str.split(".").apply(lambda lst: tuple(int(x) for x in lst))
    kelly["heavy"] = kelly["SMILES"].apply(lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms())

    split_cols = [f"strat_split_{i}" for i in range(10)]
    test_mask = np.stack(
        [(kelly[c].values == "test") for c in split_cols], axis=1
    )

    rows: list[tuple] = []
    t0 = time.time()
    for lib, sub in kelly.groupby("library", sort=True):
        sub = sub.reset_index()
        fields = np.array(sub["fields"].tolist(), dtype=np.int16)
        heavy = sub["heavy"].to_numpy()
        ids = sub["CycPeptMPDB_ID"].to_numpy()
        names = sub["Original_Name_in_Source_Literature"].to_numpy()
        pampa = sub["PAMPA"].to_numpy()
        row_idx = sub["index"].to_numpy()
        N = len(sub)
        log(f"\n[{lib}] {N} peptides, name has {fields.shape[1]} numeric fields")

        lib_kept = 0
        for i in range(N):
            diff = fields[i + 1:] != fields[i]
            ham_one = diff.sum(axis=1) == 1
            cand_j = np.where(ham_one)[0] + (i + 1)
            for j in cand_j:
                if abs(int(heavy[i]) - int(heavy[j])) != 1:
                    continue
                dpampa = float(pampa[i] - pampa[j])
                if abs(dpampa) < PAMPA_DIFF_MIN:
                    continue
                k = int(np.argmax(diff[j - (i + 1)]))
                cotest = test_mask[row_idx[i]] & test_mask[row_idx[j]]
                cotest_splits = [s for s in range(10) if cotest[s]]
                rows.append((
                    int(ids[i]), int(ids[j]),
                    str(names[i]), str(names[j]),
                    str(lib), str(lib), k,
                    int(fields[i][k]), int(fields[j][k]),
                    int(heavy[i]), int(heavy[j]),
                    float(pampa[i]), float(pampa[j]), dpampa,
                    bool(cotest.any()), cotest_splits,
                ))
                lib_kept += 1
        log(f"[{lib}] kept {lib_kept} within-library methyl pairs (|pampa_diff| >= {PAMPA_DIFF_MIN})")

    # Pass B: cross-library L2 <-> L3 (identical numeric suffix; scaffold differs at position 3 only)
    log("\n[L2<->L3] cross-library pass (identical numeric suffix)")
    cross_rows = []
    for lib_a, lib_b in [("L2", "L3")]:
        sub_a = kelly[kelly["library"] == lib_a].reset_index()
        sub_b = kelly[kelly["library"] == lib_b].reset_index()
        a_lookup = {row["fields"]: row for _, row in sub_a.iterrows()}
        b_lookup = {row["fields"]: row for _, row in sub_b.iterrows()}
        shared = sorted(set(a_lookup) & set(b_lookup))
        log(f"[{lib_a}<->{lib_b}] {len(shared)} shared numeric suffixes")

        cross_kept = 0
        for suf in shared:
            ra = a_lookup[suf]
            rb = b_lookup[suf]
            if abs(int(ra["heavy"]) - int(rb["heavy"])) != 1:
                continue
            dpampa = float(ra["PAMPA"] - rb["PAMPA"])
            if abs(dpampa) < PAMPA_DIFF_MIN:
                continue
            cotest = test_mask[int(ra["index"])] & test_mask[int(rb["index"])]
            cotest_splits = [s for s in range(10) if cotest[s]]
            cross_rows.append((
                int(ra["CycPeptMPDB_ID"]), int(rb["CycPeptMPDB_ID"]),
                str(ra["Original_Name_in_Source_Literature"]),
                str(rb["Original_Name_in_Source_Literature"]),
                str(lib_a), str(lib_b), -1,
                0, 0,
                int(ra["heavy"]), int(rb["heavy"]),
                float(ra["PAMPA"]), float(rb["PAMPA"]), dpampa,
                bool(cotest.any()), cotest_splits,
            ))
            cross_kept += 1
        log(f"[{lib_a}<->{lib_b}] kept {cross_kept} cross-library methyl pairs (|pampa_diff| >= {PAMPA_DIFF_MIN})")
    rows.extend(cross_rows)

    df_out = pd.DataFrame(rows, columns=[
        "id_i", "id_j", "name_i", "name_j",
        "library_i", "library_j", "name_field_idx",
        "value_i", "value_j",
        "heavy_i", "heavy_j",
        "pampa_i", "pampa_j", "pampa_diff",
        "cotest_any", "cotest_splits",
    ])
    with open(OUT_PATH, "wb") as f:
        pickle.dump(df_out, f)

    dt = time.time() - t0
    log(f"\nSaved {len(df_out)} methyl pairs to {OUT_PATH}  ({dt:.1f}s)")
    log("\nBreakdown by (library_i, library_j):")
    log(str(df_out.groupby(["library_i", "library_j"]).size()))
    log("\ncotest_any breakdown:")
    log(str(df_out.groupby(["library_i", "library_j", "cotest_any"]).size()))
    log("\nname_field_idx breakdown per library pair:")
    log(str(df_out.groupby(["library_i", "library_j", "name_field_idx"]).size()))

    logf.close()


if __name__ == "__main__":
    main()
