"""Enumerate Wang Hamming-1 modification pairs at residue level.

Wang's 62 CycPeptMPDB rows are head-to-tail amide cyclic hexapeptides
(HELM connectivity `1:R1-6:R2`). Names are opaque (`Compound.1`..`Compound.62`),
so pair discovery uses the `Sequence` column (residue list parsed from HELM
into 4D.csv).

Each Hamming-1 pair on the residue list is categorised by which of the
three independent properties at the differing position changed: D/L
stereochemistry, N-methylation, residue identity. Up to all three can
change at the same position, so the full taxonomy has 7 categories
(`n_changes` ∈ {1, 2, 3}):

  1-change (n_changes = 1):
    "D/L flip"             e.g. L vs dL
    "methylation"          e.g. L vs meL, T vs meT
    "residue substitution" e.g. L vs F (same D/L, same methyl)

  2-change (n_changes = 2):
    "D/L flip + methylation"           e.g. L vs Me_dL, dL vs meL
    "D/L flip + residue substitution"  e.g. L vs dF, dL vs F
    "methylation + residue substitution"  e.g. L vs meF, meL vs F

  3-change (n_changes = 3):
    "D/L flip + methylation + residue substitution"
    e.g. L vs Me_dF

The Wang HELM monomer-code conventions decoded here:

  - bare `<X>`            -> L-X (or non-standard residue X)
  - `d<X>` (capital X)    -> D-X
  - `me<X>`               -> N-methyl-L-X (one-letter codes)
  - `Me_<X>`              -> N-methyl-L-X (used for multi-letter codes)
  - `Me_d<X>`             -> N-methyl-D-X
  - `Sar`                 -> sarcosine = N-methyl-Gly

Filters: |pampa_diff| >= PAMPA_DIFF_MIN.

Stereo-only ("D/L flip only") Wang pairs are independently present in
`stereo_diff_matrices.pkl` (via SMILES topology clustering); they are kept
in this file as well so it is self-contained for the 1-residue-modification
analysis.

Input:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv
Output:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/wang_pairs.pkl
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/wang_pairs.log

Output columns:
  id_i, id_j, name_i, name_j,
  position, monomer_i, monomer_j, category, n_changes,
  pampa_i, pampa_j, pampa_diff,
  cotest_any, cotest_splits
"""
import ast
import pickle
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH = DATA_DIR / "CycPeptMPDB-4D.csv"
OUT_PATH = DATA_DIR / "wang_pairs.pkl"
LOG_PATH = DATA_DIR / "wang_pairs.log"

PAMPA_DIFF_MIN = 0.0  # no filter; consumer applies df[df.pampa_diff.abs() >= ...]
SOURCE = "2015_Wang"


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df = pd.read_csv(CSV_PATH)
    wang = df[df["Source"] == SOURCE].reset_index(drop=True)
    log(f"Loaded {len(wang)} Wang peptides from {CSV_PATH}")

    wang["monomers"] = wang["Sequence"].apply(lambda s: tuple(ast.literal_eval(s)))
    lengths = wang["monomers"].apply(len).unique()
    if len(lengths) != 1:
        raise ValueError(f"Wang has mixed peptide lengths: {lengths}")
    log(f"All peptides are length {int(lengths[0])} (head-to-tail amide cyclic per HELM)")

    split_cols = [f"strat_split_{i}" for i in range(10)]
    test_mask = np.stack(
        [(wang[c].values == "test") for c in split_cols], axis=1
    )

    monomers = wang["monomers"].tolist()
    ids = wang["CycPeptMPDB_ID"].to_numpy()
    names = wang["Original_Name_in_Source_Literature"].to_numpy()
    pampa = wang["PAMPA"].to_numpy()
    N = len(wang)

    rows: list[tuple] = []
    raw_total = 0
    cat_raw = Counter()
    cat_kept = Counter()

    t0 = time.time()
    for i, j in combinations(range(N), 2):
        a, b = monomers[i], monomers[j]
        diffs = [k for k in range(len(a)) if a[k] != b[k]]
        if len(diffs) != 1:
            continue
        k = diffs[0]
        category, n_changes = categorize_pair(a[k], b[k])
        raw_total += 1
        cat_raw[category] += 1

        dpampa = float(pampa[i] - pampa[j])
        if abs(dpampa) < PAMPA_DIFF_MIN:
            continue
        cat_kept[category] += 1

        cotest = test_mask[i] & test_mask[j]
        cotest_splits = [s for s in range(10) if cotest[s]]
        rows.append((
            int(ids[i]), int(ids[j]),
            str(names[i]), str(names[j]),
            k + 1, str(a[k]), str(b[k]), category, n_changes,
            float(pampa[i]), float(pampa[j]), dpampa,
            bool(cotest.any()), cotest_splits,
        ))

    log(f"\nHamming-1 pairs (raw, no PAMPA filter): {raw_total}")
    for cat, n in sorted(cat_raw.items()):
        log(f"  {cat:>30s} : {n}")
    log(f"\nKept after |pampa_diff| >= {PAMPA_DIFF_MIN}: {sum(cat_kept.values())}")
    for cat, n in sorted(cat_kept.items()):
        log(f"  {cat:>30s} : {n}")

    df_out = pd.DataFrame(rows, columns=[
        "id_i", "id_j", "name_i", "name_j",
        "position", "monomer_i", "monomer_j", "category", "n_changes",
        "pampa_i", "pampa_j", "pampa_diff",
        "cotest_any", "cotest_splits",
    ])
    with open(OUT_PATH, "wb") as f:
        pickle.dump(df_out, f)

    dt = time.time() - t0
    log(f"\nSaved {len(df_out)} Wang pairs to {OUT_PATH}  ({dt:.2f}s)")
    log("\nBreakdown by category:")
    log(str(df_out.groupby(["n_changes", "category"]).size()))
    log("\ncotest_any breakdown:")
    log(str(df_out.groupby(["category", "cotest_any"]).size()))
    log("\nposition breakdown:")
    log(str(df_out.groupby(["category", "position"]).size()))

    logf.close()


def categorize_pair(code_i: str, code_j: str) -> tuple[str, int]:
    """Return (category, n_changes) for a Hamming-1 monomer pair.

    Considers three independent properties: D/L stereo, N-methylation,
    residue identity. Each can change independently at the differing
    position, giving 7 categories (3 single + 3 double + 1 triple).
    """
    res_i, dI, mI = decode_monomer(code_i)
    res_j, dJ, mJ = decode_monomer(code_j)
    parts = []
    if dI != dJ:
        parts.append("D/L flip")
    if mI != mJ:
        parts.append("methylation")
    if res_i != res_j:
        parts.append("residue substitution")
    if not parts:
        raise ValueError(f"identical monomer decode for {code_i!r} vs {code_j!r}")
    return (" + ".join(parts), len(parts))


def decode_monomer(code: str) -> tuple[str, bool, bool]:
    if code == "Sar":
        return ("G", False, True)
    if code.startswith("Me_d"):
        return (code[4:], True, True)
    if code.startswith("Me_"):
        return (code[3:], False, True)
    if code.startswith("me"):
        return (code[2:], False, True)
    if code.startswith("d") and len(code) > 1 and code[1].isupper():
        return (code[1:], True, False)
    return (code, False, False)


if __name__ == "__main__":
    main()
