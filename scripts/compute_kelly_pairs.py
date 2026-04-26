"""Enumerate Kelly Hamming-1 modification pairs (Sequence-based, HELM-verified).

Kelly's 1396 CycPeptMPDB rows are lariat-ester cyclic peptides spread
across four library scaffolds:

  Library 1 (1098 rows): scaffold {ac-, P/dP, meL/Me_dL, T, vL, vL, vL,
    vA, L/dL, P/dP} where positions 2, 3, 9, 10 carry the four
    sub-library-controlled stereo bits (16 sub-libraries) and positions
    5, 6, 7, 8 are the variable Leu/Ala pool (each 1 of 4 options:
    L, dL, meL/Me_dL, A, dA, meA/Me_dA). HELM connectivity: 4:R3-10:R2
    (Thr side-chain ester to position-10 backbone — the lariat).

  Library 2 (85 rows): scaffold {ac-, P, T, Me_dL, vL, vL, vL, vA, L,
    dP}. HELM: 3:R3-10:R2.
  Library 3 (128 rows): scaffold {ac-, P, T, dL, vL, vL, vL, vA, L, dP}
    — same as L2 except position 4 is dL (no methyl) instead of Me_dL.
    HELM: 3:R3-10:R2.
  Library 4 (85 rows): scaffold {ac-, T, P, Me_dL, vL, vL, vL, vA, L,
    dP} — same as L2 except positions 2 and 3 carry T and P (vs P and T
    in L2/L3). HELM: 2:R3-10:R2.

In CycPeptMPDB each Sequence has length 10 (the leading `ac-` encodes
the N-terminal acetyl group). HELM connectivity differs per library, so
the per-pair connectivity check naturally restricts cross-library
Hamming-1 pairs to L2 <-> L3 (the only library combination that shares
'3:R3-10:R2'); L1, L4, and L1<->{L2,L3,L4} are blocked because their
connectivity strings differ.

Pair discovery uses the `Sequence` column. Per-row Sequence/HELM body
monomer agreement is verified, and per-pair HELM connectivity must
match.

Categorisation uses the standard 7-bucket taxonomy (D/L stereo,
N-methylation, residue identity; n_changes in {1, 2, 3}). No
|pampa_diff| filter; consumers can apply one with
`df[df.pampa_diff.abs() >= ...]` at use time.

Sub-library:
  L1: derived from sequence positions 2, 3, 9, 10 (the four
      stereo-controlled positions): "L1/<seq[1]>/<seq[2]>/<seq[8]>/<seq[9]>".
  L2 / L3 / L4: sub-library = library code.

Input:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv
Output:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_pairs.pkl
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/kelly_pairs.log

Output columns:
  id_i, id_j, name_i, name_j,
  library_i, library_j, sublib_i, sublib_j,
  position, monomer_i, monomer_j, category, n_changes,
  pampa_i, pampa_j, pampa_diff,
  cotest_any, cotest_splits
"""
import ast
import pickle
import re
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH = DATA_DIR / "CycPeptMPDB-4D.csv"
OUT_PATH = DATA_DIR / "kelly_pairs.pkl"
LOG_PATH = DATA_DIR / "kelly_pairs.log"

SOURCE = "2021_Kelly"
HELM_RE = re.compile(r"^PEPTIDE\d+\{([^}]*)\}\$(.*?)\$\$\$$")
CONN_ID_RE = re.compile(r"PEPTIDE\d+,PEPTIDE\d+,")
NAME_RE = re.compile(r"^(L\d+)_")


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df = pd.read_csv(CSV_PATH)
    kelly = df[df["Source"] == SOURCE].reset_index(drop=True)
    log(f"Loaded {len(kelly)} Kelly peptides from {CSV_PATH}")

    parsed_lib = kelly["Original_Name_in_Source_Literature"].str.extract(NAME_RE)
    if parsed_lib[0].isna().any():
        bad = kelly.loc[parsed_lib[0].isna(), "Original_Name_in_Source_Literature"]
        raise ValueError(
            f"{len(bad)} Kelly names do not match L<n>_... pattern, "
            f"e.g. {list(bad.head())}"
        )
    kelly["library"] = parsed_lib[0]

    kelly["seq_monomers"] = kelly["Sequence"].apply(lambda s: tuple(ast.literal_eval(s)))
    parsed_helm = kelly["HELM"].apply(parse_helm)
    kelly["helm_monomers"] = parsed_helm.apply(lambda x: x[0])
    kelly["helm_conn"] = parsed_helm.apply(lambda x: x[1])

    mismatched = kelly[kelly["seq_monomers"] != kelly["helm_monomers"]]
    if len(mismatched) > 0:
        raise ValueError(
            f"Sequence/HELM monomer mismatch in {len(mismatched)} rows; "
            f"first: id={mismatched.iloc[0]['CycPeptMPDB_ID']}, "
            f"seq={mismatched.iloc[0]['seq_monomers']}, "
            f"helm={mismatched.iloc[0]['helm_monomers']}"
        )
    log(f"Sequence/HELM monomer agreement: {len(kelly)}/{len(kelly)} (all rows)")

    lengths = kelly["seq_monomers"].apply(len).unique()
    if len(lengths) != 1:
        raise ValueError(f"Kelly has mixed peptide lengths: {lengths}")
    log(f"All peptides are length {int(lengths[0])} (incl. leading 'ac-' acetyl)")
    log(f"Library counts: {dict(kelly['library'].value_counts().sort_index())}")

    log(f"\nHELM connectivity per library:")
    for lib in sorted(kelly["library"].unique()):
        conns = kelly.loc[kelly["library"] == lib, "helm_conn"].unique()
        if len(conns) != 1:
            raise ValueError(f"Library {lib} has multiple HELM connectivities: {conns}")
        log(f"  {lib}: {conns[0]!r}")

    kelly["sublib"] = kelly.apply(derive_sublib, axis=1)
    sublibs = kelly["sublib"].value_counts().sort_index()
    log(f"\nUnique sub-libraries: {len(sublibs)} (expected 16 + 3 = 19)")
    for sl, n in sublibs.items():
        log(f"  {sl} : {n}")

    split_cols = [f"strat_split_{i}" for i in range(10)]
    test_mask = np.stack(
        [(kelly[c].values == "test") for c in split_cols], axis=1
    )

    monomers = kelly["seq_monomers"].tolist()
    helm_conns = kelly["helm_conn"].tolist()
    ids = kelly["CycPeptMPDB_ID"].to_numpy()
    names = kelly["Original_Name_in_Source_Literature"].to_numpy()
    libs = kelly["library"].to_numpy()
    sublibs_arr = kelly["sublib"].to_numpy()
    pampa = kelly["PAMPA"].to_numpy()
    N = len(kelly)

    rows: list[tuple] = []
    cat_counts = Counter()
    cross_lib_count = 0
    rejected_conn_count = 0

    log(f"\nEnumerating Hamming-1 pairs ({N} peptides, "
        f"{N*(N-1)//2:,} candidate pairs)...")
    t0 = time.time()
    for i, j in combinations(range(N), 2):
        a, b = monomers[i], monomers[j]
        diffs = [k for k in range(len(a)) if a[k] != b[k]]
        if len(diffs) != 1:
            continue
        k = diffs[0]

        if helm_conns[i] != helm_conns[j]:
            rejected_conn_count += 1
            continue

        category, n_changes = categorize_pair(a[k], b[k])
        cat_counts[category] += 1
        if libs[i] != libs[j]:
            cross_lib_count += 1

        dpampa = float(pampa[i] - pampa[j])
        cotest = test_mask[i] & test_mask[j]
        cotest_splits = [s for s in range(10) if cotest[s]]
        rows.append((
            int(ids[i]), int(ids[j]),
            str(names[i]), str(names[j]),
            str(libs[i]), str(libs[j]),
            str(sublibs_arr[i]), str(sublibs_arr[j]),
            k + 1, str(a[k]), str(b[k]), category, n_changes,
            float(pampa[i]), float(pampa[j]), dpampa,
            bool(cotest.any()), cotest_splits,
        ))

    log(f"\nHamming-1 pairs: {len(rows):,}  "
        f"({cross_lib_count} cross-library; "
        f"{rejected_conn_count} blocked by HELM connectivity check)")
    for cat, n in sorted(cat_counts.items()):
        log(f"  {cat:>50s} : {n}")

    df_out = pd.DataFrame(rows, columns=[
        "id_i", "id_j", "name_i", "name_j",
        "library_i", "library_j", "sublib_i", "sublib_j",
        "position", "monomer_i", "monomer_j", "category", "n_changes",
        "pampa_i", "pampa_j", "pampa_diff",
        "cotest_any", "cotest_splits",
    ])
    with open(OUT_PATH, "wb") as f:
        pickle.dump(df_out, f)

    dt = time.time() - t0
    log(f"\nSaved {len(df_out):,} Kelly pairs to {OUT_PATH}  ({dt:.2f}s)")
    log("\nBreakdown by (n_changes, category):")
    log(str(df_out.groupby(["n_changes", "category"]).size()))
    log("\nBreakdown by (library_i, library_j):")
    log(str(df_out.groupby(["library_i", "library_j"]).size()))
    log("\nBreakdown by (category, position):")
    log(str(df_out.groupby(["category", "position"]).size()))
    log("\ncotest_any breakdown:")
    log(str(df_out.groupby(["category", "cotest_any"]).size()))

    logf.close()


def derive_sublib(row: pd.Series) -> str:
    """Recover sub-library code from sequence at the kept-separate positions.

    L1: 16 sub-libraries from a 4-bit stereo encoding at sequence
        positions 2, 3, 9, 10 (= scaffold positions Pro1, MeLeu2, Leu8,
        Pro9); the remaining variable positions 5-8 are the within-
        sub-library pool.
    L2 / L3 / L4: no further sub-library structure beyond the library code.
    """
    seq = row["seq_monomers"]
    lib = row["library"]
    if lib == "L1":
        return f"L1/{seq[1]}/{seq[2]}/{seq[8]}/{seq[9]}"
    if lib in ("L2", "L3", "L4"):
        return lib
    raise ValueError(f"Unexpected Kelly library: {lib!r}")


def parse_helm(s: str) -> tuple[tuple[str, ...], str]:
    """Return (monomer tuple, normalized connectivity) from a HELM string."""
    m = HELM_RE.match(s)
    if m is None:
        raise ValueError(f"HELM did not match expected pattern: {s!r}")
    body, conn = m.group(1), m.group(2)
    monomers = []
    for tok in body.split("."):
        if tok.startswith("[") and tok.endswith("]"):
            monomers.append(tok[1:-1])
        else:
            monomers.append(tok)
    conn_norm = CONN_ID_RE.sub("", conn)
    return tuple(monomers), conn_norm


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
