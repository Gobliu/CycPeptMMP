"""Enumerate Naylor Hamming-1 modification pairs (Sequence-based, HELM-verified).

Naylor's 54 CycPeptMPDB rows are head-to-tail amide cyclic hexapeptides
(HELM connectivity `1:R1-6:R2`). The dataset has two scaffold families:

  - 1NMe3: heavily N-methylated, e.g. [L, Me_dL, meL, L, dP, meF]
  - 1NMe3perNH: mostly NH amides preserved, e.g. [L, dL, L, L, dP, Y]

These two families differ at multiple positions simultaneously, so
cross-family pairs are never Hamming-1 and do not appear here.

Pair discovery uses the `Sequence` column. For every Hamming-1 pair the
script also reads the `HELM` column for both peptides and verifies that
(a) the two peptides have identical HELM connectivity blocks and
(b) the per-position HELM monomers match the residue list parsed from
`Sequence`. Mismatches raise an error.

Categorisation uses the same 7-bucket taxonomy as `compute_wang_pairs.py`:
each pair gets a label from the three independent properties at the
differing position (D/L, methylation, residue identity), with
`n_changes` ∈ {1, 2, 3}.

Filters: |pampa_diff| >= PAMPA_DIFF_MIN.

Input:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv
Output:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/naylor_pairs.pkl
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/naylor_pairs.log

Output columns:
  id_i, id_j, name_i, name_j,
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
OUT_PATH = DATA_DIR / "naylor_pairs.pkl"
LOG_PATH = DATA_DIR / "naylor_pairs.log"

PAMPA_DIFF_MIN = 0.0  # no filter; consumer applies df[df.pampa_diff.abs() >= ...]
SOURCE = "2018_Naylor"

HELM_RE = re.compile(r"^PEPTIDE\d+\{([^}]*)\}\$(.*?)\$\$\$$")
CONN_ID_RE = re.compile(r"PEPTIDE\d+,PEPTIDE\d+,")


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df = pd.read_csv(CSV_PATH)
    naylor = df[df["Source"] == SOURCE].reset_index(drop=True)
    log(f"Loaded {len(naylor)} Naylor peptides from {CSV_PATH}")

    # Parse Sequence and HELM independently, then cross-verify.
    naylor["seq_monomers"] = naylor["Sequence"].apply(lambda s: tuple(ast.literal_eval(s)))
    parsed = naylor["HELM"].apply(parse_helm)
    naylor["helm_monomers"] = parsed.apply(lambda x: x[0])
    naylor["helm_conn"] = parsed.apply(lambda x: x[1])

    mismatched = naylor[naylor["seq_monomers"] != naylor["helm_monomers"]]
    if len(mismatched) > 0:
        raise ValueError(
            f"Sequence/HELM monomer mismatch in {len(mismatched)} rows; "
            f"first: id={mismatched.iloc[0]['CycPeptMPDB_ID']}, "
            f"seq={mismatched.iloc[0]['seq_monomers']}, "
            f"helm={mismatched.iloc[0]['helm_monomers']}"
        )
    log(f"Sequence/HELM monomer agreement: {len(naylor)}/{len(naylor)} (all rows)")

    lengths = naylor["seq_monomers"].apply(len).unique()
    if len(lengths) != 1:
        raise ValueError(f"Naylor has mixed peptide lengths: {lengths}")
    log(f"All peptides are length {int(lengths[0])} with HELM connectivity '{naylor['helm_conn'].iloc[0]}'")

    split_cols = [f"strat_split_{i}" for i in range(10)]
    test_mask = np.stack(
        [(naylor[c].values == "test") for c in split_cols], axis=1
    )

    monomers = naylor["seq_monomers"].tolist()
    conns = naylor["helm_conn"].tolist()
    ids = naylor["CycPeptMPDB_ID"].to_numpy()
    names = naylor["Original_Name_in_Source_Literature"].to_numpy()
    pampa = naylor["PAMPA"].to_numpy()
    N = len(naylor)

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

        # HELM verification per pair: same connectivity is required for the
        # comparison to be physically meaningful.
        if conns[i] != conns[j]:
            raise ValueError(
                f"Hamming-1 pair on Sequence has mismatched HELM connectivity: "
                f"{names[i]} ({conns[i]}) vs {names[j]} ({conns[j]})"
            )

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
        log(f"  {cat:>50s} : {n}")
    log(f"\nKept after |pampa_diff| >= {PAMPA_DIFF_MIN}: {sum(cat_kept.values())}")
    for cat, n in sorted(cat_kept.items()):
        log(f"  {cat:>50s} : {n}")

    df_out = pd.DataFrame(rows, columns=[
        "id_i", "id_j", "name_i", "name_j",
        "position", "monomer_i", "monomer_j", "category", "n_changes",
        "pampa_i", "pampa_j", "pampa_diff",
        "cotest_any", "cotest_splits",
    ])
    with open(OUT_PATH, "wb") as f:
        pickle.dump(df_out, f)

    dt = time.time() - t0
    log(f"\nSaved {len(df_out)} Naylor pairs to {OUT_PATH}  ({dt:.2f}s)")
    log("\nBreakdown by (n_changes, category):")
    log(str(df_out.groupby(["n_changes", "category"]).size()))
    log("\ncotest_any breakdown:")
    log(str(df_out.groupby(["category", "cotest_any"]).size()))
    log("\nposition breakdown:")
    log(str(df_out.groupby(["category", "position"]).size()))

    logf.close()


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
