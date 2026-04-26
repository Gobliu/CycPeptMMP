"""Enumerate Townsend Hamming-1 modification pairs (Sequence-based, HELM-verified).

Townsend's 2960 CycPeptMPDB rows split into two libraries by length:

  Hexamer library (1041 rows, 12 sub-libraries, 150 theoretical compounds
    each = 5 x 6 x 5):
      pos 1 = Y1 (kept-separate amine, 6 options: A, dA, meA, Me_dA,
              bHph, Pr_Gly)
      pos 2 = X2 (pool, 5 options: L, dL, meL, Me_dL, Bn_Gly)
      pos 3 = X3 (pool, 6 options: L, dL, meL, Me_dL, Bn_Gly, bHph)
      pos 4 = Pro4 (kept-separate stereo, 2 options: P, dP)
      pos 5 = X5 (pool, 5 options: L, dL, meL, Me_dL, Bn_Gly)
      pos 6 = L-Phe6 (fixed: F, resin)
    Sub-library = (Y1 amine, Pro4 stereo) -> 6 * 2 = 12.
    HELM connectivity: 1:R1-6:R2 (head-to-tail amide cycle).

  Heptamer library (1919 rows, 24 sub-libraries, 150 each = 5 x 6 x 5):
      pos 1 = Pro1 (kept-separate stereo, 2 options)
      pos 2 = Y2 (kept-separate amine, 6 options)
      pos 3 = X3 (pool, 5 options)
      pos 4 = X4 (pool, 6 options)
      pos 5 = Pro5 (kept-separate stereo, 2 options)
      pos 6 = X6 (pool, 5 options)
      pos 7 = L-Phe7 (fixed: F, resin)
    Sub-library = (Pro1 stereo, Y2 amine, Pro5 stereo) -> 2 * 6 * 2 = 24.
    HELM connectivity: 1:R1-7:R2.

Names in CycPeptMPDB-4D are sequential (`hexa_NNNN`, `hepta_NNNN`) and
do NOT encode library or sub-library; both are recovered from the
residue list at the kept-separate positions.

Pair discovery uses the `Sequence` column. For every pair the script also
reads HELM and verifies that
(a) Sequence-derived monomers agree with HELM body monomers per row, and
(b) paired peptides have identical HELM connectivity blocks (which by
    construction implies identical length, since hex and hep have
    different connectivity).

Categorisation uses the same 7-bucket taxonomy as Furukawa/Kelly/
Wang/Naylor: each pair gets a label combining the three independent
properties at the differing position (D/L stereo, N-methylation, residue
identity), with `n_changes` in {1, 2, 3}. Peptoid codes (`Bn_Gly`,
`Pr_Gly`) decode as residues with no D/L and no methyl, so peptoid
changes register as pure "residue substitution".

Filter: |pampa_diff| >= PAMPA_DIFF_MIN.

Input:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv
Output:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/townsend_pairs.pkl
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/townsend_pairs.log

Output columns:
  id_i, id_j, name_i, name_j,
  length, sublib_i, sublib_j,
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
OUT_PATH = DATA_DIR / "townsend_pairs.pkl"
LOG_PATH = DATA_DIR / "townsend_pairs.log"

PAMPA_DIFF_MIN = 0.0  # no filter; consumer applies df[df.pampa_diff.abs() >= ...]
SOURCE = "2020_Townsend"

HEX_CONN = "1:R1-6:R2"
HEP_CONN = "1:R1-7:R2"

HELM_RE = re.compile(r"^PEPTIDE\d+\{([^}]*)\}\$(.*?)\$\$\$$")
CONN_ID_RE = re.compile(r"PEPTIDE\d+,PEPTIDE\d+,")


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df = pd.read_csv(CSV_PATH)
    townsend = df[df["Source"] == SOURCE].reset_index(drop=True)
    log(f"Loaded {len(townsend)} Townsend peptides from {CSV_PATH}")

    # Parse Sequence and HELM independently, then cross-verify.
    townsend["seq_monomers"] = townsend["Sequence"].apply(lambda s: tuple(ast.literal_eval(s)))
    parsed_helm = townsend["HELM"].apply(parse_helm)
    townsend["helm_monomers"] = parsed_helm.apply(lambda x: x[0])
    townsend["helm_conn"] = parsed_helm.apply(lambda x: x[1])

    mismatched = townsend[townsend["seq_monomers"] != townsend["helm_monomers"]]
    if len(mismatched) > 0:
        raise ValueError(
            f"Sequence/HELM monomer mismatch in {len(mismatched)} rows; "
            f"first: id={mismatched.iloc[0]['CycPeptMPDB_ID']}, "
            f"seq={mismatched.iloc[0]['seq_monomers']}, "
            f"helm={mismatched.iloc[0]['helm_monomers']}"
        )
    log(f"Sequence/HELM monomer agreement: {len(townsend)}/{len(townsend)} (all rows)")

    townsend["length"] = townsend["seq_monomers"].apply(len)
    expected_conn_for = {6: HEX_CONN, 7: HEP_CONN}
    bad_conn_rows = townsend[townsend.apply(
        lambda r: r["helm_conn"] != expected_conn_for[r["length"]], axis=1
    )]
    if len(bad_conn_rows) > 0:
        raise ValueError(
            f"{len(bad_conn_rows)} Townsend rows have unexpected HELM connectivity; "
            f"first: name={bad_conn_rows.iloc[0]['Original_Name_in_Source_Literature']}, "
            f"length={bad_conn_rows.iloc[0]['length']}, "
            f"helm_conn={bad_conn_rows.iloc[0]['helm_conn']!r}"
        )
    log(f"HELM connectivity by length: hex({HEX_CONN}) x {(townsend['length']==6).sum()}, "
        f"hep({HEP_CONN}) x {(townsend['length']==7).sum()}")

    townsend["sublib"] = townsend.apply(derive_sublib, axis=1)
    log(f"\nSub-library counts (hex):")
    for sl, n in townsend[townsend["length"]==6]["sublib"].value_counts().sort_index().items():
        log(f"  {sl} : {n}")
    log(f"Sub-library counts (hep):")
    for sl, n in townsend[townsend["length"]==7]["sublib"].value_counts().sort_index().items():
        log(f"  {sl} : {n}")

    split_cols = [f"strat_split_{i}" for i in range(10)]
    test_mask_full = np.stack(
        [(townsend[c].values == "test") for c in split_cols], axis=1
    )

    rows: list[tuple] = []
    raw_total = 0
    cat_raw = Counter()
    cat_kept = Counter()

    t0 = time.time()
    for length in (6, 7):
        sub = townsend[townsend["length"] == length].reset_index(drop=True)
        sub_test_mask = np.stack(
            [(sub[c].values == "test") for c in split_cols], axis=1
        )
        n_pairs_before = raw_total
        rows_before = len(rows)

        monomers = sub["seq_monomers"].tolist()
        helm_conns = sub["helm_conn"].tolist()
        ids = sub["CycPeptMPDB_ID"].to_numpy()
        names = sub["Original_Name_in_Source_Literature"].to_numpy()
        sublibs = sub["sublib"].to_numpy()
        pampa = sub["PAMPA"].to_numpy()
        N = len(sub)
        log(f"\nEnumerating Hamming-1 pairs for length={length} ({N} peptides, "
            f"{N*(N-1)//2:,} candidate pairs)...")

        for i, j in combinations(range(N), 2):
            a, b = monomers[i], monomers[j]
            diffs = [k for k in range(len(a)) if a[k] != b[k]]
            if len(diffs) != 1:
                continue
            k = diffs[0]

            if helm_conns[i] != helm_conns[j]:
                raise ValueError(
                    f"Hamming-1 pair on Sequence has mismatched HELM connectivity: "
                    f"{names[i]} ({helm_conns[i]}) vs {names[j]} ({helm_conns[j]})"
                )

            category, n_changes = categorize_pair(a[k], b[k])
            raw_total += 1
            cat_raw[category] += 1

            dpampa = float(pampa[i] - pampa[j])
            if abs(dpampa) < PAMPA_DIFF_MIN:
                continue
            cat_kept[category] += 1

            cotest = sub_test_mask[i] & sub_test_mask[j]
            cotest_splits = [s for s in range(10) if cotest[s]]
            rows.append((
                int(ids[i]), int(ids[j]),
                str(names[i]), str(names[j]),
                int(length),
                str(sublibs[i]), str(sublibs[j]),
                k + 1, str(a[k]), str(b[k]), category, n_changes,
                float(pampa[i]), float(pampa[j]), dpampa,
                bool(cotest.any()), cotest_splits,
            ))
        log(f"  length={length}: {raw_total - n_pairs_before:,} raw Hamming-1 pairs, "
            f"{len(rows) - rows_before:,} kept after |pampa_diff| >= {PAMPA_DIFF_MIN}")

    log(f"\nHamming-1 pairs (raw, no PAMPA filter): {raw_total:,}")
    for cat, n in sorted(cat_raw.items()):
        log(f"  {cat:>50s} : {n}")
    log(f"\nKept after |pampa_diff| >= {PAMPA_DIFF_MIN}: {sum(cat_kept.values()):,}")
    for cat, n in sorted(cat_kept.items()):
        log(f"  {cat:>50s} : {n}")

    df_out = pd.DataFrame(rows, columns=[
        "id_i", "id_j", "name_i", "name_j",
        "length", "sublib_i", "sublib_j",
        "position", "monomer_i", "monomer_j", "category", "n_changes",
        "pampa_i", "pampa_j", "pampa_diff",
        "cotest_any", "cotest_splits",
    ])
    with open(OUT_PATH, "wb") as f:
        pickle.dump(df_out, f)

    dt = time.time() - t0
    log(f"\nSaved {len(df_out):,} Townsend pairs to {OUT_PATH}  ({dt:.2f}s)")
    log("\nBreakdown by (length, n_changes, category):")
    log(str(df_out.groupby(["length", "n_changes", "category"]).size()))
    log("\nBreakdown by (length, position):")
    log(str(df_out.groupby(["length", "position"]).size()))
    log("\nBreakdown by (category, position) for length=6:")
    log(str(df_out[df_out["length"]==6].groupby(["category", "position"]).size()))
    log("\nBreakdown by (category, position) for length=7:")
    log(str(df_out[df_out["length"]==7].groupby(["category", "position"]).size()))
    log("\ncotest_any breakdown:")
    log(str(df_out.groupby(["category", "cotest_any"]).size()))

    logf.close()


def derive_sublib(row: pd.Series) -> str:
    """Recover sub-library code from the residues at kept-separate positions.

    Hex (length 6): sub-library = (Y1 amine at pos 1, Pro4 stereo at pos 4).
    Hep (length 7): sub-library = (Pro1 stereo at pos 1, Y2 amine at pos 2,
                                   Pro5 stereo at pos 5).
    """
    seq = row["seq_monomers"]
    if row["length"] == 6:
        return f"hex/{seq[0]}/{seq[3]}"
    if row["length"] == 7:
        return f"hep/{seq[0]}/{seq[1]}/{seq[4]}"
    raise ValueError(f"Unexpected Townsend length: {row['length']}")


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
