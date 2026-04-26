"""Enumerate Furukawa Hamming-1 modification pairs (Sequence-based, HELM-verified).

Furukawa's 688 CycPeptMPDB rows are head-to-tail amide cyclic hexamers
(HELM connectivity `1:R1-6:R2`) split across two libraries:

  Library 1 (400 rows, 10 sub-libraries 1.1-1.10): position 3 fixed at meL,
    position 4 at Nle, position 5 at dP. Variable: position 1 in
    {L, A, F, Nal} (all L-stereo); position 2 in 10 peptoids; position 6
    in 10 peptoids (one peptoid identity per sub-library at position 6).
  Library 2 (288 rows, 8 sub-libraries 2.1-2.8): position 4 fixed at Nle.
    Variable: position 1 in {A, dA, F, dF}; position 2 in 3 peptoids;
    position 3 in {L, dL, meL, Me_dL} (the trailing H/Me suffix in the
    name flips this methyl state); position 5 in {P, dP}; position 6 in
    3 peptoids. Sub-library encodes the (Leu3 stereo, R1 stereo,
    Pro5 stereo) triple.

The compound number in Library 2 names does NOT pair H and Me forms by
construction: `<sublib>-<NN>H` and `<sublib>-<NN>Me` often differ at
positions 2 and/or 6 in addition to the methyl flip at position 3, so
they are not always 1-position pairs. This script ignores the name
pattern and pairs by Hamming-1 on the residue list.

Pair discovery uses the `Sequence` column. For every pair the script also
reads the HELM column for both peptides and verifies that
(a) Sequence-derived monomers agree with HELM body monomers (per-row,
    pre-loop check), and
(b) paired peptides have identical HELM connectivity blocks.

Categorisation uses the same 7-bucket taxonomy as Wang/Naylor: each pair
gets a label combining the three independent properties at the differing
position (D/L stereo, N-methylation, residue identity), with
`n_changes` in {1, 2, 3}. Peptoid codes (`Bn_Gly`, `Mono38`, etc.) decode
as residues with no D/L and no methyl, so peptoid changes register as
pure "residue substitution".

Filters: |pampa_diff| >= PAMPA_DIFF_MIN.

Input:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv
Output:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/furukawa_pairs.pkl
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/furukawa_pairs.log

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
OUT_PATH = DATA_DIR / "furukawa_pairs.pkl"
LOG_PATH = DATA_DIR / "furukawa_pairs.log"

PAMPA_DIFF_MIN = 0.0  # no filter; consumer applies df[df.pampa_diff.abs() >= ...]
SOURCE = "2016_Furukawa"

HELM_RE = re.compile(r"^PEPTIDE\d+\{([^}]*)\}\$(.*?)\$\$\$$")
CONN_ID_RE = re.compile(r"PEPTIDE\d+,PEPTIDE\d+,")
NAME_RE = re.compile(r"^(\d+)\.(\d+)-(\d+)([HM]e?)?$")


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df = pd.read_csv(CSV_PATH)
    furukawa = df[df["Source"] == SOURCE].reset_index(drop=True)
    log(f"Loaded {len(furukawa)} Furukawa peptides from {CSV_PATH}")

    # Parse names into (library, sublib).
    parsed_names = furukawa["Original_Name_in_Source_Literature"].str.extract(NAME_RE)
    if parsed_names[0].isna().any():
        bad = furukawa.loc[parsed_names[0].isna(), "Original_Name_in_Source_Literature"]
        raise ValueError(f"{len(bad)} Furukawa names do not match <library>.<sublib>-<cpd>[H|Me] pattern, e.g. {list(bad.head())}")
    furukawa["library"] = parsed_names[0]
    furukawa["sublib"] = parsed_names[0] + "." + parsed_names[1]

    # Parse Sequence and HELM independently, then cross-verify.
    furukawa["seq_monomers"] = furukawa["Sequence"].apply(lambda s: tuple(ast.literal_eval(s)))
    parsed_helm = furukawa["HELM"].apply(parse_helm)
    furukawa["helm_monomers"] = parsed_helm.apply(lambda x: x[0])
    furukawa["helm_conn"] = parsed_helm.apply(lambda x: x[1])

    mismatched = furukawa[furukawa["seq_monomers"] != furukawa["helm_monomers"]]
    if len(mismatched) > 0:
        raise ValueError(
            f"Sequence/HELM monomer mismatch in {len(mismatched)} rows; "
            f"first: id={mismatched.iloc[0]['CycPeptMPDB_ID']}, "
            f"seq={mismatched.iloc[0]['seq_monomers']}, "
            f"helm={mismatched.iloc[0]['helm_monomers']}"
        )
    log(f"Sequence/HELM monomer agreement: {len(furukawa)}/{len(furukawa)} (all rows)")

    lengths = furukawa["seq_monomers"].apply(len).unique()
    if len(lengths) != 1:
        raise ValueError(f"Furukawa has mixed peptide lengths: {lengths}")
    conns = furukawa["helm_conn"].unique()
    if len(conns) != 1:
        raise ValueError(f"Furukawa has mixed connectivity blocks: {conns}")
    log(f"All peptides are length {int(lengths[0])} with HELM connectivity '{conns[0]}'")
    log(f"Library counts: {dict(furukawa['library'].value_counts().sort_index())}")

    split_cols = [f"strat_split_{i}" for i in range(10)]
    test_mask = np.stack(
        [(furukawa[c].values == "test") for c in split_cols], axis=1
    )

    monomers = furukawa["seq_monomers"].tolist()
    helm_conns = furukawa["helm_conn"].tolist()
    ids = furukawa["CycPeptMPDB_ID"].to_numpy()
    names = furukawa["Original_Name_in_Source_Literature"].to_numpy()
    libs = furukawa["library"].to_numpy()
    sublibs = furukawa["sublib"].to_numpy()
    pampa = furukawa["PAMPA"].to_numpy()
    N = len(furukawa)

    rows: list[tuple] = []
    raw_total = 0
    cat_raw = Counter()
    cat_kept = Counter()
    cross_lib_count = 0

    t0 = time.time()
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
        if libs[i] != libs[j]:
            cross_lib_count += 1

        dpampa = float(pampa[i] - pampa[j])
        if abs(dpampa) < PAMPA_DIFF_MIN:
            continue
        cat_kept[category] += 1

        cotest = test_mask[i] & test_mask[j]
        cotest_splits = [s for s in range(10) if cotest[s]]
        rows.append((
            int(ids[i]), int(ids[j]),
            str(names[i]), str(names[j]),
            str(libs[i]), str(libs[j]),
            str(sublibs[i]), str(sublibs[j]),
            k + 1, str(a[k]), str(b[k]), category, n_changes,
            float(pampa[i]), float(pampa[j]), dpampa,
            bool(cotest.any()), cotest_splits,
        ))

    log(f"\nHamming-1 pairs (raw, no PAMPA filter): {raw_total}  ({cross_lib_count} cross-library)")
    for cat, n in sorted(cat_raw.items()):
        log(f"  {cat:>50s} : {n}")
    log(f"\nKept after |pampa_diff| >= {PAMPA_DIFF_MIN}: {sum(cat_kept.values())}")
    for cat, n in sorted(cat_kept.items()):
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
    log(f"\nSaved {len(df_out)} Furukawa pairs to {OUT_PATH}  ({dt:.2f}s)")
    log("\nBreakdown by (n_changes, category):")
    log(str(df_out.groupby(["n_changes", "category"]).size()))
    log("\nBreakdown by (library_i, library_j):")
    log(str(df_out.groupby(["library_i", "library_j"]).size()))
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
