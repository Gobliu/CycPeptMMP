"""Aggregate the sign of D/L-flip effect on PAMPA across the 5 sources.

For each pure D/L-flip pair (rows with `category == 'D/L flip'` in
`<source>_pairs.pkl`), identify the D-stereo and L-stereo peptide using
`decode_monomer`, compute

    delta_DL = pampa(L) - pampa(D)

(positive means L is more permeable, i.e. D->L raises PAMPA), and bin
each pair into one of three buckets:

    positive   if  delta_DL > +TAU   (D->L raises PAMPA)
    hard       if  |delta_DL| <= TAU (within measurement noise)
    negative   if  delta_DL < -TAU   (D->L lowers PAMPA)

TAU defaults to 0.3 (~1 sigma for the difference of two Lokey-lab PAMPA
measurements; matches the previously-used pair filter).

Aggregations: total, by source, by residue family at the flipping
position (Pro / Leu / Ala / NMe-L / etc.), and by (source, position)
restricted to positions with at least 50 pairs.

Input:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/<source>_pairs.pkl
    for source in {wang, naylor, kelly, furukawa, townsend}
Output:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/dl_flip_effect_signs.log
"""
import pickle
from pathlib import Path

import pandas as pd


DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
LOG_PATH = DATA_DIR / "dl_flip_effect_signs.log"

SOURCES = ["wang", "naylor", "kelly", "furukawa", "townsend"]
TAU = 0.3
MIN_PAIRS_PER_POSITION = 50


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df = collect_dl_flip_pairs(log)
    df = annotate_signed_delta_and_family(df)
    df["bucket"] = df["delta_DL"].apply(bucket_for)

    log(f"\nTotal pure D/L-flip pairs: {len(df):,}  (TAU = {TAU})\n")
    print_aggregate(df, log)
    print_by_source(df, log)
    print_by_residue_family(df, log)
    print_by_source_position(df, log, min_pairs=MIN_PAIRS_PER_POSITION)

    logf.close()


def collect_dl_flip_pairs(log) -> pd.DataFrame:
    parts = []
    for src in SOURCES:
        path = DATA_DIR / f"{src}_pairs.pkl"
        with open(path, "rb") as f:
            df = pickle.load(f)
        if "category" not in df.columns:
            log(f"  {src:>10s} : skipped (no `category` column)")
            continue
        sub = df[df["category"] == "D/L flip"].copy()
        sub["source"] = src
        log(f"  {src:>10s} : {len(sub):>6,d} D/L-flip pairs")
        parts.append(sub)
    out = pd.concat(parts, ignore_index=True, sort=False)
    return out


def annotate_signed_delta_and_family(df: pd.DataFrame) -> pd.DataFrame:
    def annotate(row: pd.Series) -> pd.Series:
        res_i, di, mi = decode_monomer(row["monomer_i"])
        res_j, dj, mj = decode_monomer(row["monomer_j"])
        if di == dj:
            raise ValueError(
                f"D/L-flip pair has same stereo for both monomers: "
                f"{row['monomer_i']!r} vs {row['monomer_j']!r}"
            )
        if di:
            delta = row["pampa_j"] - row["pampa_i"]
        else:
            delta = row["pampa_i"] - row["pampa_j"]
        family = ("NMe-" if mi else "") + res_i
        return pd.Series({
            "delta_DL": float(delta),
            "residue_family": family,
            "residue": res_i,
            "methylated": bool(mi),
        })

    extras = df.apply(annotate, axis=1)
    return pd.concat([df, extras], axis=1)


def bucket_for(delta: float) -> str:
    if delta > TAU:
        return "positive"
    if delta < -TAU:
        return "negative"
    return "hard"


def print_aggregate(df: pd.DataFrame, log) -> None:
    log("=== Overall ===")
    counts = df["bucket"].value_counts().reindex(
        ["positive", "hard", "negative"]
    ).fillna(0).astype(int)
    n = len(df)
    pct = (counts / n * 100).round(1)
    for b in ["positive", "hard", "negative"]:
        log(f"  {b:>10s}: {counts[b]:>6d}  ({pct[b]:>5.1f}%)")
    log(
        f"  delta_DL: mean={df['delta_DL'].mean():+.4f}  "
        f"median={df['delta_DL'].median():+.4f}  "
        f"std={df['delta_DL'].std():.4f}\n"
    )


def print_by_source(df: pd.DataFrame, log) -> None:
    log("=== By source ===")
    log(f"  {'source':>10s} {'pos':>6s} {'hard':>6s} {'neg':>6s} {'total':>6s}  "
        f"{'%pos':>6s} {'%hard':>6s} {'%neg':>6s}  mean_delta")
    for src, sub in df.groupby("source"):
        c = sub["bucket"].value_counts().reindex(
            ["positive", "hard", "negative"]
        ).fillna(0).astype(int)
        p = (c / len(sub) * 100).round(1)
        log(f"  {src:>10s} {c['positive']:>6d} {c['hard']:>6d} {c['negative']:>6d} "
            f"{len(sub):>6d}  {p['positive']:>5.1f}% {p['hard']:>5.1f}% "
            f"{p['negative']:>5.1f}%  {sub['delta_DL'].mean():+.4f}")
    log("")


def print_by_residue_family(df: pd.DataFrame, log) -> None:
    log("=== By residue family at the flipping position ===")
    log(f"  {'family':>10s} {'pos':>6s} {'hard':>6s} {'neg':>6s} {'total':>6s}  "
        f"{'%pos':>6s} {'%hard':>6s} {'%neg':>6s}  mean_delta")
    for fam, sub in df.groupby("residue_family"):
        c = sub["bucket"].value_counts().reindex(
            ["positive", "hard", "negative"]
        ).fillna(0).astype(int)
        p = (c / len(sub) * 100).round(1)
        log(f"  {fam:>10s} {c['positive']:>6d} {c['hard']:>6d} {c['negative']:>6d} "
            f"{len(sub):>6d}  {p['positive']:>5.1f}% {p['hard']:>5.1f}% "
            f"{p['negative']:>5.1f}%  {sub['delta_DL'].mean():+.4f}")
    log("")


def print_by_source_position(df: pd.DataFrame, log, min_pairs: int) -> None:
    log(f"=== By (source, position) — positions with > {min_pairs} pairs ===")
    log(f"  {'source':>10s} {'pos':>4s} {'pos':>6s} {'hard':>6s} {'neg':>6s} "
        f"{'total':>6s}  {'%pos':>6s} {'%neg':>6s}  mean_delta")
    for (src, pos), sub in df.groupby(["source", "position"]):
        if len(sub) < min_pairs:
            continue
        c = sub["bucket"].value_counts().reindex(
            ["positive", "hard", "negative"]
        ).fillna(0).astype(int)
        p = (c / len(sub) * 100).round(1)
        log(f"  {src:>10s} {pos:>4d} {c['positive']:>6d} {c['hard']:>6d} "
            f"{c['negative']:>6d} {len(sub):>6d}  {p['positive']:>5.1f}% "
            f"{p['negative']:>5.1f}%  {sub['delta_DL'].mean():+.4f}")
    log("")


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
