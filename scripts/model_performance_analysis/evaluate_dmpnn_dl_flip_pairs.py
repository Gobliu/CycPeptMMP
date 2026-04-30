"""Evaluate chemprop DMPNN baseline predictions on pure D/L-flip pairs.

For each pure D/L-flip pair across the 5 CycPeptMPDB-4D sources
(Wang / Naylor / Kelly / Furukawa / Townsend), if both peptides land in
the test set of the same stratified split (cotest for that split),
fetch the chemprop PAMPA_norm prediction for both peptides from that
split's test_predictions.csv and compute the predicted vs true
delta-PAMPA_norm.

Sign convention: delta = D-stereo PAMPA - L-stereo PAMPA. Positive means
the D-flip raises measured (or predicted) permeability. Matches the
Townsend SI Tables S4/S5 ("Substitution L -> D") and the rest of the
cyclic-peptide permeability literature. The unsigned magnitude
|delta| = High_PAMPA - Low_PAMPA is just abs(this column), so keeping
the signed form preserves the strictly-more-information direction.

D/L decoding uses the same `decode_monomer` rule as the pair-enumeration
scripts. For a pure D/L-flip pair, exactly one of `monomer_i`,
`monomer_j` decodes to D-stereo and the other to L-stereo, so the
assignment is unambiguous.

Input:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/CycPeptMPDB-4D.csv
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/<source>_pairs.pkl  for each source
  experiments/chemprop/baseline/split<i>/model_0/test_predictions.csv

Output:
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/dl_flip_pair_predictions.pkl
  /home/liuw/GitHub/Data/CycPeptMPDB_4D/dl_flip_pair_predictions.log

Output columns (one row per (pair, split) cotest observation):
  source, length, position, residue, methylated,
  id_D, id_L, name_D, name_L, monomer_D, monomer_L,
  split,
  pampa_norm_true_D, pampa_norm_true_L, delta_norm_true,
  pampa_norm_pred_D, pampa_norm_pred_L, delta_norm_pred,
  abs_err_delta, sign_correct
"""
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
DATA_DIR = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
CSV_PATH = DATA_DIR / "CycPeptMPDB-4D.csv"
EXP_DIR = REPO_ROOT / "experiments" / "chemprop" / "baseline"
OUT_PATH = DATA_DIR / "dl_flip_pair_predictions.pkl"
LOG_PATH = DATA_DIR / "dl_flip_pair_predictions.log"

PAIR_PKL_NAMES = {
    "wang": "wang_pairs.pkl",
    "naylor": "naylor_pairs.pkl",
    "kelly": "kelly_pairs.pkl",
    "furukawa": "furukawa_pairs.pkl",
    "townsend": "townsend_pairs.pkl",
}
N_SPLITS = 10


def main() -> None:
    logf = open(LOG_PATH, "w")
    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    df_full = pd.read_csv(CSV_PATH)
    log(f"Loaded {len(df_full)} peptides from {CSV_PATH}")

    pred_lookup = build_pred_lookup(df_full, log)
    dl_pairs = collect_dl_flip_pairs(log)

    rows = []
    n_pairs_with_cotest = 0
    n_per_source = Counter()
    for _, p in dl_pairs.iterrows():
        pampa_norm_true_i = lookup_true_norm(df_full, int(p["id_i"]))
        pampa_norm_true_j = lookup_true_norm(df_full, int(p["id_j"]))
        residue_i, d_i, m_i = decode_monomer(p["monomer_i"])
        residue_j, d_j, m_j = decode_monomer(p["monomer_j"])
        if d_i == d_j:
            raise ValueError(
                f"D/L-flip pair has same stereo for both monomers: "
                f"{p['monomer_i']!r} vs {p['monomer_j']!r} (decode {d_i}, {d_j})"
            )
        if d_i:
            id_D, id_L = int(p["id_i"]), int(p["id_j"])
            name_D, name_L = str(p["name_i"]), str(p["name_j"])
            mono_D, mono_L = str(p["monomer_i"]), str(p["monomer_j"])
            true_D, true_L = pampa_norm_true_i, pampa_norm_true_j
        else:
            id_D, id_L = int(p["id_j"]), int(p["id_i"])
            name_D, name_L = str(p["name_j"]), str(p["name_i"])
            mono_D, mono_L = str(p["monomer_j"]), str(p["monomer_i"])
            true_D, true_L = pampa_norm_true_j, pampa_norm_true_i

        cotest_splits = p["cotest_splits"] if isinstance(p["cotest_splits"], list) else []
        if not cotest_splits:
            continue
        n_pairs_with_cotest += 1
        n_per_source[p["source"]] += 1
        for s in cotest_splits:
            pred_D = pred_lookup[(s, id_D)]
            pred_L = pred_lookup[(s, id_L)]
            delta_true = true_D - true_L
            delta_pred = pred_D - pred_L
            rows.append({
                "source": p["source"],
                "length": int(p["length"]),
                "position": int(p["position"]),
                "residue": residue_i,
                "methylated": bool(m_i),
                "id_D": id_D, "id_L": id_L,
                "name_D": name_D, "name_L": name_L,
                "monomer_D": mono_D, "monomer_L": mono_L,
                "split": int(s),
                "pampa_norm_true_D": float(true_D),
                "pampa_norm_true_L": float(true_L),
                "delta_norm_true": float(delta_true),
                "pampa_norm_pred_D": float(pred_D),
                "pampa_norm_pred_L": float(pred_L),
                "delta_norm_pred": float(delta_pred),
                "abs_err_delta": float(abs(delta_pred - delta_true)),
                "sign_correct": bool(np.sign(delta_pred) == np.sign(delta_true)),
            })

    df_out = pd.DataFrame(rows)
    log(f"\nPure D/L-flip pairs total: {len(dl_pairs):,}")
    log(f"  with at least one cotest split: {n_pairs_with_cotest:,}")
    for src, n in sorted(n_per_source.items()):
        log(f"    {src:>10s} : {n}")
    log(f"  expanded into (pair, split) observations: {len(df_out):,}")

    if len(df_out) == 0:
        log("No cotest D/L-flip observations; nothing to evaluate.")
        with open(OUT_PATH, "wb") as f:
            pickle.dump(df_out, f)
        logf.close()
        return

    log("\n=== Aggregate metrics on (pair, split) observations ===")
    log_metrics(df_out, log)

    log("\n=== By source ===")
    for src, sub in df_out.groupby("source"):
        log(f"\n[{src}]  n={len(sub)}  unique pairs={sub.groupby(['id_D','id_L']).ngroups}")
        log_metrics(sub, log, indent="  ")

    log("\n=== By residue family ===")
    for (res, methylated), sub in df_out.groupby(["residue", "methylated"]):
        tag = f"{'NMe-' if methylated else ''}{res}"
        log(f"\n[{tag}]  n={len(sub)}")
        log_metrics(sub, log, indent="  ")

    log("\n=== Sign of true delta (D vs L permeability direction) ===")
    pos = (df_out["delta_norm_true"] > 0).sum()
    neg = (df_out["delta_norm_true"] < 0).sum()
    zero = (df_out["delta_norm_true"] == 0).sum()
    log(f"  true delta > 0  (D more permeable): {pos:,}  ({100*pos/len(df_out):.1f}%)")
    log(f"  true delta < 0  (L more permeable): {neg:,}  ({100*neg/len(df_out):.1f}%)")
    log(f"  true delta == 0                   : {zero:,}")

    with open(OUT_PATH, "wb") as f:
        pickle.dump(df_out, f)
    log(f"\nSaved {len(df_out):,} (pair, split) rows to {OUT_PATH}")
    logf.close()


def build_pred_lookup(df_full: pd.DataFrame, log) -> dict[tuple[int, int], float]:
    """Build {(split, CycPeptMPDB_ID): predicted PAMPA_norm} from chemprop test outputs."""
    lookup: dict[tuple[int, int], float] = {}
    for s in range(N_SPLITS):
        col = f"strat_split_{s}"
        test_rows = df_full[df_full[col] == "test"].reset_index(drop=True)
        pred_path = EXP_DIR / f"split{s}" / "model_0" / "test_predictions.csv"
        preds = pd.read_csv(pred_path)
        if len(preds) != len(test_rows):
            raise ValueError(
                f"Row count mismatch for split {s}: "
                f"test_rows={len(test_rows)} vs preds={len(preds)}"
            )
        if not (test_rows["SMILES"].values == preds["SMILES"].values).all():
            raise ValueError(f"SMILES order mismatch for split {s}")
        for cid, pred in zip(test_rows["CycPeptMPDB_ID"].values, preds["PAMPA_norm"].values):
            lookup[(s, int(cid))] = float(pred)
    log(f"Built prediction lookup: {len(lookup):,} (split, id) entries "
        f"across {N_SPLITS} splits")
    return lookup


def collect_dl_flip_pairs(log) -> pd.DataFrame:
    """Load each per-source pair pkl and concatenate the pure D/L-flip subset.

    All 5 sources (Wang / Naylor / Kelly / Furukawa / Townsend) now use
    the standard 7-bucket schema (`category`, `monomer_i`, `monomer_j`,
    `position`, ...). The defensive skip below remains for safety in
    case a future pkl drops to a different schema.
    """
    parts = []
    skipped = []
    for src, fname in PAIR_PKL_NAMES.items():
        path = DATA_DIR / fname
        with open(path, "rb") as f:
            df_src = pickle.load(f)
        if "category" not in df_src.columns or "monomer_i" not in df_src.columns:
            log(f"  {src:>10s} : skipped (schema lacks 'category' / 'monomer_i'; "
                f"cols={sorted(df_src.columns)})")
            skipped.append(src)
            continue
        df_dl = df_src[df_src["category"] == "D/L flip"].copy()
        if "length" not in df_dl.columns:
            df_dl["length"] = -1
        df_dl["source"] = src
        log(f"  {src:>10s} : {len(df_dl):,} pure D/L-flip pairs")
        parts.append(df_dl)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True, sort=False)
    log(f"Collected {len(out):,} pure D/L-flip pairs across "
        f"{len(parts)}/{len(PAIR_PKL_NAMES)} sources (skipped: {skipped})")
    return out


def lookup_true_norm(df_full: pd.DataFrame, cid: int) -> float:
    sel = df_full.loc[df_full["CycPeptMPDB_ID"] == cid, "PAMPA_norm"]
    if len(sel) != 1:
        raise ValueError(f"Expected exactly one row for CycPeptMPDB_ID={cid}, got {len(sel)}")
    return float(sel.iloc[0])


def log_metrics(df: pd.DataFrame, log, indent: str = "") -> None:
    delta_true = df["delta_norm_true"].to_numpy()
    delta_pred = df["delta_norm_pred"].to_numpy()
    err = delta_pred - delta_true
    log(f"{indent}delta_true:  mean={delta_true.mean():+.4f}  std={delta_true.std(ddof=1):.4f}  "
        f"|mean|={np.abs(delta_true).mean():.4f}")
    log(f"{indent}delta_pred:  mean={delta_pred.mean():+.4f}  std={delta_pred.std(ddof=1):.4f}  "
        f"|mean|={np.abs(delta_pred).mean():.4f}")
    log(f"{indent}error:       MAE={np.abs(err).mean():.4f}  RMSE={np.sqrt((err**2).mean()):.4f}  "
        f"bias={err.mean():+.4f}")
    if len(df) > 1:
        r = np.corrcoef(delta_true, delta_pred)[0, 1]
        log(f"{indent}Pearson r:   {r:+.4f}")
    sign_correct_rate = df["sign_correct"].mean() if len(df) else float("nan")
    log(f"{indent}sign agree:  {df['sign_correct'].sum()}/{len(df)} = {100*sign_correct_rate:.1f}%")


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
