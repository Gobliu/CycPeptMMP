"""Metrics on per-pair difference predictions for a chosen pair type.

For each cotest pair on a given split (i.e. both peptides land in the
test set of that split), the script computes:

    delta_pred = pred(id_i) - pred(id_j)
    delta_true = PAMPA_norm(id_i) - PAMPA_norm(id_j)

(matching the per-source pair pkls' ``pampa_diff = pampa_i - pampa_j``
sign convention).

Reports MAE, RMSE, bias, Pearson r on ``delta``, and sign agreement on
non-zero true deltas. Repeats the report on a "decisive" subset where
``|delta_true| > delta_cutoff`` (the noise-floor threshold).

Source pkls live at /home/liuw/GitHub/Data/CycPeptMPDB_4D/{source}_pairs.pkl
and contain rows tagged with a ``category`` column (e.g. "D/L flip",
"methylation", "residue substitution", and combinations).

Sign-convention note: the per-source pkls use ``i, j`` ordering that is
arbitrary per pair, not aligned with any physical convention (e.g. D
vs L stereo). MAE / RMSE / sign agreement / Pearson r are invariant
under flipping ``i ↔ j`` per pair; ``bias`` is not. For the literature
``D − L`` sign convention on D/L flips specifically, use the prebuilt
``dl_flip_pair_predictions.pkl`` instead.

To run, set the variables in the ``if __name__ == "__main__"`` block at
the bottom and invoke ``python scripts/pair_diff_metrics.py``.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR  = Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
ALL_SOURCES = ("wang", "naylor", "kelly", "furukawa", "townsend")


def report_pair_diff_metrics(
    canon_csv: str | Path,
    split: int,
    pair_type: str,
    source: str,
    delta_cutoff: float,
    pred_specs: list[tuple[str | Path, str, str, str]],
) -> None:
    """Top-level orchestrator. See module docstring for what gets printed."""
    canon = pd.read_csv(_resolve(canon_csv))
    pampa_norm_by_id = dict(zip(canon["CycPeptMPDB_ID"].astype(int),
                                canon["PAMPA_norm"].astype(float)))

    pairs = load_filtered_pairs(
        sources=resolve_sources(source),
        pair_type=pair_type,
        split=split,
        pampa_norm_by_id=pampa_norm_by_id,
    )
    print(f"Filtered pairs: n={len(pairs)}  "
          f"(split={split} cotest, source={source}, pair-type='{pair_type}')\n")
    if len(pairs) == 0:
        return

    pred_lookups = build_pred_lookups(pred_specs, canon, split)

    print(f"=== Aggregate metrics (n={len(pairs)}) ===")
    rows = [evaluate(pairs, lk, lab) for lab, lk in pred_lookups]
    print(pd.DataFrame(rows).set_index("label").to_string(float_format=lambda v: f"{v:.4f}"))

    decisive = pairs[pairs["delta_norm_true"].abs() > delta_cutoff].reset_index(drop=True)
    print(f"\n=== Decisive subset: |delta_true| > {delta_cutoff} PAMPA_norm "
          f"(= {delta_cutoff*2:.2f} raw),  n={len(decisive)} of {len(pairs)} "
          f"({100*len(decisive)/len(pairs):.0f}%) ===")
    if len(decisive) > 0:
        rows = [evaluate(decisive, lk, lab) for lab, lk in pred_lookups]
        print(pd.DataFrame(rows).set_index("label").to_string(float_format=lambda v: f"{v:.4f}"))

    if source.lower() == "all":
        print("\n=== Per-source breakdown ===")
        for src, sub in pairs.groupby("source"):
            print(f"\n[{src}]  n={len(sub)}")
            rows = [evaluate(sub, lk, lab) for lab, lk in pred_lookups]
            print(pd.DataFrame(rows).set_index("label")[
                ["MAE", "RMSE", "bias", "pearson_r", "sign_pct", "sign_n", "sign_total"]
            ].to_string(float_format=lambda v: f"{v:.4f}"))


def resolve_sources(source: str) -> tuple[str, ...]:
    s = source.lower()
    if s == "all":
        return ALL_SOURCES
    if s in ALL_SOURCES:
        return (s,)
    raise ValueError(f"source must be one of {ALL_SOURCES} or 'all', got {source!r}")


def load_filtered_pairs(
    sources: tuple[str, ...],
    pair_type: str,
    split: int,
    pampa_norm_by_id: dict[int, float],
) -> pd.DataFrame:
    """Concatenate per-source pair pkls, filter by category and cotest split,
    attach a `source` column and `delta_norm_true = PAMPA_norm(i) - PAMPA_norm(j)`.
    """
    parts: list[pd.DataFrame] = []
    for src in sources:
        path = DATA_DIR / f"{src}_pairs.pkl"
        with open(path, "rb") as f:
            df = pickle.load(f)
        if "category" not in df.columns:
            raise ValueError(f"{path}: no 'category' column; expected the 7-cat pair schema")
        df = df.copy()
        df["source"] = src
        if pair_type.lower() != "all":
            df = df[df["category"] == pair_type]
        df = df[df["cotest_splits"].apply(
            lambda lst: isinstance(lst, list) and split in lst
        )].reset_index(drop=True)
        if len(df) == 0:
            continue
        df["pampa_norm_true_i"] = df["id_i"].astype(int).map(pampa_norm_by_id)
        df["pampa_norm_true_j"] = df["id_j"].astype(int).map(pampa_norm_by_id)
        if df[["pampa_norm_true_i", "pampa_norm_true_j"]].isna().any().any():
            n = df[["pampa_norm_true_i", "pampa_norm_true_j"]].isna().any(axis=1).sum()
            raise ValueError(f"{n} pairs from {src} had unmatched ids in canon")
        df["delta_norm_true"] = df["pampa_norm_true_i"] - df["pampa_norm_true_j"]
        parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["source", "id_i", "id_j", "category", "delta_norm_true"])
    return pd.concat(parts, ignore_index=True, sort=False)


def build_pred_lookups(
    pred_specs: list[tuple[str | Path, str, str, str]],
    canon: pd.DataFrame,
    split: int,
) -> list[tuple[str, dict[int, float]]]:
    """For each (csv, id_col, pred_col, label) tuple, return (label, {id: pred_norm})."""
    out: list[tuple[str, dict[int, float]]] = []
    for csv, id_col, pred_col, label in pred_specs:
        df = pd.read_csv(_resolve(csv))
        if pred_col not in df.columns:
            raise KeyError(f"{csv}: pred column '{pred_col}' not found; cols={df.columns.tolist()}")
        if id_col == "SMILES":
            test = canon[canon[f"strat_split_{split}"] == "test"].reset_index(drop=True)
            if not (test["SMILES"].to_numpy() == df["SMILES"].to_numpy()).all():
                raise ValueError(f"{csv}: SMILES order does not match canon split-{split} test rows")
            lookup = dict(zip(test["CycPeptMPDB_ID"].astype(int),
                              df[pred_col].astype(float)))
        elif id_col == "CycPeptMPDB_ID":
            lookup = dict(zip(df["CycPeptMPDB_ID"].astype(int), df[pred_col].astype(float)))
        else:
            raise ValueError(f"Unsupported id_col '{id_col}'; use 'SMILES' or 'CycPeptMPDB_ID'")
        out.append((label, lookup))
    return out


def evaluate(pairs: pd.DataFrame, lookup: dict[int, float], label: str) -> dict:
    """One row of metrics for one model on the given pair subset."""
    pred_i = pairs["id_i"].astype(int).map(lookup).to_numpy()
    pred_j = pairs["id_j"].astype(int).map(lookup).to_numpy()
    miss = np.isnan(pred_i) | np.isnan(pred_j)
    if miss.any():
        raise ValueError(f"{label}: {int(miss.sum())} pairs had no matching prediction")
    delta_true = pairs["delta_norm_true"].to_numpy()
    delta_pred = pred_i - pred_j
    err = delta_pred - delta_true
    nz = delta_true != 0
    sign_correct = int((np.sign(delta_pred[nz]) == np.sign(delta_true[nz])).sum())
    sign_total = int(nz.sum())
    return {
        "label":      label,
        "n":          len(pairs),
        "true_mean":  float(delta_true.mean()),
        "true_std":   float(delta_true.std(ddof=1)) if len(delta_true) > 1 else float("nan"),
        "pred_mean":  float(delta_pred.mean()),
        "pred_std":   float(delta_pred.std(ddof=1)) if len(delta_pred) > 1 else float("nan"),
        "MAE":        float(np.abs(err).mean()),
        "RMSE":       float(np.sqrt((err ** 2).mean())),
        "bias":       float(err.mean()),
        "pearson_r":  float(np.corrcoef(delta_true, delta_pred)[0, 1]) if len(delta_true) >= 2 else float("nan"),
        "sign_pct":   100.0 * sign_correct / sign_total if sign_total else float("nan"),
        "sign_n":     sign_correct,
        "sign_total": sign_total,
    }


def _resolve(p: str | Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


if __name__ == "__main__":
    # Edit these to change what the script reports.
    canon_csv    = "data/CycPeptMPDB-4D.csv"
    split        = 0
    pair_type    = "D/L flip"        # one category, or "all" for any
    source       = "all"             # wang/naylor/kelly/furukawa/townsend, or "all"
    delta_cutoff = 0.15              # PAMPA_norm units; decisive subset = |delta_true| > this

    # One tuple per model: (csv_path, id_column, pred_column, display_label).
    # id_column is "SMILES" (chemprop CLI: row order matches canon test order)
    # or "CycPeptMPDB_ID" (our MMP wrapper: key-based merge).
    pred_specs = [
        ("experiments/chemprop/baseline_repeat/split0/model_0/test_predictions.csv",
         "SMILES",         "PAMPA_norm", "MAE"),
        ("experiments/mmp/run_mmp_chemprop_long_split0/test_predictions.csv",
         "CycPeptMPDB_ID", "pred",       "MMP_lr1e3"),
        ("experiments/mmp/run_mmp_chemprop_long_lr1e4/test_predictions.csv",
         "CycPeptMPDB_ID", "pred",       "MMP_lr1e4"),
    ]

    report_pair_diff_metrics(
        canon_csv=canon_csv,
        split=split,
        pair_type=pair_type,
        source=source,
        delta_cutoff=delta_cutoff,
        pred_specs=pred_specs,
    )
