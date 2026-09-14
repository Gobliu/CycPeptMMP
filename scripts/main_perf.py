"""scripts/main_perf.py — Dump comprehensive performance and ranking metrics for one training run.

Computes Delta-level and y-level ranking and error metrics across R2/R3 regimes,
sources, and mutation change-type subsets.

Output schema (CSV):
    split, level, regime, group, source, subset, n, n_pos, mae, spearman, dir_acc, pr_auc
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
from typing import Dict, List, Any

import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import SPLIT_CSV, SOURCE_NAMES, PAIR_GRAPH_SOURCES
from src.loaders import load_edge_pools
from src.metrics import (
    compute_mae,
    compute_pr_auc,
    compute_spearman,
    compute_directional_accuracy,
    delta_y_to_y,
    y_to_delta_y,
    classify_edge_change_type,
    TAU,
)

DELTA_REGIMES = ("R2_val", "R2_test", "R3_val", "R3_test")
Y_GROUPS = ("val", "test")
Y_CUTOFF = 0.0

CSV_COLUMNS = (
    "split", "level", "regime", "group", "source", "subset",
    "n", "n_pos", "mae", "spearman", "dir_acc", "pr_auc",
)


def main() -> None:
    # -------------------------------------------------------------------------
    # 1. CLI Arguments & Output Path Setup
    # -------------------------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("--mode", choices=("single", "pair"), required=True,
                        help="Whether the run evaluated was single or pair")
    parser.add_argument(
        "--baseline-dir", type=pathlib.Path, required=True,
        help="dir containing split<k>/run_<v>/ with prediction artifacts",
    )
    parser.add_argument("--run-version", type=int, default=0,
                        help="which run_<v> directory inside each split to evaluate")
    parser.add_argument(
        "--out", type=pathlib.Path, default=None,
        help="CSV path (default: <baseline-dir>/perf_metrics.csv)",
    )
    parser.add_argument(
        "--clamp-min-absdiff", type=float, default=0.21,
        help="minimum absolute difference to keep for edges touching a clipped endpoint (default: 0.21)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    out_path = args.out or args.baseline_dir / "perf_metrics.csv"

    # -------------------------------------------------------------------------
    # 2. Ground-Truth Data Loading
    # -------------------------------------------------------------------------
    peptides = pd.read_csv(SPLIT_CSV)
    pampa_true_all = dict(zip(
        peptides["CycPeptMPDB_ID"].astype(int),
        peptides["PAMPA_norm"].astype(float),
    ))

    # -------------------------------------------------------------------------
    # 3. Aggregate Performance Across All 10 Splits
    # -------------------------------------------------------------------------
    rows: List[Dict[str, Any]] = []
    for split_k in range(10):
        run_dir = args.baseline_dir / f"split{split_k}" / f"run_{args.run_version}"
        if not run_dir.is_dir():
            continue

        rows.extend(_collect_one_split(
            mode=args.mode, run_dir=run_dir, split_k=split_k,
            peptides=peptides, pampa_true=pampa_true_all,
            clamp_min_absdiff=args.clamp_min_absdiff,
        ))

    # -------------------------------------------------------------------------
    # 4. Save Final Aggregated Metrics Table
    # -------------------------------------------------------------------------
    df = pd.DataFrame(rows, columns=list(CSV_COLUMNS))
    df.to_csv(out_path, index=False)
    logging.info("wrote %s (%d rows)", out_path, len(df))


def _collect_one_split(
    *,
    mode: str,
    run_dir: pathlib.Path,
    split_k: int,
    peptides: pd.DataFrame,
    pampa_true: dict[int, float],
    clamp_min_absdiff: float | None = 0.21,
) -> List[Dict[str, Any]]:
    """Evaluate one split run across both Delta (pair) and y (single) levels."""
    # Partition peptide roles for split k
    role_col = f"strat_split_{split_k}"
    if role_col not in peptides.columns:
        raise KeyError(f"split CSV missing {role_col!r}")
    roles = dict(zip(peptides["CycPeptMPDB_ID"].astype(int), peptides[role_col]))
    train_pids = {pid for pid, r in roles.items() if r == "train"}
    val_pids = {pid for pid, r in roles.items() if r == "val"}
    test_pids = {pid for pid, r in roles.items() if r == "test"}

    # Load the pair-graph evaluation universe with consistent clipped-edge filtering
    edge_pools, _ = load_edge_pools(
        SPLIT_CSV, PAIR_GRAPH_SOURCES, split_k=split_k,
        clamp_min_absdiff=clamp_min_absdiff,
    )

    # Filter out edges touching assay detection limits (|PAMPA_norm| >= 1.0 - 1e-5)
    # so evaluation only scores real, physical permeability differences.
    _CLAMP_ATOL = 1e-5
    for r in list(edge_pools.keys()):
        df_e = edge_pools[r]
        ci = df_e["pampa_i"].astype(float).abs() >= (1.0 - _CLAMP_ATOL)
        cj = df_e["pampa_j"].astype(float).abs() >= (1.0 - _CLAMP_ATOL)
        edge_pools[r] = df_e[~ci & ~cj].reset_index(drop=True)

    # Reconstruct peptide_source map strictly from valid physical edges
    peptide_source: dict[int, str] = {}
    for df_e in edge_pools.values():
        for i, j, s in zip(df_e["id_i"], df_e["id_j"], df_e["source"]):
            peptide_source[int(i)] = s
            peptide_source[int(j)] = s

    # Reconstruct Delta table (for Pair predictions or Single-derived Deltas)
    delta_table = _build_delta_table(
        mode=mode, run_dir=run_dir, edge_pools=edge_pools,
        pampa_true=pampa_true, train_pids=train_pids,
    )
    # Reconstruct y table (for Single direct predictions or Pair graph-reconstructed y)
    y_table = _build_y_table(
        mode=mode, run_dir=run_dir,
        delta_table=delta_table, pampa_true=pampa_true,
        train_pids=train_pids, val_pids=val_pids, test_pids=test_pids,
        peptide_source=peptide_source,
    )

    # Compute metrics sliced across regimes, sources, and mutation change-types
    rows: List[Dict[str, Any]] = []
    rows.extend(_metric_rows_delta(split_k, delta_table))
    rows.extend(_metric_rows_y(split_k, y_table))
    return rows


def _build_delta_table(
    *,
    mode: str,
    run_dir: pathlib.Path,
    edge_pools: dict[str, pd.DataFrame],
    pampa_true: dict[int, float],
    train_pids: set[int],
) -> pd.DataFrame:
    """Construct unified table of Delta_y predictions and true values."""
    if mode == "pair":
        # Load Pair prediction pkl
        pkl_path = run_dir / "per_pair_predictions.pkl"
        if not pkl_path.exists():
            return pd.DataFrame()
        pkl_df = pd.read_pickle(pkl_path)
        pred_col = "confidence" if "confidence" in pkl_df.columns else "delta_y_pred"
        pred_map = {
            (int(r["id_i"]), int(r["id_j"]), str(r["regime"])): float(r[pred_col])
            for _, r in pkl_df.iterrows()
        }
        y_pred = None
    else:
        # Load Single prediction CSV
        single_path = run_dir / "per_peptide_predictions.csv"
        if not single_path.exists():
            return pd.DataFrame()
        single = pd.read_csv(single_path)
        y_pred = dict(zip(
            single["CycPeptMPDB_ID"].astype(int),
            single["pred"].astype(float),
        ))
        pred_map = None

    pieces = []
    for regime in DELTA_REGIMES:
        edges = edge_pools.get(regime)
        if edges is None or len(edges) == 0:
            continue

        if mode == "single":
            # For Single: derive Delta_y by using train anchor true y (R2) or prediction subtraction (R3)
            mask = (edges["id_i"].astype(int).isin(y_pred) & edges["id_j"].astype(int).isin(y_pred))
            edges = edges[mask].reset_index(drop=True)
            if len(edges) == 0:
                continue
            delta_pred = y_to_delta_y(y_pred, edges, regime, pampa_true, train_pids)
        else:
            # For Pair: direct edge prediction lookup
            delta_pred = np.array(
                [pred_map.get((int(i), int(j), regime), np.nan) for i, j in zip(edges["id_i"], edges["id_j"])],
                dtype=np.float64,
            )
            keep = ~np.isnan(delta_pred)
            edges = edges.loc[keep].reset_index(drop=True)
            delta_pred = delta_pred[keep]
            if len(edges) == 0:
                continue

        pieces.append(pd.DataFrame({
            "regime": regime,
            "source": edges["source"].to_numpy(),
            "dis": edges["dis"].astype(int).to_numpy(),
            "type": [classify_edge_change_type(ev) for ev in edges["events"]],
            "id_i": edges["id_i"].astype(int).to_numpy(),
            "id_j": edges["id_j"].astype(int).to_numpy(),
            "delta_y_pred": delta_pred,
            "delta_y_true": edges["pampa_diff"].astype(float).to_numpy(),
        }))

    if not pieces:
        return pd.DataFrame(columns=[
            "regime", "source", "dis", "type", "id_i", "id_j", "delta_y_pred", "delta_y_true",
        ])
    return pd.concat(pieces, ignore_index=True)


def _build_y_table(
    *,
    mode: str,
    run_dir: pathlib.Path,
    delta_table: pd.DataFrame,
    pampa_true: dict[int, float],
    train_pids: set[int],
    val_pids: set[int],
    test_pids: set[int],
    peptide_source: dict[int, str],
) -> pd.DataFrame:
    """Construct unified table of per-peptide y predictions and true values."""
    if mode == "single":
        single_path = run_dir / "per_peptide_predictions.csv"
        if not single_path.exists():
            return pd.DataFrame()
        single = pd.read_csv(single_path).rename(columns={
            "CycPeptMPDB_ID": "pid", "pred": "y_pred", "true": "y_true",
        })
        single["pid"] = single["pid"].astype(int)
        single = single[single["role"].isin(Y_GROUPS)].reset_index(drop=True)
        single["source"] = single["pid"].map(peptide_source)
        single = single.dropna(subset=["source"]).reset_index(drop=True)
        return single[["pid", "role", "source", "y_true", "y_pred"]]

    # Pair mode: reconstruct absolute y via R2 edges from train anchor peptides
    pieces = []
    for group, pids in (("val", val_pids), ("test", test_pids)):
        regime = f"R2_{group}"
        if delta_table.empty:
            continue
        edges = delta_table[delta_table["regime"] == regime]
        if edges.empty:
            continue
        recon = delta_y_to_y(predictions=edges, pampa_true=pampa_true, train_pids=train_pids, query_pids=pids)
        recon["role"] = group
        pieces.append(recon)

    if not pieces:
        return pd.DataFrame(columns=["pid", "role", "source", "y_true", "y_pred"])
    recon = pd.concat(pieces, ignore_index=True).dropna(subset=["y_pred"]).reset_index(drop=True)
    recon["pid"] = recon["pid"].astype(int)
    recon["source"] = recon["pid"].map(peptide_source)
    recon = recon.dropna(subset=["source"]).reset_index(drop=True)
    recon["y_true"] = recon["pid"].map(pampa_true)
    return recon[["pid", "role", "source", "y_true", "y_pred"]]


def _metric_rows_delta(split_k: int, delta_table: pd.DataFrame) -> List[Dict[str, Any]]:
    """Compute Delta-level metrics stratified by regime, source dataset, and change-type."""
    if delta_table.empty:
        return []
    out = []
    for regime in DELTA_REGIMES:
        df_r = delta_table[delta_table["regime"] == regime]
        if df_r.empty:
            continue
        for source in ("all", *SOURCE_NAMES):
            df_s = df_r if source == "all" else df_r[df_r["source"] == source]
            if df_s.empty:
                continue
            # 1. Overall slice
            out.append(_score_delta(split_k, regime, source, "all", df_s))
            # 2. Distance = 1 slice
            df_d1 = df_s[df_s["dis"] == 1]
            if df_d1.empty:
                continue
            out.append(_score_delta(split_k, regime, source, "dist=1", df_d1))
            # 3. Specific mutation change types (stereo, methyl, sidechain, etc.)
            for axis in sorted(df_d1["type"].unique()):
                df_t = df_d1[df_d1["type"] == axis]
                if not df_t.empty:
                    out.append(_score_delta(split_k, regime, source, f"dist=1,{axis}", df_t))
    return out


def _metric_rows_y(split_k: int, y_table: pd.DataFrame) -> List[Dict[str, Any]]:
    """Compute per-peptide y-level metrics stratified by group (val/test) and source dataset."""
    if y_table.empty:
        return []
    out = []
    for group in Y_GROUPS:
        df_g = y_table[y_table["role"] == group]
        if df_g.empty:
            continue
        for source in ("all", *SOURCE_NAMES):
            df_s = df_g if source == "all" else df_g[df_g["source"] == source]
            if df_s.empty:
                continue
            pred = df_s["y_pred"].to_numpy(dtype=np.float64)
            true = df_s["y_true"].to_numpy(dtype=np.float64)
            ap, n_pos = compute_pr_auc(pred, true, cutoff=Y_CUTOFF, reorient=False)
            dir_acc, _ = compute_directional_accuracy(pred, true, cutoff=Y_CUTOFF)
            out.append({
                "split": split_k,
                "level": "y",
                "regime": "",
                "group": group,
                "source": source,
                "subset": "all",
                "n": len(pred),
                "n_pos": n_pos,
                "mae": compute_mae(pred, true),
                "spearman": compute_spearman(pred, true),
                "dir_acc": dir_acc,
                "pr_auc": ap,
            })
    return out


def _score_delta(split_k: int, regime: str, source: str, subset: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Score a specific slice of pair delta predictions against ground truth."""
    pred = df["delta_y_pred"].to_numpy(dtype=np.float64)
    true = df["delta_y_true"].to_numpy(dtype=np.float64)
    ap, n_pos = compute_pr_auc(pred, true, cutoff=TAU, reorient=True)
    dir_acc, _ = compute_directional_accuracy(pred, true, cutoff=TAU)
    return {
        "split": split_k,
        "level": "delta",
        "regime": regime,
        "group": "",
        "source": source,
        "subset": subset,
        "n": len(pred),
        "n_pos": n_pos,
        "mae": compute_mae(pred, true),
        "spearman": compute_spearman(pred, true),
        "dir_acc": dir_acc,
        "pr_auc": ap,
    }


if __name__ == "__main__":
    main()
