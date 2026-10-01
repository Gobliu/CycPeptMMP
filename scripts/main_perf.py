"""scripts/main_perf.py — Dump comprehensive performance and ranking metrics for one training run.

Computes Delta-level and y-level ranking and error metrics across R2/R3 regimes,
sources, mutation change-type subsets, and the clipped-edge bucket.

Inputs come from the run's own ``config.yaml``, not from ``src.data_paths``: the
peptide table (``paths.split_csv``), the pair graphs (``data.sources``) and the
clipped-edge filter (``data.clamp_min_absdiff``). So a run is always scored on the
data it was trained, validated and early-stopped on. This matters for any run
trained on a non-canonical table -- the inter-laboratory shift experiment offsets
one source -- which the canonical table would score against the wrong truth and
report as if nothing had shifted. A single-mode run never touches edges and its
config carries no ``clamp_min_absdiff``, so it takes ``--clamp-min-absdiff``.

Bucket: every Delta row is split by ``bucket``:

    in_range   neither endpoint clipped. The observed gap is a measurement and
               every metric is reported.
    out_range  one endpoint at the assay floor or ceiling (both, at opposite
               ends, for a handful of edges). The observed gap is a one-sided
               bound on the true gap. ``mae``, ``rmse`` and ``spearman`` are left blank,
               because scoring against a bound as if it were a value means
               nothing. ``pr_auc`` is blank too: every out_range edge clears
               the noise threshold by construction, so after re-orientation
               all of them are positives and the PR-AUC is 1.0 whatever the
               model does. ``dir_acc`` stays, since a gap above the noise
               threshold has a certain sign, and ``censored_mae`` scores the
               prediction against the bound: zero error on the allowed side,
               full error on the wrong side.

The two buckets are never pooled. y-level rows are ``in_range`` only, since a
clipped peptide's own value is a bound too.

Output schema (CSV):
    split, level, regime, group, source, subset, bucket,
    n, n_pos, mae, rmse, censored_mae, spearman, dir_acc, pr_auc
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import SOURCE_NAMES
from src.loaders import BUCKETS, clipped_endpoint_mask, edge_bucket, load_edge_pools
from src.metrics import (
    compute_censored_mae_delta,
    compute_mae,
    compute_rmse,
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
    "split", "level", "regime", "group", "source", "subset", "bucket",
    "n", "n_pos", "mae", "rmse", "censored_mae", "spearman", "dir_acc", "pr_auc",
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
        help="clipped-edge filter for runs whose config.yaml carries no "
             "data.clamp_min_absdiff (single mode); a pair run always uses the "
             "value from its own config (default: 0.21)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    out_path = args.out or args.baseline_dir / "perf_metrics.csv"

    # -------------------------------------------------------------------------
    # 2. Aggregate Performance Across All 10 Splits
    # -------------------------------------------------------------------------
    # Ground truth is re-read per split because it is the run's own table, and
    # different runs under one baseline dir need not share it.
    rows: List[Dict[str, Any]] = []
    for split_k in range(10):
        run_dir = args.baseline_dir / f"split{split_k}" / f"run_{args.run_version}"
        if not run_dir.is_dir():
            continue

        split_csv, sources, clamp_min_absdiff = _run_inputs(run_dir, args.clamp_min_absdiff)
        peptides = pd.read_csv(split_csv)
        pampa_true = dict(zip(
            peptides["CycPeptMPDB_ID"].astype(int),
            peptides["PAMPA_norm"].astype(float),
        ))

        rows.extend(_collect_one_split(
            mode=args.mode, run_dir=run_dir, split_k=split_k,
            peptides=peptides, pampa_true=pampa_true,
            split_csv=split_csv, sources=sources,
            clamp_min_absdiff=clamp_min_absdiff,
        ))

    # -------------------------------------------------------------------------
    # 3. Save Final Aggregated Metrics Table
    # -------------------------------------------------------------------------
    df = pd.DataFrame(rows, columns=list(CSV_COLUMNS))
    df.to_csv(out_path, index=False)
    logging.info("wrote %s (%d rows)", out_path, len(df))


def _run_inputs(
    run_dir: pathlib.Path, cli_clamp: float,
) -> tuple[pathlib.Path, dict[str, dict], float]:
    """The peptide table, pair graphs and clipped-edge filter this run was trained with.

    All three are read from the run's saved ``config.yaml``, so a run is scored
    on its own data rather than on whatever ``src.data_paths`` currently points
    at. A run trained on an offset peptide table would otherwise be scored
    against the canonical one and report the unshifted result.

    ``data.clamp_min_absdiff`` is absent from a single-mode config, since single
    training never sees edges, and the CLI value applies instead. Every choice is
    logged so the perf table stays traceable.
    """
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())

    split_csv = _anchored(cfg["paths"]["split_csv"])
    sources = {
        name: {
            "graph_pkl": _anchored(src["graph_pkl"]),
            "pair_dist_cutoff": src["pair_dist_cutoff"],
        }
        for name, src in cfg["data"]["sources"].items()
    }

    clamp = cfg["data"].get("clamp_min_absdiff")
    if clamp is None:
        logging.info(
            "%s: config.yaml has no data.clamp_min_absdiff; using --clamp-min-absdiff=%.3f",
            run_dir, cli_clamp,
        )
        clamp = cli_clamp
    logging.info("%s: split_csv=%s, clamp_min_absdiff=%.3f", run_dir, split_csv, float(clamp))
    return split_csv, sources, float(clamp)


def _anchored(path: str) -> pathlib.Path:
    """A config path as written, anchored on the repo root when it is relative."""
    p = pathlib.Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


def _collect_one_split(
    *,
    mode: str,
    run_dir: pathlib.Path,
    split_k: int,
    peptides: pd.DataFrame,
    pampa_true: dict[int, float],
    split_csv: pathlib.Path,
    sources: dict[str, dict],
    clamp_min_absdiff: float,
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

    # The evaluation universe is the training universe: the same edge filter,
    # applied once, in the loader. Clipped edges are not removed here; they are
    # labelled out_range and scored only with the metrics a bound can answer.
    edge_pools, peptide_source = load_edge_pools(
        split_csv, sources, split_k=split_k,
        clamp_min_absdiff=clamp_min_absdiff,
    )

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

    # Compute metrics sliced across regimes, buckets, sources, and mutation change-types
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
    """Construct unified table of Delta_y predictions and true values, one row per edge."""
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
            "bucket": edge_bucket(edges).to_numpy(),
            "source": edges["source"].to_numpy(),
            "dis": edges["dis"].astype(int).to_numpy(),
            "type": [classify_edge_change_type(ev) for ev in edges["events"]],
            "id_i": edges["id_i"].astype(int).to_numpy(),
            "id_j": edges["id_j"].astype(int).to_numpy(),
            "pampa_i": edges["pampa_i"].astype(float).to_numpy(),
            "pampa_j": edges["pampa_j"].astype(float).to_numpy(),
            "delta_y_pred": delta_pred,
            "delta_y_true": edges["pampa_diff"].astype(float).to_numpy(),
        }))

    if not pieces:
        return pd.DataFrame(columns=[
            "regime", "bucket", "source", "dis", "type", "id_i", "id_j",
            "pampa_i", "pampa_j", "delta_y_pred", "delta_y_true",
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
    """Construct unified table of per-peptide y predictions and true values.

    In-range peptides only, in both modes: a clipped peptide's true value is
    a bound, and a y-level MAE against it means nothing. Pair mode gets there
    by reconstructing from in_range R2 edges only, which also keeps every
    anchor a measured value. A query whose only anchors are clipped therefore
    has no pair-mode row while it still has a single-mode one.
    """
    if mode == "single":
        single_path = run_dir / "per_peptide_predictions.csv"
        if not single_path.exists():
            return pd.DataFrame()
        single = pd.read_csv(single_path).rename(columns={
            "CycPeptMPDB_ID": "pid", "pred": "y_pred", "true": "y_true",
        })
        single["pid"] = single["pid"].astype(int)
        single = single[single["role"].isin(Y_GROUPS)].reset_index(drop=True)
        single = single[~clipped_endpoint_mask(single["y_true"])].reset_index(drop=True)
        single["source"] = single["pid"].map(peptide_source)
        single = single.dropna(subset=["source"]).reset_index(drop=True)
        return single[["pid", "role", "source", "y_true", "y_pred"]]

    # Pair mode: reconstruct absolute y via in_range R2 edges from train anchor peptides
    pieces = []
    for group, pids in (("val", val_pids), ("test", test_pids)):
        regime = f"R2_{group}"
        if delta_table.empty:
            continue
        edges = delta_table[(delta_table["regime"] == regime) & (delta_table["bucket"] == "in_range")]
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
    """Compute Delta-level metrics stratified by regime, bucket, source dataset, and change-type."""
    if delta_table.empty:
        return []
    out = []
    for regime in DELTA_REGIMES:
        df_r = delta_table[delta_table["regime"] == regime]
        if df_r.empty:
            continue
        for bucket in BUCKETS:
            df_b = df_r[df_r["bucket"] == bucket]
            if df_b.empty:
                continue
            for source in ("all", *SOURCE_NAMES):
                df_s = df_b if source == "all" else df_b[df_b["source"] == source]
                if df_s.empty:
                    continue
                # 1. Overall slice
                out.append(_score_delta(split_k, regime, source, "all", bucket, df_s))
                # 2. One slice per mutation distance. Results reports how the
                #    pair-mode gain changes from d=1 to d=3, so all three are
                #    emitted rather than d=1 alone.
                for dist in (1, 2, 3):
                    df_d = df_s[df_s["dis"] == dist]
                    if df_d.empty:
                        continue
                    out.append(_score_delta(split_k, regime, source, f"dist={dist}", bucket, df_d))
                    # 3. Specific mutation change types (stereo, methyl, sidechain,
                    #    etc.), only at d=1 where a pair differs on exactly one axis.
                    if dist != 1:
                        continue
                    for axis in sorted(df_d["type"].unique()):
                        df_t = df_d[df_d["type"] == axis]
                        if not df_t.empty:
                            out.append(_score_delta(split_k, regime, source, f"dist=1,{axis}", bucket, df_t))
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
                "bucket": "in_range",
                "n": len(pred),
                "n_pos": n_pos,
                "mae": compute_mae(pred, true),
                "rmse": compute_rmse(pred, true),
                "censored_mae": np.nan,
                "spearman": compute_spearman(pred, true),
                "dir_acc": dir_acc,
                "pr_auc": ap,
            })
    return out


def _score_delta(
    split_k: int, regime: str, source: str, subset: str, bucket: str, df: pd.DataFrame,
) -> Dict[str, Any]:
    """Score one slice of Delta predictions; magnitude metrics and PR-AUC only where the gap is measured.

    Out-range edges keep ``dir_acc`` and ``censored_mae``. Their PR-AUC would be
    1.0 by construction (every one is a positive after re-orientation), so it is
    left blank rather than reported as a perfect score.
    """
    pred = df["delta_y_pred"].to_numpy(dtype=np.float64)
    true = df["delta_y_true"].to_numpy(dtype=np.float64)
    measured = bucket == "in_range"
    ap, n_pos = compute_pr_auc(pred, true, cutoff=TAU, reorient=True)
    dir_acc, _ = compute_directional_accuracy(pred, true, cutoff=TAU)
    return {
        "split": split_k,
        "level": "delta",
        "regime": regime,
        "group": "",
        "source": source,
        "subset": subset,
        "bucket": bucket,
        "n": len(pred),
        "n_pos": n_pos,
        "mae": compute_mae(pred, true) if measured else np.nan,
        "rmse": compute_rmse(pred, true) if measured else np.nan,
        "censored_mae": compute_censored_mae_delta(
            pred, true,
            df["pampa_i"].to_numpy(dtype=np.float64),
            df["pampa_j"].to_numpy(dtype=np.float64),
        ),
        "spearman": compute_spearman(pred, true) if measured else np.nan,
        "dir_acc": dir_acc,
        "pr_auc": ap if measured else np.nan,
    }


if __name__ == "__main__":
    main()
