"""Pair-level evaluation of single-peptide regressors (any SP backbone).

For each of 10 splits, reads the per-peptide predictions written by
``scripts/main_train_sp.py`` (``<run-dir>/per_peptide_predictions.csv``)
and turns them into pair-level Δy_pred predictions by subtracting:

    Δy_pred(i, j) = pred(i) − pred(j)

Then compares to ``pampa_diff`` over the pair graph and computes
MAE / RMSE / direction-confusion-matrix metrics per regime (R1, R2_val,
R2_test, R3_val, R3_test), per zone (HARD vs DIRECTIONAL), and per
modification type.

Works uniformly for every SP backbone (chemprop2d / attentivefp /
gin_vn / graphgps) because the train script writes one CSV format for
all four — no per-backbone dispatch needed at eval time.

Outputs (under ``--output-dir``):
    per_pair_predictions.pkl   ~10 MB pickle, one row per (split, edge)
    per_split_metrics.csv      one row per split with regime/zone aggregates
    aggregated_metrics.csv     one row per metric with mean/std across 10 splits

R1 (both peptides in the SP training set) is included on purpose: it
measures "do per-peptide errors cancel cleanly when subtracted?" —
a real diagnostic, not training-set fit.

Run:
    conda activate mmp-unified
    python scripts/main_eval_sp.py \\
        --baseline-dir experiments/sp_kelly_attentivefp \\
        --config       config/mmp.yaml \\
        --output-dir   experiments/sp_kelly_attentivefp/pair_eval
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.mmp_chemprop_loader import (    # noqa: E402
    PeptidePairGraphLoader,
    REGIMES,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_TAU = 0.43   # |Δy| threshold for HARD vs DIRECTIONAL — must match
              # build_kelly_pair_graph.py's TAU.


def _resolve_sources(cfg: dict, repo_root: pathlib.Path) -> dict[str, dict]:
    """Resolve ``data.sources`` graph_pkl paths against repo_root."""
    out = {}
    for name, src_cfg in cfg["data"]["sources"].items():
        graph_pkl = pathlib.Path(src_cfg["graph_pkl"])
        if not graph_pkl.is_absolute():
            graph_pkl = repo_root / graph_pkl
        out[name] = {
            "graph_pkl":        graph_pkl,
            "pair_dist_cutoff": src_cfg["pair_dist_cutoff"],
        }
    return out


def extract_type(events) -> str:
    """For dist=1 single-axis edges return the axis name; otherwise 'multi'."""
    if len(events) == 1 and len(events[0]["axes"]) == 1:
        return events[0]["axes"][0]
    return "multi"


def compute_pair_metrics(
    delta_pred: np.ndarray,
    delta_true: np.ndarray,
    zones: list[str],
    types: list[str],
    regime_name: str,
) -> dict:
    """Pair-prediction metrics keyed under ``regime_name/``.

    Reports:
      - Overall MAE / RMSE / n.
      - Per-direction-bucket MAE: HARD (|true Δy| <= τ) vs DIRECTIONAL
        (|true Δy| > τ, i.e. the merged NEG ∪ POS). NEG and POS are
        merged because swap augmentation makes the model symmetric.
      - 2x2 confusion matrix on directionality: true {HARD, DIRECTIONAL}
        x predicted {HARD, DIRECTIONAL}, both decided by |Δy| > τ.
      - Derived classification metrics (DIRECTIONAL is the positive
        class): accuracy, precision, recall, F1.
      - Per-modification-type MAE (methyl, stereo, residue, multi).
    """
    if len(delta_pred) == 0:
        return {f"{regime_name}/n": 0}

    delta_pred = np.asarray(delta_pred, dtype=np.float64)
    delta_true = np.asarray(delta_true, dtype=np.float64)
    abs_err    = np.abs(delta_pred - delta_true)
    sq_err     = (delta_pred - delta_true) ** 2

    metrics = {
        f"{regime_name}/MAE":  float(abs_err.mean()),
        f"{regime_name}/RMSE": float(np.sqrt(sq_err.mean())),
        f"{regime_name}/n":    int(len(abs_err)),
    }

    # ---- Per-direction-bucket MAE (HARD vs DIRECTIONAL = NEG ∪ POS) ----
    zones_arr = np.array(zones)
    hard_mask = (zones_arr == "HARD")
    dir_mask  = ~hard_mask
    for label, mask in [("HARD", hard_mask), ("DIRECTIONAL", dir_mask)]:
        n_z = int(mask.sum())
        if n_z:
            metrics[f"{regime_name}/{label}/MAE"] = float(abs_err[mask].mean())
            metrics[f"{regime_name}/{label}/n"]   = n_z

    # ---- 2x2 confusion matrix on |Δy| > τ ----
    true_dir = np.abs(delta_true) > _TAU
    pred_dir = np.abs(delta_pred) > _TAU
    tn = int(((~true_dir) & (~pred_dir)).sum())
    fp = int(((~true_dir) &  pred_dir ).sum())
    fn = int(( true_dir   & (~pred_dir)).sum())
    tp = int(( true_dir   &  pred_dir ).sum())
    metrics[f"{regime_name}/cm/HARD_HARD"]               = tn
    metrics[f"{regime_name}/cm/HARD_DIRECTIONAL"]        = fp
    metrics[f"{regime_name}/cm/DIRECTIONAL_HARD"]        = fn
    metrics[f"{regime_name}/cm/DIRECTIONAL_DIRECTIONAL"] = tp

    total = tn + fp + fn + tp
    if total:
        metrics[f"{regime_name}/accuracy"] = (tn + tp) / total
    if tp + fp:
        metrics[f"{regime_name}/precision_directional"] = tp / (tp + fp)
    if tp + fn:
        metrics[f"{regime_name}/recall_directional"]    = tp / (tp + fn)
    p = metrics.get(f"{regime_name}/precision_directional", 0.0)
    r = metrics.get(f"{regime_name}/recall_directional",    0.0)
    if p + r:
        metrics[f"{regime_name}/f1_directional"] = 2 * p * r / (p + r)

    # ---- Per-modification-type MAE ----
    types_arr = np.array(types)
    for typ in np.unique(types_arr):
        mask = types_arr == typ
        n_t = int(mask.sum())
        if n_t:
            metrics[f"{regime_name}/type/{typ}/MAE"] = float(abs_err[mask].mean())
            metrics[f"{regime_name}/type/{typ}/n"]   = n_t

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument(
        "--baseline-dir", type=pathlib.Path, required=True,
        help="dir containing split<k>/run_<v>/per_peptide_predictions.csv for k=0..9",
    )
    parser.add_argument(
        "--config", type=pathlib.Path, required=True,
        help="YAML config providing paths.split_csv + data.sources "
             "(same multi-source schema as the mmp training config)",
    )
    parser.add_argument(
        "--output-dir", type=pathlib.Path, required=True,
        help="where per-split CSVs and aggregates will be written",
    )
    parser.add_argument(
        "--run-version", type=int, default=0,
        help="which run_<v> subdir inside split<k> to read predictions from",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.output_dir / "eval.log", mode="w"),
        ],
    )
    logging.info("CLI: %s", " ".join(sys.argv))

    cfg = yaml.safe_load(args.config.read_text())
    split_csv = pathlib.Path(cfg["paths"]["split_csv"])
    if not split_csv.is_absolute():
        split_csv = _REPO_ROOT / split_csv
    sources = _resolve_sources(cfg, _REPO_ROOT)
    logging.info("eval config: split_csv=%s, sources=%s", split_csv, list(sources))

    peptides = pd.read_csv(split_csv)
    for col in ("CycPeptMPDB_ID", "SMILES"):
        if col not in peptides.columns:
            raise KeyError(f"split csv missing {col!r}; has {list(peptides.columns)}")

    split_metrics_rows: list[dict] = []
    pair_records: list[dict] = []

    for split_k in range(10):
        pred_csv = (
            args.baseline_dir
            / f"split{split_k}"
            / f"run_{args.run_version}"
            / "per_peptide_predictions.csv"
        )
        if not pred_csv.exists():
            logging.warning("split %d: no predictions at %s — skipping", split_k, pred_csv)
            continue
        preds = pd.read_csv(pred_csv)
        for col in ("CycPeptMPDB_ID", "pred"):
            if col not in preds.columns:
                raise RuntimeError(
                    f"split {split_k}: unexpected columns in {pred_csv}: "
                    f"{list(preds.columns)} (need CycPeptMPDB_ID + pred)"
                )
        pampa_pred: dict[int, float] = dict(
            zip(preds["CycPeptMPDB_ID"].astype(int), preds["pred"].astype(float))
        )

        loader = PeptidePairGraphLoader(split_csv, sources, split_k=split_k)

        # Only IDs that actually appear in some edge need predictions — the
        # trainer's CSV may be a strict subset of the multi-source split_csv
        # used by the pair-graph loader.
        edge_ids: set[int] = set()
        for regime in REGIMES:
            edges = loader.edge_pools[regime]
            for col in ("id_i", "id_j"):
                edge_ids.update(int(x) for x in edges[col])
        missing = edge_ids - pampa_pred.keys()
        if missing:
            raise RuntimeError(
                f"split {split_k}: {len(missing)} peptide IDs appear in pair edges "
                f"but are not in {pred_csv}. First few: {sorted(missing)[:5]}"
            )

        split_metrics: dict = {"split": split_k}
        for regime in REGIMES:
            edges = loader.edge_pools[regime]
            if len(edges) == 0:
                continue
            delta_pred = np.array([
                pampa_pred[i] - pampa_pred[j]
                for i, j in zip(edges["id_i"], edges["id_j"])
            ], dtype=np.float64)
            delta_true = edges["pampa_diff"].to_numpy(dtype=np.float64)
            zones = edges["zone"].tolist()
            types = [extract_type(ev) for ev in edges["events"]]

            split_metrics.update(
                compute_pair_metrics(delta_pred, delta_true, zones, types, regime)
            )

            abs_err = np.abs(delta_pred - delta_true)
            for k, (i, j) in enumerate(zip(edges["id_i"], edges["id_j"])):
                pair_records.append({
                    "split":          split_k,
                    "regime":         regime,
                    "id_i":           int(i),
                    "id_j":           int(j),
                    "pampa_pred_i":   pampa_pred[i],
                    "pampa_pred_j":   pampa_pred[j],
                    "delta_y_pred":   float(delta_pred[k]),
                    "delta_y_true":   float(delta_true[k]),
                    "abs_err":        float(abs_err[k]),
                    "zone":           zones[k],
                    "type":           types[k],
                })

        split_metrics_rows.append(split_metrics)
        log_summary = {
            r: f"{split_metrics.get(f'{r}/MAE', float('nan')):.4f} "
               f"(n={split_metrics.get(f'{r}/n', 0)})"
            for r in REGIMES
        }
        logging.info("split %d MAE per regime: %s", split_k, log_summary)

    # ---- Save everything ----
    pd.DataFrame(pair_records).to_pickle(args.output_dir / "per_pair_predictions.pkl")
    split_summary = pd.DataFrame(split_metrics_rows)
    split_summary.to_csv(args.output_dir / "per_split_metrics.csv", index=False)

    metric_cols = [c for c in split_summary.columns if c != "split"]
    aggr = pd.DataFrame({
        "metric": metric_cols,
        "mean":   [split_summary[c].mean() for c in metric_cols],
        "std":    [split_summary[c].std()  for c in metric_cols],
    })
    aggr.to_csv(args.output_dir / "aggregated_metrics.csv", index=False)

    # ---- Headline print ----
    print("\nHeadline aggregated metrics across 10 splits (MAE):")
    headline = aggr[aggr.metric.isin([f"{r}/MAE" for r in REGIMES])].copy()
    headline["mean"] = headline["mean"].round(4)
    headline["std"]  = headline["std"].round(4)
    print(headline.to_string(index=False))

    # ---- Confusion matrix per regime ----
    print("\nConfusion matrix on directionality (|Δy| > 0.43), totalled across 10 splits:")
    print("                  pred HARD  pred DIRECTIONAL")
    for r in REGIMES:
        tn = split_summary.get(f"{r}/cm/HARD_HARD", pd.Series([0])).sum()
        fp = split_summary.get(f"{r}/cm/HARD_DIRECTIONAL", pd.Series([0])).sum()
        fn = split_summary.get(f"{r}/cm/DIRECTIONAL_HARD", pd.Series([0])).sum()
        tp = split_summary.get(f"{r}/cm/DIRECTIONAL_DIRECTIONAL", pd.Series([0])).sum()
        if tn + fp + fn + tp == 0:
            continue
        acc_mean = aggr.loc[aggr.metric == f"{r}/accuracy", "mean"].iloc[0] if f"{r}/accuracy" in metric_cols else float("nan")
        f1_mean  = aggr.loc[aggr.metric == f"{r}/f1_directional", "mean"].iloc[0] if f"{r}/f1_directional" in metric_cols else float("nan")
        print(f"  [{r:>7}]  acc={acc_mean:.3f}  F1_dir={f1_mean:.3f}")
        print(f"     true HARD          {int(tn):>6}     {int(fp):>6}")
        print(f"     true DIRECTIONAL   {int(fn):>6}     {int(tp):>6}")

    logging.info("Done. Outputs in %s", args.output_dir)


if __name__ == "__main__":
    main()
