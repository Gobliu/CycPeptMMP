"""Pair-level evaluation of the single-peptide chemprop baseline.

For each of the 10 split-specific chemprop_baseline checkpoints
(`experiments/chemprop_baseline/split<k>/model_0/best.pt`):

  1. Run `chemprop predict` over **all 1,396 Kelly peptides** to get a
     per-peptide PAMPA_norm prediction. (We need predictions for every
     peptide because both endpoints of an R2 / R3 edge — one in train,
     one held-out — must be predictable.)
  2. Load the pair graph + the split-specific peptide split via
     `PeptidePairGraphLoader`, which buckets every edge into one of
     R1 / R2_val / R2_test / R3_val / R3_test.
  3. For each edge, compute  delta_y_pred = pampa_pred(id_i) − pampa_pred(id_j).
  4. Compare to the true `pampa_diff` column. Compute MAE / RMSE
     overall + per-zone (NEG / HARD / POS) + per-modification-type
     for each of the 5 regimes.

Outputs
-------
  experiments/chemprop_baseline/pair_eval/per_pair_predictions.pkl
      pandas pickle, one row per (split, edge): id_i, id_j, split, regime,
      pampa_pred_i, pampa_pred_j, delta_y_pred, delta_y_true, abs_err,
      zone, type. ~10 MB binary; load via `pd.read_pickle`. Pickle
      instead of CSV because there are ~570k rows — nobody eyeballs a
      file that big, only pandas reads it.
  experiments/chemprop_baseline/pair_eval/per_split_metrics.csv
      one row per split with all regime/zone/type aggregates. Small;
      kept as CSV for grep / cut / spreadsheet.
  experiments/chemprop_baseline/pair_eval/aggregated_metrics.csv
      one row per metric with mean / std across the 10 splits. Tiny;
      this is the headline.

R1 (both peptides in the baseline's training set) is included because
the baseline trains per-peptide, never on pairs. R1 metrics measure
"do per-peptide errors cancel cleanly when we subtract them?" — a
real diagnostic for the baseline, not training-set fit.

Run:
    conda activate chemprop
    python scripts/main_eval_chemprop_baseline_pair.py
"""

import argparse
import logging
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.matched_molecular_pair_graph_loader import (    # noqa: E402
    PeptidePairGraphLoader,
    REGIMES,
)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
_DEFAULTS = {
    "baseline_dir": _REPO_ROOT / "experiments" / "chemprop_baseline_multisource_hf128",
    "config":       _REPO_ROOT / "config" / "matched_molecular_pair_graph.yaml",
    "output_dir":   _REPO_ROOT / "experiments" / "chemprop_baseline_multisource_hf128" / "pair_eval",
}


def _resolve_sources(cfg: dict, repo_root: pathlib.Path) -> dict[str, dict]:
    """Resolve `data.sources` graph_pkl paths against repo_root."""
    out = {}
    for name, src_cfg in cfg["data"]["sources"].items():
        graph_pkl = pathlib.Path(src_cfg["graph_pkl"])
        if not graph_pkl.is_absolute():
            graph_pkl = repo_root / graph_pkl
        out[name] = {"graph_pkl": graph_pkl, "pair_dist_cutoff": src_cfg["pair_dist_cutoff"]}
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def run_chemprop_predict(checkpoint: pathlib.Path,
                         input_csv: pathlib.Path,
                         smiles_col: str,
                         output_csv: pathlib.Path) -> None:
    """Subprocess wrapper around `chemprop predict`. Raises on non-zero exit."""
    cmd = [
        "chemprop", "predict",
        "-i", str(input_csv),
        "-s", smiles_col,
        "--model-paths", str(checkpoint),
        "-o", str(output_csv),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"chemprop predict failed (exit {result.returncode}).\n"
            f"command: {' '.join(cmd)}\n"
            f"--- stdout ---\n{result.stdout}\n"
            f"--- stderr ---\n{result.stderr}"
        )


def extract_type(events) -> str:
    """For dist=1 single-axis edges return the axis name; otherwise 'multi'."""
    if len(events) == 1 and len(events[0]["axes"]) == 1:
        return events[0]["axes"][0]
    return "multi"


_TAU = 0.43   # |Δy| threshold for HARD vs DIRECTIONAL — must match
              # build_kelly_pair_graph.py's TAU.


def compute_pair_metrics(delta_pred: np.ndarray,
                         delta_true: np.ndarray,
                         zones: list[str],
                         types: list[str],
                         regime_name: str) -> dict:
    """Pair-prediction metrics keyed under ``regime_name/``.

    Reports:
      - Overall MAE / RMSE / n.
      - Per-direction-bucket MAE: ``HARD`` (|true Δy| ≤ τ) vs
        ``DIRECTIONAL`` (|true Δy| > τ, i.e. the merged NEG ∪ POS).
        NEG and POS are merged because swap augmentation makes the
        model symmetric across them.
      - 2×2 confusion matrix on directionality: true {HARD, DIRECTIONAL}
        × predicted {HARD, DIRECTIONAL}, both decided by ``|Δy| > τ``.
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
    dir_mask  = ~hard_mask                         # NEG or POS
    for label, mask in [("HARD", hard_mask), ("DIRECTIONAL", dir_mask)]:
        n_z = int(mask.sum())
        if n_z:
            metrics[f"{regime_name}/{label}/MAE"] = float(abs_err[mask].mean())
            metrics[f"{regime_name}/{label}/n"]   = n_z

    # ---- 2×2 confusion matrix on |Δy| > τ ----
    true_dir = np.abs(delta_true) > _TAU
    pred_dir = np.abs(delta_pred) > _TAU
    tn = int(((~true_dir) & (~pred_dir)).sum())   # true HARD, pred HARD
    fp = int(((~true_dir) &  pred_dir ).sum())    # true HARD, pred DIRECTIONAL
    fn = int(( true_dir   & (~pred_dir)).sum())   # true DIRECTIONAL, pred HARD
    tp = int(( true_dir   &  pred_dir ).sum())    # true DIRECTIONAL, pred DIRECTIONAL
    metrics[f"{regime_name}/cm/HARD_HARD"]                 = tn
    metrics[f"{regime_name}/cm/HARD_DIRECTIONAL"]          = fp
    metrics[f"{regime_name}/cm/DIRECTIONAL_HARD"]          = fn
    metrics[f"{regime_name}/cm/DIRECTIONAL_DIRECTIONAL"]   = tp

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
    parser.add_argument("--baseline-dir", type=pathlib.Path, default=_DEFAULTS["baseline_dir"],
                        help="dir containing split<k>/model_0/best.pt for k=0..9")
    parser.add_argument("--config", type=pathlib.Path, default=_DEFAULTS["config"],
                        help="YAML config providing paths.split_csv + data.sources "
                             "(same multi-source schema as the pair-graph training config)")
    parser.add_argument("--output-dir", type=pathlib.Path, default=_DEFAULTS["output_dir"],
                        help="where per-split CSVs and aggregates will be written")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(args.output_dir / "eval.log", mode="w")],
    )
    logging.info("CLI: %s", " ".join(sys.argv))

    cfg = yaml.safe_load(args.config.read_text())
    split_csv = pathlib.Path(cfg["paths"]["split_csv"])
    if not split_csv.is_absolute():
        split_csv = _REPO_ROOT / split_csv
    sources = _resolve_sources(cfg, _REPO_ROOT)
    logging.info("eval config: split_csv=%s, sources=%s", split_csv, list(sources))

    peptides = pd.read_csv(split_csv)
    if "SMILES" not in peptides.columns or "CycPeptMPDB_ID" not in peptides.columns:
        raise KeyError(f"split csv missing SMILES or CycPeptMPDB_ID; has {list(peptides.columns)}")
    # SMILES -> list of CycPeptMPDB_IDs. Cross-source duplicates (Naylor<->Wang)
    # share a SMILES; chemprop predict returns one prediction per unique SMILES,
    # so we need to broadcast that prediction to every peptide ID with that SMILES.
    smiles_to_pids: dict[str, list[int]] = {}
    for smi, pid in zip(peptides["SMILES"], peptides["CycPeptMPDB_ID"]):
        smiles_to_pids.setdefault(smi, []).append(int(pid))

    split_metrics_rows: list[dict] = []
    pair_records: list[dict] = []

    for split_k in range(10):
        ckpt = args.baseline_dir / f"split{split_k}" / "model_0" / "best.pt"
        if not ckpt.exists():
            logging.warning("split %d: no checkpoint at %s — skipping", split_k, ckpt)
            continue

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            pred_csv = pathlib.Path(f.name)
        try:
            logging.info("split %d: running chemprop predict on all %d peptides", split_k, len(peptides))
            run_chemprop_predict(ckpt, split_csv, "SMILES", pred_csv)
            preds = pd.read_csv(pred_csv)
        finally:
            pred_csv.unlink(missing_ok=True)

        if "SMILES" not in preds.columns or "PAMPA_norm" not in preds.columns:
            raise RuntimeError(
                f"split {split_k}: unexpected chemprop predict output columns "
                f"{list(preds.columns)} (expected SMILES + PAMPA_norm)"
            )
        # SMILES -> predicted PAMPA_norm, broadcast across duplicate-SMILES IDs
        pampa_pred: dict[int, float] = {}
        for smi, p in zip(preds["SMILES"], preds["PAMPA_norm"]):
            for pid in smiles_to_pids[smi]:
                pampa_pred[pid] = float(p)
        if len(pampa_pred) != len(peptides):
            raise RuntimeError(
                f"split {split_k}: prediction count ({len(pampa_pred)}) does not match "
                f"peptide count ({len(peptides)})"
            )

        loader = PeptidePairGraphLoader(split_csv, sources, split_k=split_k)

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
                    "regime":        regime,
                    "id_i":          int(i),
                    "id_j":          int(j),
                    "pampa_pred_i":  pampa_pred[i],
                    "pampa_pred_j":  pampa_pred[j],
                    "delta_y_pred":  float(delta_pred[k]),
                    "delta_y_true":  float(delta_true[k]),
                    "abs_err":       float(abs_err[k]),
                    "zone":          zones[k],
                    "type":          types[k],
                })

        split_metrics_rows.append(split_metrics)
        log_summary = {
            r: f"{split_metrics.get(f'{r}/MAE', float('nan')):.4f} "
               f"(n={split_metrics.get(f'{r}/n', 0)})"
            for r in REGIMES
        }
        logging.info("split %d MAE per regime: %s", split_k, log_summary)

    # ---- Save everything ----
    # Per-pair predictions: pickle (200k+ rows, only ever read via pandas).
    pd.DataFrame(pair_records).to_pickle(args.output_dir / "per_pair_predictions.pkl")
    # Per-split + aggregated: CSV (small enough to eyeball / grep).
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
    headline = aggr[
        aggr.metric.isin([f"{r}/MAE" for r in REGIMES])
    ].copy()
    headline["mean"] = headline["mean"].round(4)
    headline["std"]  = headline["std"].round(4)
    print(headline.to_string(index=False))

    # ---- Confusion matrix per regime (mean count across splits) ----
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
