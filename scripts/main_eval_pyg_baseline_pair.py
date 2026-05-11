"""Pair-level evaluation of PyG 2D-baseline single-peptide regressors
(AttentiveFP / GIN-VN / GraphGPS).

Same anchor-truth pair eval as ``main_eval_chemprop_baseline_pair.py``,
but the per-peptide predictions come from the PyG trainer's already-
written ``per_peptide_predictions.csv`` instead of ``chemprop predict``.

Output schema is identical to the chemprop pair-eval so the existing
comparison code in ``docs/experiment/...`` and per-split aggregation
scripts read it without modification:

    <output-dir>/
        per_pair_predictions.pkl   # (split, regime, id_i, id_j,
                                   #  pampa_pred_i, pampa_pred_j,
                                   #  delta_y_pred, delta_y_true,
                                   #  abs_err, zone, type)
        per_split_metrics.csv      # per-split regime aggregates
        aggregated_metrics.csv     # 10-split mean / std
"""

import argparse
import logging
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.matched_molecular_pair_graph_loader import (    # noqa: E402
    PeptidePairGraphLoader,
    REGIMES,
)
from scripts.main_eval_chemprop_baseline_pair import (    # noqa: E402
    compute_pair_metrics,
    extract_type,
    _resolve_sources,
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument(
        "--baseline-dir", type=pathlib.Path, required=True,
        help="dir containing split<k>/run_0/per_peptide_predictions.csv for k=0..9",
    )
    parser.add_argument(
        "--config", type=pathlib.Path, required=True,
        help="YAML config providing paths.split_csv + data.sources",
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
    if "CycPeptMPDB_ID" not in peptides.columns or "SMILES" not in peptides.columns:
        raise KeyError(
            f"split csv missing CycPeptMPDB_ID or SMILES; has {list(peptides.columns)}"
        )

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
        if "CycPeptMPDB_ID" not in preds.columns or "pred" not in preds.columns:
            raise RuntimeError(
                f"split {split_k}: unexpected columns in {pred_csv}: "
                f"{list(preds.columns)} (need CycPeptMPDB_ID + pred)"
            )
        pampa_pred: dict[int, float] = dict(
            zip(preds["CycPeptMPDB_ID"].astype(int), preds["pred"].astype(float))
        )

        loader = PeptidePairGraphLoader(split_csv, sources, split_k=split_k)

        # Only IDs that actually appear in some edge need predictions — the
        # trainer's CSV (e.g. kelly_canonical.csv) may be a strict subset of
        # the multi-source split_csv used by the pair-graph loader.
        edge_ids: set[int] = set()
        for regime in REGIMES:
            edges = loader.edge_pools[regime]
            for col in ("id_i", "id_j"):
                edge_ids.update(int(x) for x in edges[col])
        missing = edge_ids - pampa_pred.keys()
        if missing:
            raise RuntimeError(
                f"split {split_k}: {len(missing)} peptide IDs appear in pair edges but "
                f"are not in {pred_csv}. First few: {sorted(missing)[:5]}"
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
    logging.info("wrote %s", args.output_dir)


if __name__ == "__main__":
    main()
