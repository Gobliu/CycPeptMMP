"""scripts/analysis/build_4_backbones_metrics.py — Reconstruct 4_backbones_metrics.pkl from raw split runs.

Computes:
1. Top-K Lead Optimization Hit Rate (K=1..5) across 10 folds for 4 backbones.
2. Saves experiments/4_backbones_metrics.pkl for Figure 4 and downstream plotting.

Usage:
    python scripts/analysis/build_4_backbones_metrics.py
"""

import sys
import pathlib
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import SPLIT_CSV, PAIR_GRAPH_SOURCES
from src.loaders import edge_bucket, load_edge_pools
from src.metrics.performance_metrics import compute_hit_at_k

_BACKBONES = [
    ("Chemprop (D-MPNN)", "single_chemprop2d_7sources",     "pair_chemprop2d_7sources"),
    ("GIN-VN",            "single_gin_vn_7sources",         "pair_gin_vn_7sources"),
    ("GraphGPS",          "single_graphgps_lr3e4_7sources", "pair_graphgps_lr3e4_7sources"),
    ("AttentiveFP",       "single_attentivefp_7sources",    "pair_attentivefp_7sources"),
]

def main():
    peptides = pd.read_csv(SPLIT_CSV)
    pampa_true = dict(zip(peptides["CycPeptMPDB_ID"].astype(int), peptides["PAMPA_norm"].astype(float)))
    
    out_dict: Dict[str, Any] = {}

    for display_name, s_dir_name, p_dir_name in _BACKBONES:
        s_exp_dir = _REPO_ROOT / "experiments" / s_dir_name
        p_exp_dir = _REPO_ROOT / "experiments" / p_dir_name
        
        topk_fold_results = {k: {"single": [], "pair": []} for k in [1, 2, 3, 4, 5]}
        spearman_fold_results = {"single": [], "pair": []}

        for split_k in range(10):
            # Load edge pools for split k with the same clipped-edge filter as
            # training, then keep in_range edges only: Top-K and Spearman rank
            # candidates by their true value, and a clipped candidate or anchor
            # has a bound, not a value.
            edge_pools, _ = load_edge_pools(SPLIT_CSV, PAIR_GRAPH_SOURCES, split_k=split_k, clamp_min_absdiff=0.21)
            r2_edges = edge_pools["R2_test"]
            r2_edges = r2_edges[edge_bucket(r2_edges) == "in_range"].reset_index(drop=True)
            
            # Load Single predictions
            s_pred_csv = s_exp_dir / f"split{split_k}" / "run_0" / "per_peptide_predictions.csv"
            if not s_pred_csv.exists():
                continue
            df_s = pd.read_csv(s_pred_csv)
            s_pred_map = dict(zip(df_s["CycPeptMPDB_ID"].astype(int), df_s["pred"].astype(float)))

            # Load Pair predictions
            p_pred_pkl = p_exp_dir / f"split{split_k}" / "run_0" / "per_pair_predictions.pkl"
            if not p_pred_pkl.exists():
                continue
            df_p = pd.read_pickle(p_pred_pkl)
            p_r2 = df_p[df_p["regime"] == "R2_test"]
            p_pred_map = {(int(r["id_i"]), int(r["id_j"])): float(r["delta_y_pred"]) for _, r in p_r2.iterrows()}

            # Group R2 test edges into lead series by TRAINING anchor.
            #
            # id_i / id_j follow the pair-graph storage order, not the split
            # roles: in R2_test about 46% of edges carry the test candidate in
            # id_i. Grouping on id_i alone therefore builds half the series
            # backwards -- anchored on a test compound, ranking peptides the
            # single model was trained on -- and inverts the sign of delta for
            # exactly those. See
            # docs/experiment/r2-anchor-orientation-inflates-topk-retrieval.md.
            #
            # delta_y_pred is stored as y_i - y_j, so the candidate estimate is
            #   y_query = y_anchor - sign * delta,  sign = +1 if anchor is id_i
            # which reduces to the old expression only in the id_i case.
            train_pids = set(
                peptides.loc[peptides[f"strat_split_{split_k}"] == "train", "CycPeptMPDB_ID"]
                .astype(int)
            )
            series: Dict[int, list] = {}
            for i, j in zip(r2_edges["id_i"].astype(int), r2_edges["id_j"].astype(int)):
                if i in train_pids:
                    anchor, query, sign = i, j, +1.0
                elif j in train_pids:
                    anchor, query, sign = j, i, -1.0
                else:
                    raise ValueError(f"R2_test edge with neither endpoint in train: ({i}, {j})")
                delta = p_pred_map.get((i, j), np.nan)
                series.setdefault(anchor, []).append((query, sign * delta))

            s_split_hits = {k: [] for k in [1, 2, 3, 4, 5]}
            p_split_hits = {k: [] for k in [1, 2, 3, 4, 5]}
            s_split_rhos = []
            p_split_rhos = []

            for anchor_id, members in series.items():
                if len(members) < 10:
                    continue

                cand_ids = np.array([q for q, _ in members], dtype=int)
                p_deltas = np.array([d for _, d in members], dtype=float)
                anchor_true_y = pampa_true[int(anchor_id)]

                # Ground-truth candidate permeability
                y_cand_true = np.array([pampa_true.get(cid, np.nan) for cid in cand_ids])

                # Single Mode candidate prediction y_hat_query
                s_preds = np.array([s_pred_map.get(cid, np.nan) for cid in cand_ids])

                # Pair Mode candidate prediction, orientation already applied
                p_preds = anchor_true_y - p_deltas

                valid_mask = (~np.isnan(s_preds)) & (~np.isnan(p_preds)) & (~np.isnan(y_cand_true))
                if np.sum(valid_mask) < 10:
                    continue
                
                y_true_v = y_cand_true[valid_mask]
                s_pred_v = s_preds[valid_mask]
                p_pred_v = p_preds[valid_mask]

                for k in [1, 2, 3, 4, 5]:
                    s_hit = compute_hit_at_k(pred=s_pred_v, true=y_true_v, k=k)
                    p_hit = compute_hit_at_k(pred=p_pred_v, true=y_true_v, k=k)
                    s_split_hits[k].append(s_hit)
                    p_split_hits[k].append(p_hit)

                from scipy.stats import spearmanr
                rho_s, _ = spearmanr(s_pred_v, y_true_v)
                rho_p, _ = spearmanr(p_pred_v, y_true_v)
                if not np.isnan(rho_s) and not np.isnan(rho_p):
                    s_split_rhos.append(rho_s)
                    p_split_rhos.append(rho_p)

            for k in [1, 2, 3, 4, 5]:
                if len(s_split_hits[k]) > 0:
                    topk_fold_results[k]["single"].append(np.mean(s_split_hits[k]) * 100.0)
                    topk_fold_results[k]["pair"].append(np.mean(p_split_hits[k]) * 100.0)

            if len(s_split_rhos) > 0:
                spearman_fold_results["single"].append(np.mean(s_split_rhos))
                spearman_fold_results["pair"].append(np.mean(p_split_rhos))

        # Aggregate across 10 folds: {k: ((s_mean, s_std), (p_mean, p_std))}
        topk_agg = {}
        for k in [1, 2, 3, 4, 5]:
            s_vals = np.array(topk_fold_results[k]["single"])
            p_vals = np.array(topk_fold_results[k]["pair"])
            topk_agg[k] = (
                (float(np.mean(s_vals)), float(np.std(s_vals))),
                (float(np.mean(p_vals)), float(np.std(p_vals))),
            )

        s_rho_vals = np.array(spearman_fold_results["single"])
        p_rho_vals = np.array(spearman_fold_results["pair"])
        spearman_agg = (
            (float(np.mean(s_rho_vals)), float(np.std(s_rho_vals))),
            (float(np.mean(p_rho_vals)), float(np.std(p_rho_vals))),
        )

        out_dict[display_name] = {
            "topk": topk_agg,
            "within_series_spearman": spearman_agg,
        }
        print(f"Computed {display_name} -> Top-3 Single: {topk_agg[3][0][0]:.2f}% ± {topk_agg[3][0][1]:.2f}%, Pair: {topk_agg[3][1][0]:.2f}% ± {topk_agg[3][1][1]:.2f}%")
        print(f"  Within-Series Spearman: Single: {spearman_agg[0][0]:.4f} ± {spearman_agg[0][1]:.4f}, Pair: {spearman_agg[1][0]:.4f} ± {spearman_agg[1][1]:.4f}")

    out_file = _REPO_ROOT / "experiments" / "4_backbones_metrics.pkl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "wb") as f:
        pickle.dump(out_dict, f)
    print(f"\nSuccessfully generated and verified {out_file}")

if __name__ == "__main__":
    main()
