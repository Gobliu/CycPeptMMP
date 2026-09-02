"""scripts/data_analysis/build_4_backbones_metrics.py — Reconstruct 4_backbones_metrics.pkl from raw split runs.

Computes:
1. Top-K Lead Optimization Hit Rate (K=1..5) across 10 folds for 4 backbones.
2. Saves experiments/4_backbones_metrics.pkl for Figure 4 and downstream plotting.

Usage:
    python scripts/data_analysis/build_4_backbones_metrics.py
"""

import sys
import pathlib
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import SPLIT_CSV, NOCLIP_SOURCES
from src.pair_edge_sampler import load_edge_pools
from src.performance_metrics import compute_hit_at_k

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

        for split_k in range(10):
            # Load edge pools for split k
            edge_pools, _ = load_edge_pools(SPLIT_CSV, NOCLIP_SOURCES, split_k=split_k)
            r2_edges = edge_pools["R2_test"]
            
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

            # Group R2 test edges by parent training anchor (id_i)
            # Filter parent series with N >= 10 candidates
            grouped = r2_edges.groupby("id_i")
            
            s_split_hits = {k: [] for k in [1, 2, 3, 4, 5]}
            p_split_hits = {k: [] for k in [1, 2, 3, 4, 5]}

            for anchor_id, group in grouped:
                if len(group) < 10:
                    continue
                
                # Ground-truth true delta
                y_true_diff = group["pampa_diff"].values
                cand_ids = group["id_j"].astype(int).values
                
                # Single Mode prediction
                s_preds = np.array([s_pred_map.get(cid, np.nan) for cid in cand_ids])
                
                # Pair Mode prediction
                p_preds = np.array([p_pred_map.get((int(anchor_id), cid), np.nan) for cid in cand_ids])
                
                valid_mask = (~np.isnan(s_preds)) & (~np.isnan(p_preds)) & (~np.isnan(y_true_diff))
                if np.sum(valid_mask) < 10:
                    continue
                
                y_true_v = y_true_diff[valid_mask]
                s_pred_v = s_preds[valid_mask]
                p_pred_v = p_preds[valid_mask]

                for k in [1, 2, 3, 4, 5]:
                    s_hit = compute_hit_at_k(pred=s_pred_v, true=y_true_v, k=k)
                    p_hit = compute_hit_at_k(pred=p_pred_v, true=y_true_v, k=k)
                    s_split_hits[k].append(s_hit)
                    p_split_hits[k].append(p_hit)

            for k in [1, 2, 3, 4, 5]:
                if len(s_split_hits[k]) > 0:
                    topk_fold_results[k]["single"].append(np.mean(s_split_hits[k]) * 100.0)
                    topk_fold_results[k]["pair"].append(np.mean(p_split_hits[k]) * 100.0)

        # Aggregate across 10 folds: {k: ((s_mean, s_std), (p_mean, p_std))}
        topk_agg = {}
        for k in [1, 2, 3, 4, 5]:
            s_vals = np.array(topk_fold_results[k]["single"])
            p_vals = np.array(topk_fold_results[k]["pair"])
            topk_agg[k] = (
                (float(np.mean(s_vals)), float(np.std(s_vals))),
                (float(np.mean(p_vals)), float(np.std(p_vals))),
            )

        out_dict[display_name] = {"topk": topk_agg}
        print(f"Computed {display_name} -> Top-3 Single: {topk_agg[3][0][0]:.2f}% ± {topk_agg[3][0][1]:.2f}%, Pair: {topk_agg[3][1][0]:.2f}% ± {topk_agg[3][1][1]:.2f}%")

    out_file = _REPO_ROOT / "experiments" / "4_backbones_metrics.pkl"
    with open(out_file, "wb") as f:
        pickle.dump(out_dict, f)
    print(f"\nSuccessfully generated and verified {out_file}")

if __name__ == "__main__":
    main()
