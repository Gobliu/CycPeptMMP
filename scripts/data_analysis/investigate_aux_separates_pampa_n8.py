"""Screen aux features for univariate separation of PAMPA <= -8 (tail) vs rest.

Per-molecule feature set (built from the 9-aux cache):
    hexane_mean_{f}, hexane_std_{f}        -> 18
    water_mean_{f}, water_std_{f}          -> 18
    delta_mean_{f} = hex_mean - water_mean -> 9
    delta_std_{f}  = hex_std  - water_std  -> 9
Total: 54 features.

For each feature, compute:
    median[tail] vs median[rest]
    AUC(feature, is_tail)             -- proxy for separability
    AUC_signed = max(AUC, 1 - AUC)    -- flip sign so higher means easier to separate

Prints the top-20 by AUC_signed and saves full ranking to CSV.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

CACHE_FILE = REPO_ROOT / "data" / "CycPeptMPDB-4D_hexane+water_noH_9aux.pt"
CSV_FILE   = REPO_ROOT / "data" / "CycPeptMPDB-4D.csv"
OUT_CSV    = REPO_ROOT / "docs" / "experiments" / "aux_separates_pampa_n8_ranking.csv"


def main() -> None:
    cache = torch.load(CACHE_FILE, weights_only=False)
    aux_names = cache["aux_feature_names"]
    envs      = cache["envs"]   # ['hexane', 'water']
    n_aux     = len(aux_names)

    # Build per-molecule feature table from the cache.
    rows_feat = []
    rows_meta = []
    for m in cache["molecules"]:
        entry = {"CycPeptMPDB_ID": str(m["CycPeptMPDB_ID"]), "label": float(m["label"])}
        hex_arr = m["aux_targets"]["hexane"].numpy()  # (100, 9)
        wat_arr = m["aux_targets"]["water"].numpy()
        hex_mean, hex_std = hex_arr.mean(axis=0), hex_arr.std(axis=0)
        wat_mean, wat_std = wat_arr.mean(axis=0), wat_arr.std(axis=0)
        d_mean = hex_mean - wat_mean
        d_std  = hex_std  - wat_std
        feats = {}
        for i, a in enumerate(aux_names):
            feats[f"hex_mean_{a}"]   = hex_mean[i]
            feats[f"hex_std_{a}"]    = hex_std[i]
            feats[f"wat_mean_{a}"]   = wat_mean[i]
            feats[f"wat_std_{a}"]    = wat_std[i]
            feats[f"delta_mean_{a}"] = d_mean[i]
            feats[f"delta_std_{a}"]  = d_std[i]
        rows_feat.append(feats)
        rows_meta.append(entry)
    df_feat = pd.DataFrame(rows_feat)
    df_meta = pd.DataFrame(rows_meta)
    df = pd.concat([df_meta, df_feat], axis=1)

    # label semantics: cache.label is raw PAMPA (verified by sample value range).
    print(f"loaded {len(df)} molecules")
    print(f"label range: [{df.label.min():.3f}, {df.label.max():.3f}]")

    is_tail = (df["label"] <= -8.0).astype(int).to_numpy()
    n_tail, n_rest = int(is_tail.sum()), int((1 - is_tail).sum())
    print(f"tail (PAMPA <= -8): {n_tail}   rest: {n_rest}")

    feat_cols = [c for c in df.columns if c not in ("CycPeptMPDB_ID", "label")]
    stats = []
    for c in feat_cols:
        x = df[c].to_numpy()
        if np.isnan(x).any():
            raise ValueError(f"Feature {c!r} contains NaN.")
        auc = roc_auc_score(is_tail, x)
        stats.append({
            "feature": c,
            "median_tail": float(np.median(x[is_tail == 1])),
            "median_rest": float(np.median(x[is_tail == 0])),
            "mean_tail":   float(np.mean(x[is_tail == 1])),
            "mean_rest":   float(np.mean(x[is_tail == 0])),
            "auc":         float(auc),
            "auc_signed":  float(max(auc, 1 - auc)),
        })
    rank = pd.DataFrame(stats).sort_values("auc_signed", ascending=False).reset_index(drop=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rank.to_csv(OUT_CSV, index=False)
    print(f"\nfull ranking saved -> {OUT_CSV}")

    print("\n=== top-20 features by univariate AUC for PAMPA <= -8 ===")
    with pd.option_context("display.max_rows", None, "display.width", 160, "display.float_format", "{:.4f}".format):
        print(rank.head(20).to_string(index=False))

    # Quick cheap check: what does the best single-feature threshold buy us?
    best = rank.iloc[0]["feature"]
    x = df[best].to_numpy()
    # choose threshold maximizing Youden J = TPR - FPR
    sorted_x = np.sort(np.unique(x))
    best_j, best_thr, best_dir = -1.0, None, None
    for t in sorted_x:
        for direction in (">=", "<="):
            pred = (x >= t) if direction == ">=" else (x <= t)
            tp = int(((pred == 1) & (is_tail == 1)).sum())
            fp = int(((pred == 1) & (is_tail == 0)).sum())
            tpr = tp / max(n_tail, 1)
            fpr = fp / max(n_rest, 1)
            j = tpr - fpr
            if j > best_j:
                best_j, best_thr, best_dir = j, float(t), direction
    pred = (x >= best_thr) if best_dir == ">=" else (x <= best_thr)
    tp = int(((pred == 1) & (is_tail == 1)).sum())
    fp = int(((pred == 1) & (is_tail == 0)).sum())
    fn = int(((pred == 0) & (is_tail == 1)).sum())
    tn = int(((pred == 0) & (is_tail == 0)).sum())
    print(f"\n=== best single-feature threshold on {best!r} ===")
    print(f"rule: tail  <=>  {best} {best_dir} {best_thr:.4f}")
    print(f"  TPR (recall on tail)   = {tp}/{n_tail} = {tp/n_tail:.3f}")
    print(f"  FPR (false alarm)      = {fp}/{n_rest} = {fp/n_rest:.4f}")
    print(f"  Precision (PPV on tail)= {tp}/{tp+fp} = {tp/max(tp+fp,1):.3f}")
    print(f"  Specificity            = {tn/n_rest:.3f}")
    print(f"  Youden J               = {best_j:.3f}")

    # -------------------------------------------------------------------
    # Simple multivariate ceiling: 5-fold CV logistic regression
    # -------------------------------------------------------------------
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold

    X = df[feat_cols].to_numpy()
    y = is_tail
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    fold_aucs = []
    oof_scores = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(
            sc.transform(X[tr]), y[tr]
        )
        oof_scores[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        fold_aucs.append(roc_auc_score(y[te], oof_scores[te]))
    lr_auc = roc_auc_score(y, oof_scores)
    print("\n=== 5-fold CV logistic regression (all 54 aux features, class-balanced) ===")
    print(f"  per-fold AUCs: {['%.3f' % a for a in fold_aucs]}")
    print(f"  pooled OOF AUC: {lr_auc:.3f}")
    # Threshold at same recall as univariate best, compare precision.
    thr_at_recall_59 = np.quantile(oof_scores[y == 1], 1 - 0.594)  # keep top 59% of tail
    pred = (oof_scores >= thr_at_recall_59).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    print(f"  at ~59% tail recall: precision = {tp}/{tp+fp} = {tp/max(tp+fp,1):.3f}")

    # Top-5 features, same CV
    top5 = rank["feature"].iloc[:5].tolist()
    X5 = df[top5].to_numpy()
    fold_aucs5 = []
    oof5 = np.zeros(len(y))
    for tr, te in skf.split(X5, y):
        sc = StandardScaler().fit(X5[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(
            sc.transform(X5[tr]), y[tr]
        )
        oof5[te] = clf.predict_proba(sc.transform(X5[te]))[:, 1]
        fold_aucs5.append(roc_auc_score(y[te], oof5[te]))
    print(f"\n=== 5-fold CV logistic regression (top-5 features only) ===")
    print(f"  top-5 features: {top5}")
    print(f"  per-fold AUCs: {['%.3f' % a for a in fold_aucs5]}")
    print(f"  pooled OOF AUC: {roc_auc_score(y, oof5):.3f}")


if __name__ == "__main__":
    main()
