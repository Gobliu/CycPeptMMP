"""Can multivariate classifiers over 54 aux/delta features separate PAMPA <= -7.5?

Feature set: per-molecule aggregates from the 9-aux cache (means + stds across
100 conformers, per env, plus env-deltas). 54 features total.

Tried classifiers (all 5-fold stratified CV, class_weight='balanced' where applicable):
    - LogisticRegression (C=1)
    - LinearSVC (C=1)                          (hinge-style baseline)
    - SVC (RBF kernel, C=1, gamma='scale')
    - RandomForest (400 trees)
    - GradientBoosting (200 estimators, depth=3)

For each classifier report OOF AUC, and precision at fixed recall = 0.5 / 0.7.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

CACHE_FILE = REPO_ROOT / "data" / "CycPeptMPDB-4D_hexane+water_noH_9aux.pt"
OUT_CSV    = REPO_ROOT / "docs" / "experiments" / "aux_classifiers_pampa_n7p5.csv"
CUTOFF     = -7.5
SEED       = 0


def build_feature_table(cache):
    aux_names = cache["aux_feature_names"]
    rows_feat, rows_meta = [], []
    for m in cache["molecules"]:
        hex_arr = m["aux_targets"]["hexane"].numpy()
        wat_arr = m["aux_targets"]["water"].numpy()
        hex_mean, hex_std = hex_arr.mean(0), hex_arr.std(0)
        wat_mean, wat_std = wat_arr.mean(0), wat_arr.std(0)
        feats = {}
        for i, a in enumerate(aux_names):
            feats[f"hex_mean_{a}"]   = hex_mean[i]
            feats[f"hex_std_{a}"]    = hex_std[i]
            feats[f"wat_mean_{a}"]   = wat_mean[i]
            feats[f"wat_std_{a}"]    = wat_std[i]
            feats[f"delta_mean_{a}"] = hex_mean[i] - wat_mean[i]
            feats[f"delta_std_{a}"]  = hex_std[i]  - wat_std[i]
        rows_feat.append(feats)
        rows_meta.append({
            "CycPeptMPDB_ID": str(m["CycPeptMPDB_ID"]),
            "label": float(m["label"]),
        })
    return pd.concat([pd.DataFrame(rows_meta), pd.DataFrame(rows_feat)], axis=1)


def oof_scores(model_factory, X, y, needs_scaling: bool, skf):
    """5-fold OOF probability-like scores."""
    oof = np.zeros(len(y))
    fold_aucs = []
    for tr, te in skf.split(X, y):
        if needs_scaling:
            sc = StandardScaler().fit(X[tr])
            X_tr, X_te = sc.transform(X[tr]), sc.transform(X[te])
        else:
            X_tr, X_te = X[tr], X[te]
        clf = model_factory()
        clf.fit(X_tr, y[tr])
        if hasattr(clf, "predict_proba"):
            scores = clf.predict_proba(X_te)[:, 1]
        else:
            scores = clf.decision_function(X_te)
        oof[te] = scores
        fold_aucs.append(roc_auc_score(y[te], scores))
    return oof, fold_aucs


def precision_at_recall(y, scores, target_recall: float) -> tuple[float, float]:
    """Return (precision, threshold) at the smallest threshold that achieves
    at least `target_recall` on the positive class."""
    p, r, t = precision_recall_curve(y, scores)
    # Align: precision_recall_curve returns p and r of shape (n+1,), t of (n,)
    # (last p=1, r=0). Walk from high recall down.
    mask = r >= target_recall
    if not mask.any():
        return 0.0, float("nan")
    idx = np.where(mask)[0][-1]          # last index where recall >= target
    prec = p[idx]
    thr = t[idx] if idx < len(t) else float("nan")
    return float(prec), float(thr)


def main() -> None:
    cache = torch.load(CACHE_FILE, weights_only=False)
    df = build_feature_table(cache)
    feat_cols = [c for c in df.columns if c not in ("CycPeptMPDB_ID", "label")]

    y = (df["label"] <= CUTOFF).astype(int).to_numpy()
    X = df[feat_cols].to_numpy()
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    print(f"n_total={len(y)}  n_pos (PAMPA <= {CUTOFF})={n_pos}  n_neg={n_neg}  "
          f"pos_rate={n_pos/len(y):.3%}")
    print(f"n_features={X.shape[1]}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    configs = [
        ("LogReg (C=1, balanced)", True, lambda: LogisticRegression(
            max_iter=5000, C=1.0, class_weight="balanced", random_state=SEED,
        )),
        ("LinearSVC (C=1, balanced)", True, lambda: LinearSVC(
            C=1.0, class_weight="balanced", dual="auto", random_state=SEED, max_iter=5000,
        )),
        ("SVC-RBF (C=1, balanced)", True, lambda: SVC(
            C=1.0, kernel="rbf", gamma="scale", class_weight="balanced",
            probability=True, random_state=SEED,
        )),
        ("RandomForest (400 trees, balanced)", False, lambda: RandomForestClassifier(
            n_estimators=400, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED,
        )),
        ("GradientBoosting (200, depth=3)", False, lambda: GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=SEED,
        )),
    ]

    rows = []
    for name, needs_scale, factory in configs:
        scores, fold_aucs = oof_scores(factory, X, y, needs_scale, skf)
        auc = roc_auc_score(y, scores)
        ap  = average_precision_score(y, scores)
        p_at_50, _ = precision_at_recall(y, scores, 0.5)
        p_at_70, _ = precision_at_recall(y, scores, 0.7)
        p_at_90, _ = precision_at_recall(y, scores, 0.9)
        rows.append({
            "classifier": name,
            "auc_oof": auc,
            "avg_prec_oof": ap,
            "fold_aucs": [round(a, 3) for a in fold_aucs],
            "P@R=0.5": p_at_50,
            "P@R=0.7": p_at_70,
            "P@R=0.9": p_at_90,
        })
        print(f"\n{name}")
        print(f"  fold AUCs: {[f'{a:.3f}' for a in fold_aucs]}")
        print(f"  pooled AUC : {auc:.3f}   avg-precision: {ap:.3f}")
        print(f"  precision @ recall=0.5 : {p_at_50:.3f}")
        print(f"  precision @ recall=0.7 : {p_at_70:.3f}")
        print(f"  precision @ recall=0.9 : {p_at_90:.3f}")

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"\nsaved -> {OUT_CSV}")

    # Reference: what does "predict majority" give us?
    baseline_prec = n_pos / len(y)
    print(f"\n[reference] chance precision (= prevalence): {baseline_prec:.3%}")


if __name__ == "__main__":
    main()
