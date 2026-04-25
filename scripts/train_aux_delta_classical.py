"""Classical ML on Δ(hexane − water) aux features for PAMPA prediction.

Per peptide, computes Δmean and Δstd over conformers for each of 9 aux features:
    9 aux x 2 stats (Δmean, Δstd) x 1 delta = 18 features.

This is the Δ-as-input counterpart to scripts/train_aux_classical.py (which
uses 36 per-env features: hexane and water separately). Same 10 splits, same
4 models (Ridge, RandomForest, XGBoost, MLP), same clamp+metrics so results
are directly comparable.

Motivated by PEGASUS (Baker et al. 2026, J. Med. Chem.): ΔG_hex/ΔG_water
correlates R=0.91 with ChromlogD7.4 on their test set. Explicit Δ features
might help linear/small-data models that can't easily subtract two columns.

Output:
    experiments/aux_classical/aux_delta_classical_results.csv
    experiments/aux_classical/aux_delta_classical_predictions.csv
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CACHE_PATH = REPO_ROOT / "data" / "CycPeptMPDB-4D_hexane+water_noH_9aux.pt"
CSV_PATH = REPO_ROOT / "data" / "CycPeptMPDB-4D.csv"
OUT_DIR = REPO_ROOT / "experiments" / "aux_classical"

SEED = 42


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading cache: {CACHE_PATH}")
    cache = torch.load(CACHE_PATH, weights_only=False, map_location="cpu")
    print(f"Loading CSV:   {CSV_PATH}")
    df_csv = pd.read_csv(CSV_PATH)

    envs = list(cache["envs"])
    aux_names = cache["aux_feature_names"]
    print(f"Envs: {envs}   Aux features: {aux_names}")
    if envs != ["hexane", "water"]:
        raise ValueError(
            f"Expected envs=['hexane','water'] to compute Δ=hex-water; got {envs}"
        )

    feat_names = (
        [f"delta_mean_{a}" for a in aux_names]
        + [f"delta_std_{a}" for a in aux_names]
    )
    assert len(feat_names) == 2 * 9 == 18

    ids, features, targets = build_delta_features(cache, df_csv, envs, aux_names)
    print(f"Features shape: {features.shape}   targets shape: {targets.shape}")
    print(f"Feature names: {feat_names}")

    results, predictions = [], []
    t0 = time.time()
    for split in range(10):
        split_col = f"split_{split}"
        train_i, val_i, test_i = partition_indices(ids, df_csv, split_col)
        X_tr, y_tr = features[train_i], targets[train_i]
        X_va, y_va = features[val_i], targets[val_i]
        X_te, y_te = features[test_i], targets[test_i]
        print(f"\n=== split {split}  train={len(y_tr)} val={len(y_va)} test={len(y_te)} ===")

        r_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=SEED))
        r_pred = fit_predict(r_model, X_tr, y_tr, X_te)
        results.append(metrics_row(split, "ridge", r_pred, y_te))

        rf_model = RandomForestRegressor(
            n_estimators=500, max_depth=None, min_samples_leaf=3,
            n_jobs=-1, random_state=SEED,
        )
        rf_model.fit(X_tr, y_tr)
        rf_pred = rf_model.predict(X_te)
        results.append(metrics_row(split, "random_forest", rf_pred, y_te))

        xgb_model = xgb.XGBRegressor(
            n_estimators=2000, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            early_stopping_rounds=50, random_state=SEED,
            n_jobs=-1, verbosity=0,
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        xgb_pred = xgb_model.predict(X_te)
        results.append(metrics_row(split, "xgboost", xgb_pred, y_te))

        mlp_model = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                learning_rate_init=1e-3,
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=20,
                random_state=SEED,
            ),
        )
        mlp_model.fit(X_tr, y_tr)
        mlp_pred = mlp_model.predict(X_te)
        results.append(metrics_row(split, "mlp", mlp_pred, y_te))

        test_ids = ids[test_i]
        for model_name, pred in [("ridge", r_pred), ("random_forest", rf_pred),
                                 ("xgboost", xgb_pred), ("mlp", mlp_pred)]:
            pred_clamped = np.clip(pred, -1.0, 1.0)
            for pid, t, p in zip(test_ids, y_te, pred_clamped):
                predictions.append({
                    "split": split, "model": model_name,
                    "CycPeptMPDB_ID": pid,
                    "target": float(t),
                    "pred": float(p),
                })

        print(f"  ridge         MAE={results[-4]['mae']:.4f}  R²={results[-4]['r2']:.4f}")
        print(f"  random_forest MAE={results[-3]['mae']:.4f}  R²={results[-3]['r2']:.4f}")
        print(f"  xgboost       MAE={results[-2]['mae']:.4f}  R²={results[-2]['r2']:.4f}  "
              f"best_iter={xgb_model.best_iteration}")
        print(f"  mlp           MAE={results[-1]['mae']:.4f}  R²={results[-1]['r2']:.4f}")

    res_df = pd.DataFrame(results)
    pred_df = pd.DataFrame(predictions)
    res_df.to_csv(OUT_DIR / "aux_delta_classical_results.csv", index=False)
    pred_df.to_csv(OUT_DIR / "aux_delta_classical_predictions.csv", index=False)
    print(f"\nWrote: {OUT_DIR / 'aux_delta_classical_results.csv'}")
    print(f"Wrote: {OUT_DIR / 'aux_delta_classical_predictions.csv'}")

    print(f"\n=== Aggregate across 10 splits (wall time {time.time() - t0:.1f}s) ===")
    print(f"{'model':<15} {'MAE mean':>10} {'MAE std':>10} {'R² mean':>10} {'Pearson':>10}")
    for model in ("ridge", "random_forest", "xgboost", "mlp"):
        d = res_df[res_df["model"] == model]
        print(f"{model:<15} {d['mae'].mean():>10.4f} {d['mae'].std():>10.4f} "
              f"{d['r2'].mean():>10.4f} {d['pearson'].mean():>10.4f}")


def build_delta_features(cache, df_csv, envs, aux_names):
    """Returns (ids, features, targets). Features = Δmean ++ Δstd, hexane − water."""
    raw = df_csv[["CycPeptMPDB_ID", "PAMPA"]].copy()
    raw["CycPeptMPDB_ID"] = raw["CycPeptMPDB_ID"].astype(str)
    raw["PAMPA"] = raw["PAMPA"].clip(lower=-8.0, upper=-4.0)
    raw["target"] = (raw["PAMPA"] + 6.0) / 2.0
    target_map = dict(zip(raw["CycPeptMPDB_ID"], raw["target"]))

    hex_idx = envs.index("hexane")
    wat_idx = envs.index("water")
    n_aux = len(aux_names)
    n_feat = 2 * n_aux

    ids, feats, tgts = [], [], []
    for mol in cache["molecules"]:
        mid = str(mol["CycPeptMPDB_ID"])
        if mid not in target_map:
            raise KeyError(f"{mid} not in CSV targets")
        hex_arr = np.asarray(mol["aux_targets"][envs[hex_idx]])
        wat_arr = np.asarray(mol["aux_targets"][envs[wat_idx]])
        if hex_arr.shape[1] != n_aux or wat_arr.shape[1] != n_aux:
            raise ValueError(
                f"Mol {mid}: aux cols hex={hex_arr.shape[1]} water={wat_arr.shape[1]}, "
                f"expected {n_aux}."
            )
        delta_mean = hex_arr.mean(axis=0) - wat_arr.mean(axis=0)
        delta_std = hex_arr.std(axis=0) - wat_arr.std(axis=0)
        row = np.empty(n_feat, dtype=np.float32)
        row[:n_aux] = delta_mean
        row[n_aux:] = delta_std
        ids.append(mid)
        feats.append(row)
        tgts.append(target_map[mid])
    return np.asarray(ids), np.asarray(feats), np.asarray(tgts, dtype=np.float32)


def partition_indices(ids, df_csv, split_col):
    split_map = dict(zip(df_csv["CycPeptMPDB_ID"].astype(str), df_csv[split_col]))
    train, val, test = [], [], []
    for i, mid in enumerate(ids):
        assignment = split_map.get(mid)
        if assignment == "train":
            train.append(i)
        elif assignment == "val":
            val.append(i)
        elif assignment == "test":
            test.append(i)
        else:
            raise KeyError(
                f"Peptide {mid} has unexpected split assignment {assignment!r} in {split_col}"
            )
    return np.asarray(train), np.asarray(val), np.asarray(test)


def fit_predict(model, X_tr, y_tr, X_te):
    model.fit(X_tr, y_tr)
    return model.predict(X_te)


def metrics_row(split, model_name, pred, y_true):
    pred_c = np.clip(pred, -1.0, 1.0)
    err = pred_c - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    pearson = float(np.corrcoef(pred_c, y_true)[0, 1]) if len(pred_c) > 1 else float("nan")
    return {
        "split": split, "model": model_name,
        "mae": mae, "rmse": rmse, "r2": r2, "pearson": pearson,
    }


if __name__ == "__main__":
    main()
