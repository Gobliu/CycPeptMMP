"""Late-fusion diagnostic: combine DMPNN (2D) and PaiNN (3D) test predictions.

Fits weights by minimizing **MAE** (L1 loss). Reports:
  - each model alone
  - simple average (w=0.5)
  - convex combo  w*y_2d + (1-w)*y_3d, w in [0,1]  (1 free parameter)
  - linear combo  a*y_2d + b*y_3d + c             (3 free parameters, L1 regression)

Fitting weights on the same set used for evaluation gives an *optimistic upper
bound* ("is there ANY orthogonal signal?"). A K-fold CV on the test set gives
an honest generalization estimate.

Inputs:
  DMPNN: experiments/dmpnn/no_pretrain/random/regression/DMPNN_seed0.csv
  PaiNN: experiments/painn/run_painn_ensemble_2env_split0/test_predictions.csv
Output:
  figures/late_fusion_2d_3d.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PAINN_CSV = (
    REPO_ROOT
    / "experiments"
    / "painn"
    / "run_painn_ensemble_2env_split0"
    / "test_predictions.csv"
)
DMPNN_CSV = (
    REPO_ROOT
    / "experiments"
    / "dmpnn"
    / "no_pretrain"
    / "random"
    / "regression"
    / "DMPNN_seed0.csv"
)
OUT_DIR = REPO_ROOT / "figures"

K_FOLDS = 5
SEED = 0

WONG_BLUE = "#0072B2"
WONG_VERM = "#D55E00"
WONG_GREEN = "#009E73"


def main() -> None:
    df = load_and_merge()
    y = df["target"].to_numpy()
    y2 = df["pred_2d"].to_numpy()
    y3 = df["pred_3d"].to_numpy()
    n = len(df)
    print(f"N = {n}  (split 0 test set)")

    # ---- individual models -------------------------------------------------
    print("\n=== Individual models ===")
    m2 = metrics(y, y2)
    m3 = metrics(y, y3)
    print(f"  DMPNN (2D): {fmt(m2)}")
    print(f"  PaiNN (3D): {fmt(m3)}")

    resid_2d = y2 - y
    resid_3d = y3 - y
    resid_corr = float(np.corrcoef(resid_2d, resid_3d)[0, 1])
    print(f"\nResidual correlation (2D vs 3D): {resid_corr:+.4f}")
    print("  ~+1.0 => errors aligned, little orthogonal signal")
    print("  ~ 0.0 => errors independent, fusion likely helps")

    # ---- fusion fit on the full test set (OPTIMISTIC upper bound) ---------
    print("\n=== Fusion (fit on test; OPTIMISTIC upper bound) ===")
    y_avg = 0.5 * y2 + 0.5 * y3
    print(f"  Simple avg (w=0.5)           : {fmt(metrics(y, y_avg))}")

    w = fit_convex_weight(y, y2, y3)
    y_conv = w * y2 + (1.0 - w) * y3
    print(f"  Convex combo (w_2d={w:.4f})   : {fmt(metrics(y, y_conv))}")

    a, b, c = fit_linear(y, y2, y3)
    y_lin = a * y2 + b * y3 + c
    print(
        f"  Linear combo (a={a:+.4f}, b={b:+.4f}, c={c:+.4f}): "
        f"{fmt(metrics(y, y_lin))}"
    )

    # ---- honest K-fold CV estimate ----------------------------------------
    print(f"\n=== {K_FOLDS}-fold CV on test set (honest generalization estimate) ===")
    cv = kfold_cv_linear(y, y2, y3, k=K_FOLDS, seed=SEED)
    print(f"  Linear combo, weights fit per fold: {fmt(cv)}")

    # ---- verdict -----------------------------------------------------------
    print("\n=== Verdict (MAE) ===")
    best_solo_mae = min(m2["MAE"], m3["MAE"])
    lin_mae = metrics(y, y_lin)["MAE"]
    cv_mae = cv["MAE"]
    print(
        f"  Best solo MAE          : {best_solo_mae:.4f}"
        f"   ({'DMPNN' if m2['MAE'] <= m3['MAE'] else 'PaiNN'})"
    )
    print(f"  Linear fusion MAE (opt): {lin_mae:.4f}   (upper bound)")
    print(f"  Linear fusion MAE (CV) : {cv_mae:.4f}   (honest)")
    delta_opt = (best_solo_mae - lin_mae) / best_solo_mae * 100
    delta_cv = (best_solo_mae - cv_mae) / best_solo_mae * 100
    print(f"  MAE reduction vs best solo: {delta_opt:+.2f}% (opt)  {delta_cv:+.2f}% (CV)")

    # ---- plot --------------------------------------------------------------
    save_plot(y, y2, y3, y_lin, resid_2d, resid_3d, resid_corr)


def load_and_merge() -> pd.DataFrame:
    painn = pd.read_csv(PAINN_CSV)[["name", "target", "pred"]].rename(
        columns={"pred": "pred_3d"}
    )
    dmpnn = pd.read_csv(DMPNN_CSV)[
        ["CycPeptMPDB_ID", "Normalized_PAMPA", "Pred_0"]
    ].rename(
        columns={
            "CycPeptMPDB_ID": "name",
            "Pred_0": "pred_2d",
            "Normalized_PAMPA": "target_dmpnn",
        }
    )
    merged = painn.merge(dmpnn, on="name", how="inner")
    if len(merged) != len(painn) or len(merged) != len(dmpnn):
        raise ValueError(
            f"Row count mismatch: painn={len(painn)}, dmpnn={len(dmpnn)}, "
            f"merged={len(merged)}"
        )
    target_gap = float((merged["target"] - merged["target_dmpnn"]).abs().max())
    if target_gap > 1e-10:
        raise ValueError(f"Targets differ between files: max |diff| = {target_gap}")
    return merged[["name", "target", "pred_2d", "pred_3d"]]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "Pearson": pearson}


def fit_convex_weight(y: np.ndarray, y2: np.ndarray, y3: np.ndarray) -> float:
    """w in [0, 1] minimizing MAE of w*y2 + (1-w)*y3 via a fine grid.

    MAE is piecewise linear and convex in w, so a grid at 1e-4 resolution
    lands within 1e-4 of the true LAD optimum.
    """
    grid = np.linspace(0.0, 1.0, 10_001)
    preds = np.outer(grid, y2) + np.outer(1.0 - grid, y3)  # (G, N)
    mae = np.mean(np.abs(preds - y[None, :]), axis=1)      # (G,)
    return float(grid[int(np.argmin(mae))])


def fit_linear(
    y: np.ndarray, y2: np.ndarray, y3: np.ndarray
) -> tuple[float, float, float]:
    """Exact L1 regression (LAD) for y ~ a*y2 + b*y3 + c via linear programming.

    Variables: [a, b, c, t_1, ..., t_n] with t_i >= 0.
    Objective: minimize sum(t_i).
    Constraints (per row i, residual r_i = y_i - a*y2_i - b*y3_i - c):
        t_i >=  r_i   =>   -a*y2_i - b*y3_i - c - t_i <= -y_i
        t_i >= -r_i   =>    a*y2_i + b*y3_i + c - t_i <=  y_i
    """
    n = len(y)
    c_obj = np.concatenate([np.zeros(3), np.ones(n)])

    A1 = np.column_stack([-y2, -y3, -np.ones(n), -np.eye(n)])
    b1 = -y
    A2 = np.column_stack([y2, y3, np.ones(n), -np.eye(n)])
    b2 = y
    A_ub = np.vstack([A1, A2])
    b_ub = np.concatenate([b1, b2])

    bounds = [(None, None), (None, None), (None, None)] + [(0, None)] * n
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"L1 regression LP failed: {res.message}")
    a, b, c = res.x[0], res.x[1], res.x[2]
    return float(a), float(b), float(c)


def kfold_cv_linear(
    y: np.ndarray, y2: np.ndarray, y3: np.ndarray, k: int, seed: int
) -> dict:
    """K-fold OOF predictions for the 3-parameter L1 linear combo."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    oof = np.empty_like(y, dtype=float)
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        a, b, c = fit_linear(y[tr], y2[tr], y3[tr])
        oof[te] = a * y2[te] + b * y3[te] + c
    return metrics(y, oof)


def fmt(d: dict) -> str:
    return "  ".join(f"{k}={v:.4f}" for k, v in d.items())


def save_plot(
    y: np.ndarray,
    y2: np.ndarray,
    y3: np.ndarray,
    y_lin: np.ndarray,
    resid_2d: np.ndarray,
    resid_3d: np.ndarray,
    resid_corr: float,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    ax.scatter(resid_2d, resid_3d, s=22, alpha=0.55, color=WONG_BLUE, edgecolor="none")
    lim = float(max(np.abs(resid_2d).max(), np.abs(resid_3d).max())) * 1.05
    ax.plot([-lim, lim], [-lim, lim], "--", color="gray", linewidth=1)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("DMPNN (2D) residual", fontsize=16)
    ax.set_ylabel("PaiNN (3D) residual", fontsize=16)
    ax.set_title(f"Residual correlation = {resid_corr:+.3f}", fontsize=18)
    ax.tick_params(labelsize=13)

    ax = axes[1]
    ax.scatter(y, y2, s=22, alpha=0.45, color=WONG_BLUE, label="DMPNN (2D)")
    ax.scatter(y, y3, s=22, alpha=0.45, color=WONG_VERM, label="PaiNN (3D)")
    ax.scatter(y, y_lin, s=22, alpha=0.55, color=WONG_GREEN, label="Linear fusion")
    lo = float(min(y.min(), y2.min(), y3.min(), y_lin.min()))
    hi = float(max(y.max(), y2.max(), y3.max(), y_lin.max()))
    ax.plot([lo, hi], [lo, hi], "--", color="gray", linewidth=1)
    ax.set_xlabel("Target (normalized PAMPA)", fontsize=16)
    ax.set_ylabel("Prediction", fontsize=16)
    ax.set_title("Predictions vs Target", fontsize=18)
    ax.legend(fontsize=14, loc="upper left")
    ax.tick_params(labelsize=13)

    fig.tight_layout()
    out = OUT_DIR / "late_fusion_2d_3d.png"
    fig.savefig(out, dpi=150)
    print(f"\nSaved plot → {out}")


if __name__ == "__main__":
    main()
