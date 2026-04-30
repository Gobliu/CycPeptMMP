"""Bin per-sample errors by target value for DMPNN (2D) vs PaiNN (3D).

Answers: is PaiNN uniformly worse across the target range, or specifically
worse at the clamped PAMPA boundaries (normalized target = ±1)?
If PaiNN's errors concentrate at the boundary stacks, a censored / Tobit
loss would selectively help it. If PaiNN is uniformly worse, loss change
won't flip the ordering.

Inputs:  same two CSVs as scripts/late_fusion_2d_3d.py (split 0 test set).
Output:  figures/error_profile_by_target.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

BIN_EDGES = np.arange(-1.0, 1.0001, 0.25)  # 8 bins of width 0.25 on [-1, 1]

WONG_BLUE = "#0072B2"
WONG_VERM = "#D55E00"


def main() -> None:
    df = load_and_merge()
    y = df["target"].to_numpy()
    y2 = df["pred_2d"].to_numpy()
    y3 = df["pred_3d"].to_numpy()
    n = len(df)

    # --- clamp-stack diagnostic -------------------------------------------
    at_lo = np.isclose(y, -1.0)
    at_hi = np.isclose(y, 1.0)
    interior = ~(at_lo | at_hi)
    print(f"N = {n}  (split 0 test)")
    print(f"  target == -1.00 (clamped low) : {at_lo.sum():>3d}  "
          f"({100*at_lo.mean():.1f}%)")
    print(f"  target == +1.00 (clamped high): {at_hi.sum():>3d}  "
          f"({100*at_hi.mean():.1f}%)")
    print(f"  interior (-1 < t < +1)        : {interior.sum():>3d}  "
          f"({100*interior.mean():.1f}%)")

    print("\n--- Clamp-stack error summary ---")
    for mask, name in [(at_lo, "clamped −1"), (at_hi, "clamped +1"), (interior, "interior")]:
        if mask.sum() == 0:
            print(f"  {name:>12}: (no rows)")
            continue
        mae2 = np.abs(y2[mask] - y[mask]).mean()
        mae3 = np.abs(y3[mask] - y[mask]).mean()
        b2 = (y2[mask] - y[mask]).mean()
        b3 = (y3[mask] - y[mask]).mean()
        print(
            f"  {name:>12}: DMPNN MAE={mae2:.4f} (bias={b2:+.4f})  "
            f"PaiNN MAE={mae3:.4f} (bias={b3:+.4f})  "
            f"Δ(PaiNN−DMPNN) MAE={mae3-mae2:+.4f}"
        )

    # --- bin by target ----------------------------------------------------
    n_bins = len(BIN_EDGES) - 1
    idx = np.clip(np.digitize(y, BIN_EDGES) - 1, 0, n_bins - 1)

    mae_2d = np.full(n_bins, np.nan)
    mae_3d = np.full(n_bins, np.nan)
    bias_2d = np.full(n_bins, np.nan)
    bias_3d = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)

    for i in range(n_bins):
        m = idx == i
        counts[i] = m.sum()
        if counts[i] == 0:
            continue
        mae_2d[i] = np.abs(y2[m] - y[m]).mean()
        mae_3d[i] = np.abs(y3[m] - y[m]).mean()
        bias_2d[i] = (y2[m] - y[m]).mean()
        bias_3d[i] = (y3[m] - y[m]).mean()

    bin_labels = [
        f"[{BIN_EDGES[i]:+.2f}, {BIN_EDGES[i+1]:+.2f})"
        for i in range(n_bins)
    ]
    bin_labels[-1] = bin_labels[-1][:-1] + "]"  # last bin closed on right

    print("\n--- MAE by target bin ---")
    print(f"{'bin':>18}  {'N':>4}  {'DMPNN':>8}  {'PaiNN':>8}  {'Δ(P−D)':>8}")
    for i in range(n_bins):
        if counts[i] == 0:
            print(f"{bin_labels[i]:>18}  {0:>4}      ---       ---       ---")
            continue
        print(
            f"{bin_labels[i]:>18}  {counts[i]:>4}  "
            f"{mae_2d[i]:>8.4f}  {mae_3d[i]:>8.4f}  {mae_3d[i]-mae_2d[i]:+8.4f}"
        )

    print("\n--- Mean signed residual (pred − target) by target bin ---")
    print(f"{'bin':>18}  {'DMPNN':>8}  {'PaiNN':>8}")
    for i in range(n_bins):
        if counts[i] == 0:
            print(f"{bin_labels[i]:>18}     ---       ---")
            continue
        print(f"{bin_labels[i]:>18}  {bias_2d[i]:+8.4f}  {bias_3d[i]:+8.4f}")

    save_plot(bin_labels, counts, mae_2d, mae_3d, bias_2d, bias_3d)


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


def save_plot(
    bin_labels: list[str],
    counts: np.ndarray,
    mae_2d: np.ndarray,
    mae_3d: np.ndarray,
    bias_2d: np.ndarray,
    bias_3d: np.ndarray,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_bins = len(bin_labels)
    x = np.arange(n_bins)
    bar_w = 0.4

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    ax.bar(x - bar_w / 2, np.nan_to_num(mae_2d), bar_w, color=WONG_BLUE, label="DMPNN (2D)")
    ax.bar(x + bar_w / 2, np.nan_to_num(mae_3d), bar_w, color=WONG_VERM, label="PaiNN (3D)")
    y_top = np.nanmax(np.stack([mae_2d, mae_3d]))
    for xi in x:
        a = 0.0 if np.isnan(mae_2d[xi]) else mae_2d[xi]
        b = 0.0 if np.isnan(mae_3d[xi]) else mae_3d[xi]
        ax.text(xi, max(a, b) + y_top * 0.02, f"n={counts[xi]}", ha="center", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, rotation=35, ha="right", fontsize=11)
    ax.set_ylabel("MAE", fontsize=16)
    ax.set_xlabel("Target bin (Normalized PAMPA)", fontsize=16)
    ax.set_title("MAE by target bin", fontsize=18)
    ax.legend(fontsize=14)
    ax.tick_params(axis="y", labelsize=13)

    ax = axes[1]
    ax.bar(x - bar_w / 2, np.nan_to_num(bias_2d), bar_w, color=WONG_BLUE, label="DMPNN (2D)")
    ax.bar(x + bar_w / 2, np.nan_to_num(bias_3d), bar_w, color=WONG_VERM, label="PaiNN (3D)")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, rotation=35, ha="right", fontsize=11)
    ax.set_ylabel("Mean signed residual (pred − target)", fontsize=16)
    ax.set_xlabel("Target bin", fontsize=16)
    ax.set_title("Bias by target bin  (+ = overpredict, − = underpredict)", fontsize=18)
    ax.legend(fontsize=14)
    ax.tick_params(axis="y", labelsize=13)

    fig.tight_layout()
    out = OUT_DIR / "error_profile_by_target.png"
    fig.savefig(out, dpi=150)
    print(f"\nSaved plot → {out}")


if __name__ == "__main__":
    main()
