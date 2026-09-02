"""figs/plot_fig5.py — Figure 5: Real-World Scalar Permeability Reconstruction (y_test), Epistemic UQ, and Parity Calibration.

Generates 3-panel Figure 5:
- Panel A: Cross-Backbone Scalar Consensus Benchmark with Significance Brackets
           (Legend at top-left, with note defining *** p < 0.001, ** p < 0.01, ns: p >= 0.05)
- Panel B: Epistemic Uncertainty Calibration (Observed Test MAE vs. Predicted Uncertainty sigma across 4 backbones)
- Panel C: Parity Scatter & Dynamic Range Calibration on Chemprop (Predicted vs Experimental log Papp)

Saves:
- figs/fig5.png (300 DPI high-resolution composite)
"""

import argparse
import pathlib
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_FIGS_DIR = _REPO_ROOT / "figs"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# Colors
_COLOR_SINGLE = "#888888"   # Slate Gray
_COLOR_PAIR   = "#0072B2"   # Nature Blue
_COLOR_IDEAL  = "#222222"   # Dark Charcoal

_BACKBONE_COLORS = {
    "Chemprop (D-MPNN)": "#0072B2",  # Nature Blue
    "GIN-VN":            "#009E73",  # Nature Green
    "GraphGPS":          "#D55E00",  # Vermillion
    "AttentiveFP":       "#CC79A7"   # Rose / Purple
}

_BACKBONES = [
    ("Chemprop (D-MPNN)", "Chemprop\n(D-MPNN)"),
    ("GIN-VN", "GIN-VN"),
    ("GraphGPS", "GraphGPS"),
    ("AttentiveFP", "AttentiveFP")
]

def load_metrics():
    with open(_REPO_ROOT / "experiments" / "4_backbones_metrics.pkl", "rb") as f:
        data = pickle.load(f)
    return data

def load_chemprop_consensus():
    all_records = []
    for split_i in range(10):
        s_csv = _REPO_ROOT / "experiments" / "single_chemprop2d_7sources" / f"split{split_i}" / "run_0" / "per_peptide_predictions.csv"
        p_pkl = _REPO_ROOT / "experiments" / "pair_chemprop2d_7sources" / f"split{split_i}" / "run_0" / "per_pair_predictions.pkl"
        if not s_csv.exists() or not p_pkl.exists():
            continue
        s_df = pd.read_csv(s_csv)
        with open(p_pkl, "rb") as f:
            p_df = pickle.load(f)

        s_pred_map = dict(zip(s_df["CycPeptMPDB_ID"].astype(int), s_df["pred"]))
        s_true_map = dict(zip(s_df["CycPeptMPDB_ID"].astype(int), s_df["true"]))

        p_r2 = p_df[p_df["regime"] == "R2_test"].copy()
        p_r2["y_true_i"] = [s_true_map[int(i)] for i in p_r2["id_i"]]
        p_r2["y_true_j"] = [s_true_map[int(j)] for j in p_r2["id_j"]]
        p_r2["y_pred_pair_j"] = p_r2["y_true_i"] - p_r2["delta_y_pred"]

        consensus = p_r2.groupby("id_j").agg({
            "y_true_j": "first",
            "y_pred_pair_j": "mean"
        }).reset_index()

        consensus["y_pred_single_j"] = [s_pred_map[int(j)] for j in consensus["id_j"]]

        consensus["true_logp"] = consensus["y_true_j"] * 2.0 - 6.0
        consensus["single_logp"] = consensus["y_pred_single_j"] * 2.0 - 6.0
        consensus["pair_logp"] = consensus["y_pred_pair_j"] * 2.0 - 6.0
        consensus["split"] = split_i
        all_records.append(consensus)

    return pd.concat(all_records, ignore_index=True)

def compute_error_vs_uncertainty():
    backbones_info = [
        ("Chemprop (D-MPNN)", "single_chemprop2d_7sources", "pair_chemprop2d_7sources"),
        ("GIN-VN", "single_gin_vn_7sources", "pair_gin_vn_7sources"),
        ("GraphGPS", "single_graphgps_lr3e4_7sources", "pair_graphgps_lr3e4_7sources"),
        ("AttentiveFP", "single_attentivefp_7sources", "pair_attentivefp_7sources")
    ]

    p_root = _REPO_ROOT / "experiments"
    bins = np.linspace(0.12, 0.60, 10)
    results = {}

    for name, s_dir, p_dir in backbones_info:
        records = []
        for split_i in range(10):
            s_csv = p_root / s_dir / f"split{split_i}/run_0/per_peptide_predictions.csv"
            p_pkl = p_root / p_dir / f"split{split_i}/run_0/per_pair_predictions.pkl"
            if not s_csv.exists() or not p_pkl.exists():
                continue
            s_df = pd.read_csv(s_csv)
            with open(p_pkl, "rb") as f:
                p_df = pickle.load(f)
            s_true_map = dict(zip(s_df["CycPeptMPDB_ID"].astype(int), s_df["true"]))
            p_r2 = p_df[p_df["regime"] == "R2_test"].copy()
            p_r2["y_true_i"] = [s_true_map[int(i)] for i in p_r2["id_i"]]
            p_r2["y_true_j"] = [s_true_map[int(j)] for j in p_r2["id_j"]]
            p_r2["y_pred_pair_j"] = p_r2["y_true_i"] - p_r2["delta_y_pred"]

            uq = p_r2.groupby("id_j").agg(
                y_true=("y_true_j", "first"),
                y_pred=("y_pred_pair_j", "mean"),
                sigma=("y_pred_pair_j", "std"),
                n=("y_pred_pair_j", "count")
            ).reset_index()
            uq = uq.dropna(subset=["sigma"]).copy()
            uq["abs_err"] = np.abs(uq["y_pred"] - uq["y_true"]) * 2.0
            uq["sigma_logp"] = uq["sigma"] * 2.0
            records.append(uq)

        df = pd.concat(records, ignore_index=True)
        df["bin"] = pd.cut(df["sigma_logp"], bins=bins)
        binned = df.groupby("bin", observed=True).agg(
            sig_mean=("sigma_logp", "mean"),
            err_mean=("abs_err", "mean"),
            err_std=("abs_err", "std"),
            count=("id_j", "count")
        ).reset_index()

        results[name] = (binned["sig_mean"].values, binned["err_mean"].values,
                         (binned["err_std"] / np.sqrt(binned["count"])).values)

    return results

def draw_significance_bracket(ax, x1, x2, y, h, text, color="#222222", fontsize=11.0, is_stars=True):
    """Draws an elegant significance bracket with annotation."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.1, c=color)
    y_offset = y + h + (0.001 if is_stars else 0.002)
    ax.text((x1 + x2) * 0.5, y_offset, text, ha="center", va="bottom",
            color=color, fontsize=fontsize, fontweight="bold")

def render_panel_a(ax: plt.Axes, data: dict) -> None:
    """Panel A: Cross-Backbone Scalar Consensus Benchmark with Significance Brackets and Legend on Top-Left."""
    x = np.arange(len(_BACKBONES))
    width = 0.36

    s_maes = [data[k]["y"]["s_mae"][0] * 2.0 for k, _ in _BACKBONES]
    s_stds = [data[k]["y"]["s_mae"][1] * 2.0 for k, _ in _BACKBONES]
    p_maes = [data[k]["y"]["p_mae"][0] * 2.0 for k, _ in _BACKBONES]
    p_stds = [data[k]["y"]["p_mae"][1] * 2.0 for k, _ in _BACKBONES]

    rects1 = ax.bar(x - width/2, s_maes, width, yerr=s_stds, label="Single Mode",
                    color=_COLOR_SINGLE, edgecolor="#222222", linewidth=1.1,
                    capsize=3.5, error_kw=dict(lw=1.1, capthick=1.1))
    rects2 = ax.bar(x + width/2, p_maes, width, yerr=p_stds, label="Pair Mode (Ours)",
                    color=_COLOR_PAIR, edgecolor="#222222", linewidth=1.1,
                    capsize=3.5, error_kw=dict(lw=1.1, capthick=1.1))

    # Significance brackets
    sig_labels = ["***", "**", "***", "ns"]
    for i in range(len(x)):
        x1 = x[i] - width/2
        x2 = x[i] + width/2
        top_bar = max(s_maes[i] + s_stds[i], p_maes[i] + p_stds[i])
        y_bracket = top_bar + 0.006
        h_bracket = 0.003
        is_stars = sig_labels[i] != "ns"
        text_color = "#111111" if is_stars else "#555555"
        fsize = 12.0 if is_stars else 10.0
        draw_significance_bracket(ax, x1, x2, y_bracket, h_bracket, sig_labels[i],
                                  color="#333333", fontsize=fsize, is_stars=is_stars)

    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in _BACKBONES], fontsize=11.0, fontweight="bold", color="#111111")
    ax.set_ylabel("Scalar $y_{\mathrm{test}}$ MAE ($\log P_{\mathrm{app}}$)", fontsize=12.0, fontweight="bold", labelpad=8)
    ax.set_title("Cross-Backbone Scalar $y_{\mathrm{test}}$ Benchmark", fontsize=13.0, fontweight="bold", pad=12)
    ax.set_ylim(0.18, 0.36)

    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.2)

    ax.tick_params(direction="out", length=4.0, width=1.1, color="#333333")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)

    # Legend top left
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.8, loc="upper left")

def render_panel_b(ax: plt.Axes) -> None:
    """Panel B: Error vs. Predicted Epistemic Uncertainty (sigma)."""
    uq_data = compute_error_vs_uncertainty()

    markers = {
        "Chemprop (D-MPNN)": "o",
        "GIN-VN":            "^",
        "GraphGPS":          "s",
        "AttentiveFP":       "D"
    }

    for name in ["Chemprop (D-MPNN)", "GIN-VN", "GraphGPS", "AttentiveFP"]:
        sig_means, err_means, err_sems = uq_data[name]
        color = _BACKBONE_COLORS[name]
        marker = markers[name]

        ax.plot(sig_means, err_means, color=color, lw=2.2, marker=marker, markersize=6.0,
                label=name if name != "Chemprop (D-MPNN)" else "Chemprop")
        ax.fill_between(sig_means, err_means - err_sems, err_means + err_sems, color=color, alpha=0.15)

    ax.set_xlabel("Predicted Epistemic Uncertainty $\sigma$ ($\log P_{\mathrm{app}}$)", fontsize=12.0, fontweight="bold", labelpad=8)
    ax.set_ylabel("Observed Test MAE ($\log P_{\mathrm{app}}$)", fontsize=12.0, fontweight="bold", labelpad=8)
    ax.set_title("Observed Error vs. Epistemic Uncertainty", fontsize=13.0, fontweight="bold", pad=12)
    ax.set_xlim(0.13, 0.60)
    ax.set_ylim(0.07, 0.24)

    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.2)

    ax.tick_params(direction="out", length=4.0, width=1.1, color="#333333")
    ax.grid(True, linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.6, loc="lower right")

def render_panel_c(ax: plt.Axes, consensus: pd.DataFrame) -> None:
    """Panel C: Parity Scatter & Calibration Slopes on Chemprop with two separate legends."""
    y_true = consensus["true_logp"].values
    y_single = consensus["single_logp"].values
    y_pair = consensus["pair_logp"].values

    np.random.seed(42)
    idx = np.random.choice(len(y_true), size=min(1200, len(y_true)), replace=False)

    sc_s = ax.scatter(y_true[idx], y_single[idx], color=_COLOR_SINGLE, alpha=0.25, s=18, edgecolors="none", label="Single Mode")
    sc_p = ax.scatter(y_true[idx], y_pair[idx], color=_COLOR_PAIR, alpha=0.35, s=18, edgecolors="none", label="Pair Mode (Ours)")

    # Per-split slopes to compute 10-fold cross-validation mean +/- SD
    slopes_s, slopes_p = [], []
    for s in consensus["split"].unique():
        sub = consensus[consensus["split"] == s]
        rs = stats.linregress(sub["true_logp"], sub["single_logp"])
        rp = stats.linregress(sub["true_logp"], sub["pair_logp"])
        slopes_s.append(rs.slope)
        slopes_p.append(rp.slope)

    mean_s, std_s = np.mean(slopes_s), np.std(slopes_s)
    mean_p, std_p = np.mean(slopes_p), np.std(slopes_p)

    # Global linear fits for lines and R^2
    slope_s, intercept_s, r_s, _, _ = stats.linregress(y_true, y_single)
    slope_p, intercept_p, r_p, _, _ = stats.linregress(y_true, y_pair)

    x_line = np.linspace(-7.8, -4.2, 100)
    line_ideal, = ax.plot(x_line, x_line, color=_COLOR_IDEAL, linestyle="--", lw=1.8, label="Ideal Dynamic Range ($\\beta=1.00$)", zorder=4)
    line_s, = ax.plot(x_line, slope_s * x_line + intercept_s, color="#444444", lw=2.4,
                      label=f"Single Mode ($\\beta={mean_s:.2f} \\pm {std_s:.2f}$)", zorder=5)
    line_p, = ax.plot(x_line, slope_p * x_line + intercept_p, color=_COLOR_PAIR, lw=2.6,
                      label=f"Pair Mode ($\\beta={mean_p:.2f} \\pm {std_p:.2f}$)", zorder=6)

    ax.set_xlim(-7.8, -4.2)
    ax.set_ylim(-7.8, -4.2)
    ax.set_xlabel("Experimental $\log P_{\mathrm{app}}$ ($\mathrm{cm/s}$)", fontsize=12.0, fontweight="bold", labelpad=8)
    ax.set_ylabel("Predicted $\log P_{\mathrm{app}}$ ($\mathrm{cm/s}$)", fontsize=12.0, fontweight="bold", labelpad=8)
    ax.set_title("Dynamic Range Preservation", fontsize=13.0, fontweight="bold", pad=12)

    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.2)

    ax.tick_params(direction="out", length=4.0, width=1.1, color="#333333")
    ax.grid(True, linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)

    # Box 1 (Top Left): Calibration slope fits
    leg_lines = ax.legend(handles=[line_ideal, line_s, line_p], loc="upper left",
                          frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.2)
    ax.add_artist(leg_lines)

    # Box 2 (Bottom Right): Scatter prediction points
    ax.legend(handles=[sc_s, sc_p], loc="lower right",
              frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.2)

def build_figure(out_path: pathlib.Path, dpi: int = 300) -> None:
    data = load_metrics()
    consensus = load_chemprop_consensus()

    fig, axes = plt.subplots(1, 3, figsize=(20.5, 5.2), dpi=dpi)
    fig.subplots_adjust(wspace=0.23)

    panel_labels = ["a", "b", "c"]

    render_panel_a(axes[0], data)
    axes[0].text(-0.12, 1.05, "a", transform=axes[0].transAxes, fontsize=22, fontweight="bold", va="top", ha="right")

    render_panel_b(axes[1])
    axes[1].text(-0.12, 1.05, "b", transform=axes[1].transAxes, fontsize=22, fontweight="bold", va="top", ha="right")

    render_panel_c(axes[2], consensus)
    axes[2].text(-0.12, 1.05, "c", transform=axes[2].transAxes, fontsize=22, fontweight="bold", va="top", ha="right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated Figure 5 -> {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(_FIGS_DIR / "fig5.png"), help="Output path")
    parser.add_argument("--dpi", type=int, default=300, help="DPI")
    args = parser.parse_args()
    build_figure(pathlib.Path(args.out), dpi=args.dpi)
