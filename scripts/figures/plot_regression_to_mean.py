"""figs/plot_regression_to_mean.py — Demonstration of Pair Mode Mitigating Regression-to-the-Mean.

Generates a clean 2-panel figure:
- Panel A: Cross-Backbone Dynamic Range Calibration Slope β Restoration (10-split CV for 4 GNNs) with 2-line top legend
- Panel B: Parity Scatter & Calibration Slopes (Chemprop: Predicted vs True)

Saves:
- figs/fig_regression_to_mean.png (300 DPI high-resolution composite)
"""

import argparse
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import scipy.stats as stats

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
_FIGS_DIR = _REPO_ROOT / "figs"
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import SPLIT_CSV                                   # noqa: E402
from src.metrics import load_pair_predictions, reconstruct_from_anchors  # noqa: E402
from scripts.figures.plot_fig5 import (                                # noqa: E402
    _BACKBONES as _FIG5_BACKBONES,
    _N_SPLITS,
    _run_dir,
    load_chemprop_consensus,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# Colors
_COLOR_SINGLE = "#888888"   # Neutral Slate Gray
_COLOR_PAIR   = "#0072B2"   # Nature Blue
_COLOR_IDEAL  = "#222222"   # Dark Charcoal

# Backbone order, labels and the reconstruction itself all come from plot_fig5, so
# this figure and Figure 5 cannot drift apart or disagree about the same peptides.
_BACKBONES = [name for name, _, _, _ in _FIG5_BACKBONES]
_BACKBONE_SHORT = [short for _, short, _, _ in _FIG5_BACKBONES]


def compute_10split_slopes():
    """Calibration slope of predicted on true, per backbone, over the 10 splits.

    The slope is the dynamic-range statistic: 1.0 means the model spans the true
    range, below 1.0 means it shrinks towards the mean. Both modes are fitted on
    the same in-range test peptides of each split, reconstructed by
    ``reconstruct_from_anchors`` so that every anchor counts and no training
    peptide is scored as a query.
    """
    peptides = pd.read_csv(SPLIT_CSV)
    s_means, s_stds, p_means, p_stds = [], [], [], []

    for name, _, s_dir, p_dir in _FIG5_BACKBONES:
        s_slopes, p_slopes = [], []
        for split_i in range(_N_SPLITS):
            recon = reconstruct_from_anchors(
                load_pair_predictions(_run_dir(p_dir, split_i)),
                peptides, split_i, regime="R2_test",
            )
            single = pd.read_csv(_run_dir(s_dir, split_i) / "per_peptide_predictions.csv")
            s_pred = dict(zip(single["CycPeptMPDB_ID"].astype(int), single["pred"].astype(float)))

            true = recon["y_true"].to_numpy()
            s_slopes.append(stats.linregress(true, recon["pid"].map(s_pred).to_numpy()).slope)
            p_slopes.append(stats.linregress(true, recon["y_pred"].to_numpy()).slope)

        s_means.append(np.mean(s_slopes)); s_stds.append(np.std(s_slopes))
        p_means.append(np.mean(p_slopes)); p_stds.append(np.std(p_slopes))
        print(f"  {name:20s} slope single {np.mean(s_slopes):.3f}+-{np.std(s_slopes):.3f}  "
              f"pair {np.mean(p_slopes):.3f}+-{np.std(p_slopes):.3f}")

    return s_means, s_stds, p_means, p_stds

def render_panel_a_slopes(ax: plt.Axes) -> None:
    """Panel A (Left): Multi-Backbone Dynamic Range Calibration Slope β with 2-line top legend."""
    s_means, s_stds, p_means, p_stds = compute_10split_slopes()

    x = np.arange(len(_BACKBONES))
    width = 0.36

    ax.axhline(1.0, color=_COLOR_IDEAL, linestyle="--", lw=1.6)

    rects1 = ax.bar(x - width/2, s_means, width, yerr=s_stds,
                    color=_COLOR_SINGLE, edgecolor="#222222", linewidth=1.1,
                    capsize=3.5, error_kw=dict(lw=1.1, capthick=1.1))
    rects2 = ax.bar(x + width/2, p_means, width, yerr=p_stds,
                    color=_COLOR_PAIR, edgecolor="#222222", linewidth=1.1,
                    capsize=3.5, error_kw=dict(lw=1.1, capthick=1.1))

    # Annotate slope gain on each backbone
    for i in range(len(x)):
        gain = p_means[i] - s_means[i]
        ax.text(x[i] + width/2, p_means[i] + p_stds[i] + 0.015, f"+{gain:.2f}",
                ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=_COLOR_PAIR)

    # 2-line Legend: Line 1 = Ideal, Line 2 = Single & Pair
    h_ideal = plt.Line2D([0], [0], color=_COLOR_IDEAL, linestyle="--", lw=1.6, label=r"Ideal Dynamic Range ($\beta=1.00$)")
    h_blank = mpatches.Patch(color="none", label="")
    h_single = plt.Rectangle((0, 0), 1, 1, facecolor=_COLOR_SINGLE, edgecolor="#222222", label="Single Mode")
    h_pair = plt.Rectangle((0, 0), 1, 1, facecolor=_COLOR_PAIR, edgecolor="#222222", label="Pair Consensus (Ours)")

    # Column 1: [h_ideal, h_single], Column 2: [h_blank, h_pair] -> Row 1: Ideal, Row 2: Single | Pair
    ax.legend(handles=[h_ideal, h_single, h_blank, h_pair],
              loc="upper center", bbox_to_anchor=(0.50, 0.98),
              ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc",
              fontsize=10.2, columnspacing=2.0, handletextpad=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(_BACKBONE_SHORT, fontsize=11.5, fontweight="bold", color="#111111")
    ax.set_ylabel(r"Calibration Slope $\beta = \mathrm{d}\hat{y}/\mathrm{d}y$", fontsize=13.0, fontweight="bold", labelpad=8)
    ax.set_title("Cross-Backbone Slope $\\beta$ Restoration ($y_{\mathrm{test}}$)", fontsize=13.5, fontweight="bold", pad=12)
    # Limits span every bar, its error bar and the ideal line at 1.0, with room
    # for the legend. Hardcoded bounds clipped the lowest bar once the slopes were
    # recomputed on the right peptides.
    low = min(m - s for m, s in zip(s_means + p_means, s_stds + p_stds))
    ax.set_ylim(float(np.floor(low * 20) / 20) - 0.02, 1.22)
    ticks = np.round(np.arange(np.ceil(low * 10) / 10, 1.15, 0.10), 2)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:.2f}" for t in ticks], fontsize=11.0)

    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.2)

    ax.tick_params(direction="out", length=4.0, width=1.1, color="#333333")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)

def render_panel_b_scatter(ax: plt.Axes, consensus: pd.DataFrame) -> None:
    """Panel B (Right): Parity Scatter & Calibration Slopes on Chemprop (Clean)."""
    y_true = consensus["true_logp"].values
    y_single = consensus["single_logp"].values
    y_pair = consensus["pair_logp"].values

    np.random.seed(42)
    idx = np.random.choice(len(y_true), size=min(1200, len(y_true)), replace=False)

    ax.scatter(y_true[idx], y_single[idx], color=_COLOR_SINGLE, alpha=0.25, s=18, edgecolors="none", label="Single Mode Preds")
    ax.scatter(y_true[idx], y_pair[idx], color=_COLOR_PAIR, alpha=0.35, s=18, edgecolors="none", label="Pair Consensus Preds")

    # Linear fits
    slope_s, intercept_s, r_s, _, _ = stats.linregress(y_true, y_single)
    slope_p, intercept_p, r_p, _, _ = stats.linregress(y_true, y_pair)

    x_line = np.linspace(-7.8, -4.2, 100)
    ax.plot(x_line, x_line, color=_COLOR_IDEAL, linestyle="--", lw=1.8, label="Ideal Dynamic Range ($\\beta=1.00$)", zorder=4)
    ax.plot(x_line, slope_s * x_line + intercept_s, color="#444444", lw=2.4,
            label=f"Single Mode ($\\beta={slope_s:.2f}$, $R^2={r_s**2:.2f}$)", zorder=5)
    ax.plot(x_line, slope_p * x_line + intercept_p, color=_COLOR_PAIR, lw=2.6,
            label=f"Pair Consensus ($\\beta={slope_p:.2f}$, $R^2={r_p**2:.2f}$)", zorder=6)

    ax.set_xlim(-7.8, -4.2)
    ax.set_ylim(-7.8, -4.2)
    ax.set_xlabel("Experimental $\log P_{\mathrm{app}}$ ($\mathrm{cm/s}$)", fontsize=12.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Predicted $\log P_{\mathrm{app}}$ ($\mathrm{cm/s}$)", fontsize=12.5, fontweight="bold", labelpad=8)
    ax.set_title("Parity & Dynamic Range Calibration (Chemprop)", fontsize=13.5, fontweight="bold", pad=12)

    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.2)

    ax.tick_params(direction="out", length=4.0, width=1.1, color="#333333")
    ax.grid(True, linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.8, loc="upper left")

def build_figure(out_path: pathlib.Path, dpi: int = 300) -> None:
    consensus = load_chemprop_consensus()

    fig = plt.figure(figsize=(16.8, 6.2), dpi=dpi)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.02], wspace=0.22)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Render Panel A (4-Backbone Slopes first)
    render_panel_a_slopes(ax_a)
    ax_a.text(-0.12, 1.04, "a", transform=ax_a.transAxes, fontsize=24, fontweight="bold", va="top", ha="right")

    # Render Panel B (Parity Scatter second)
    render_panel_b_scatter(ax_b, consensus)
    ax_b.text(-0.12, 1.04, "b", transform=ax_b.transAxes, fontsize=24, fontweight="bold", va="top", ha="right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated 2-Panel Regression-to-the-Mean Figure -> {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(_FIGS_DIR / "fig_regression_to_mean.png"), help="Output path")
    parser.add_argument("--dpi", type=int, default=300, help="DPI")
    args = parser.parse_args()
    build_figure(pathlib.Path(args.out), dpi=args.dpi)
