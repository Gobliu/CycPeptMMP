"""figs/plot_fig4.py — Figure 4: Top-K Lead-Optimization Winner Retrieval Across 4 GNN Backbones.

Generates Nature/J.Cheminformatics-compliant Figure 4:
- 4 Subpanels (Chemprop D-MPNN, GIN-VN, GraphGPS Transformer, AttentiveFP)
- Compares:
  1. Pair Mode (Ours, Deep Nature Blue squares with ±SD shaded band)
  2. Single Mode (Slate Gray circles with ±SD shaded band)
  3. Random Chance Baseline (Dotted Black line with ±SD, ~16% at Top-3)
- Explicit Nature panel tags (a, b, c, d) and publication-grade typography.

Saves:
- figs/fig4.png (300 DPI)
- figs/fig4.pdf (Vector)
"""

import argparse
import pathlib
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
_FIGS_DIR = _REPO_ROOT / "figs"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 7.5,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
})

# Colors (Okabe-Ito / Nature Palette)
_COLOR_SINGLE = "#777777"   # Slate Gray
_COLOR_PAIR   = "#0072B2"   # Deep Nature Blue
_COLOR_CHANCE = "#222222"   # Charcoal Black for Chance

_BACKBONES = [
    ("Chemprop (D-MPNN)", "Chemprop (D-MPNN)"),
    ("GIN-VN", "GIN-VN"),
    ("GraphGPS", "GraphGPS"),
    ("AttentiveFP", "AttentiveFP")
]

# Exact empirical random chance baseline across 10 folds (K=1..5)
_RANDOM_CHANCE_MEANS = np.array([5.33, 10.67, 16.00, 21.34, 26.67])
_RANDOM_CHANCE_STDS  = np.array([0.21,  0.41,  0.62,  0.82,  1.03])

def load_metrics():
    with open(_REPO_ROOT / "experiments" / "4_backbones_metrics.pkl", "rb") as f:
        data = pickle.load(f)
    return data

def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path, dpi: int = 300) -> None:
    data = load_metrics()

    # Double-column width: 7.2 in (183 mm), height 2.5 in (64 mm)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), dpi=dpi, sharey=True)
    fig.subplots_adjust(wspace=0.18, left=0.075, right=0.985, top=0.84, bottom=0.18)

    k_vals = np.array([1, 2, 3, 4, 5])
    panel_labels = ["a", "b", "c", "d"]

    for idx, (backbone_key, display_name) in enumerate(_BACKBONES):
        ax = axes[idx]
        topk_data = data[backbone_key]["topk"]

        s_means = np.array([float(topk_data[k][0][0]) for k in k_vals])
        s_stds  = np.array([float(topk_data[k][0][1]) for k in k_vals])
        p_means = np.array([float(topk_data[k][1][0]) for k in k_vals])
        p_stds  = np.array([float(topk_data[k][1][1]) for k in k_vals])

        # Shaded error bands (±SD across 10 folds)
        ax.fill_between(k_vals, s_means - s_stds, s_means + s_stds, color=_COLOR_SINGLE, alpha=0.18, zorder=2)
        ax.fill_between(k_vals, p_means - p_stds, p_means + p_stds, color=_COLOR_PAIR, alpha=0.20, zorder=3)

        # Plot Curves
        # 1. Random Chance Baseline (Dotted Charcoal line)
        ax.plot(k_vals, _RANDOM_CHANCE_MEANS, color=_COLOR_CHANCE, linestyle=":", lw=1.2,
                marker="x", markersize=3.5, label="Random Chance", zorder=1)

        # 2. Single Mode (Gray circles)
        ax.plot(k_vals, s_means, color="#444444", marker="o", markersize=4.2, lw=1.4,
                label="Single Mode", zorder=4)

        # 3. Pair Mode (Ours, Blue squares)
        ax.plot(k_vals, p_means, color=_COLOR_PAIR, marker="s", markersize=4.2, lw=1.6,
                label="Pair Mode (Ours)", zorder=5)

        ax.set_title(display_name, fontsize=8.0, fontweight="bold", pad=7, color="#111111")
        ax.set_xlabel("Top-$K$ Budget Selected", fontsize=7.2, fontweight="bold", labelpad=4)
        ax.set_xticks(k_vals)
        ax.set_xticklabels([f"Top-{k}" for k in k_vals], fontsize=6.5, fontweight="bold")
        ax.set_xlim(0.7, 5.3)
        ax.set_ylim(0, 92)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=6.8)

        for spine in ["top", "bottom", "left", "right"]:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color("#333333")
            ax.spines[spine].set_linewidth(0.8)

        ax.tick_params(direction="out", length=3.0, width=0.8, color="#333333")
        ax.grid(True, linestyle=":", alpha=0.5, color="#888888", lw=0.5)
        ax.set_axisbelow(True)

        # Panel letter tag
        ax.text(-0.06, 1.14, panel_labels[idx],
                transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="right")

        # Add single legend in Panel a
        if idx == 0:
            ax.set_ylabel("Lead Winner Hit Rate (%)", fontsize=7.5, fontweight="bold", labelpad=5)
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc",
                      fontsize=5.6, handletextpad=0.3, borderpad=0.3)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated Figure 4 (with Random Chance Baseline) ->\n  PNG: {out_png}\n  PDF: {out_pdf}")

if __name__ == "__main__":
    out_dir = _REPO_ROOT / "figs"
    build_figure(
        out_png=out_dir / "fig4.png",
        out_pdf=out_dir / "fig4.pdf"
    )
