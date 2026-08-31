"""figs/plot_fig4.py — Figure 4: Top-K Winner Candidate Retrieval Across 4 GNN Backbones.

Generates clean Figure 4 showing lead-optimization retrieval success rates:
- 4 Subpanels (Chemprop, GIN-VN, GraphGPS, AttentiveFP) showing Top-K retrieval curves (K=1..5)
  with Single Mode vs Pair Mode (Ours) and 10-split standard deviation shaded bands (uncluttered).

Saves:
- figs/fig4.png (300 DPI high-resolution composite)
"""

import argparse
import pathlib
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

_BACKBONES = [
    ("Chemprop (D-MPNN)", "Chemprop (D-MPNN)"),
    ("GIN-VN", "GIN-VN"),
    ("GraphGPS", "GraphGPS"),
    ("AttentiveFP", "AttentiveFP")
]

def load_metrics():
    with open(_REPO_ROOT / "experiments" / "4_backbones_metrics.pkl", "rb") as f:
        data = pickle.load(f)
    return data

def build_figure(out_path: pathlib.Path, dpi: int = 300) -> None:
    data = load_metrics()

    fig, axes = plt.subplots(1, 4, figsize=(20.0, 4.8), dpi=dpi, sharey=True)
    fig.subplots_adjust(wspace=0.14)

    k_vals = np.array([1, 2, 3, 4, 5])
    panel_labels = ["a", "b", "c", "d"]

    for idx, (backbone_key, display_name) in enumerate(_BACKBONES):
        ax = axes[idx]
        topk_data = data[backbone_key]["topk"]

        s_means = np.array([topk_data[k][0][0] for k in k_vals])
        s_stds  = np.array([topk_data[k][0][1] for k in k_vals])
        p_means = np.array([topk_data[k][1][0] for k in k_vals])
        p_stds  = np.array([topk_data[k][1][1] for k in k_vals])

        # Shaded error bands
        ax.fill_between(k_vals, s_means - s_stds, s_means + s_stds, color=_COLOR_SINGLE, alpha=0.20)
        ax.fill_between(k_vals, p_means - p_stds, p_means + p_stds, color=_COLOR_PAIR, alpha=0.22)

        # Plot curves
        ax.plot(k_vals, s_means, color="#444444", marker="o", markersize=6.5, lw=2.2, label="Single Mode")
        ax.plot(k_vals, p_means, color=_COLOR_PAIR, marker="s", markersize=6.5, lw=2.4, label="Pair Mode (Ours)")

        ax.set_title(display_name, fontsize=13.0, fontweight="bold", pad=12)
        ax.set_xlabel("Top-$K$ Budget Selected", fontsize=12.0, fontweight="bold", labelpad=8)
        ax.set_xticks(k_vals)
        ax.set_xticklabels([f"Top-{k}" for k in k_vals], fontsize=10.5, fontweight="bold")
        ax.set_xlim(0.7, 5.3)
        ax.set_ylim(15, 90)

        for spine in ["top", "bottom", "left", "right"]:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color("#333333")
            ax.spines[spine].set_linewidth(1.2)

        ax.tick_params(direction="out", length=4.0, width=1.1, color="#333333")
        ax.grid(True, linestyle=":", alpha=0.5, color="#888888")
        ax.set_axisbelow(True)

        # Panel letter
        ax.text(-0.08 if idx == 0 else -0.04, 1.06, panel_labels[idx],
                transform=ax.transAxes, fontsize=20, fontweight="bold", va="top", ha="right")

        if idx == 0:
            ax.set_ylabel("Lead Winner Hit Rate (%)", fontsize=12.5, fontweight="bold", labelpad=8)
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated Clean Figure 4 -> {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(_FIGS_DIR / "fig4.png"), help="Output path")
    parser.add_argument("--dpi", type=int, default=300, help="DPI")
    args = parser.parse_args()
    build_figure(pathlib.Path(args.out), dpi=args.dpi)
