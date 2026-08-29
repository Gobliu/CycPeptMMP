"""figs/plot_fig3.py — Master Script for Figure 3 (Multi-Backbone Benchmark & Multi-Subset Error Reduction).

Generates Nature Machine Intelligence publication-grade Figure 3:
- Panel A: 4-Backbone 10-Split Cross-Validation Benchmark (Single vs. Pair across R2, R3, y_test)
- Panel B: Multi-Subset Relational Advantage (ΔMAE = MAE_Single - MAE_Pair across literature series)

Saves:
- figs/fig3.png (300 DPI composite figure)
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
_METRICS_PATH = _REPO_ROOT / "experiments" / "4_backbones_metrics.pkl"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# Backbones in standard order
_BACKBONES = ["Chemprop (D-MPNN)", "GIN-VN", "GraphGPS", "AttentiveFP"]
_BACKBONE_SHORT = ["Chemprop\n(D-MPNN)", "GIN-VN", "GraphGPS\n(Transformer)", "AttentiveFP"]

# Colorblind-safe color schemes
_COLOR_SINGLE = "#888888"   # Neutral Gray
_COLOR_PAIR   = "#0072B2"   # Nature Blue

_SUBSET_COLORS = {
    "taechalertpaisarn": "#D55E00",  # Vermillion (N=50)
    "wang":              "#E69F00",  # Orange (N=62)
    "faris":             "#009E73",  # Bluish Green (N=200)
}

_BACKBONE_MARKERS = {
    "Chemprop (D-MPNN)": "o",  # Circle
    "GIN-VN":            "s",  # Square
    "GraphGPS":          "D",  # Diamond
    "AttentiveFP":       "^",  # Triangle
}

def load_metrics(metrics_path: pathlib.Path) -> dict:
    with open(metrics_path, "rb") as f:
        return pickle.load(f)

def render_panel_a(ax: plt.Axes, data: dict, task_key: str = "r3", title: str = "De Novo Series Ranking ($R3$)") -> None:
    """Render grouped bar chart for a specific regime (e.g. R3 de novo ranking)."""
    s_means = [data[b][task_key]["s_mae"][0] for b in _BACKBONES]
    s_stds  = [data[b][task_key]["s_mae"][1] for b in _BACKBONES]
    p_means = [data[b][task_key]["p_mae"][0] for b in _BACKBONES]
    p_stds  = [data[b][task_key]["p_mae"][1] for b in _BACKBONES]

    x = np.arange(len(_BACKBONES))
    width = 0.36

    rects1 = ax.bar(x - width/2, s_means, width, yerr=s_stds, label="Single Mode",
                    color=_COLOR_SINGLE, edgecolor="#222222", linewidth=1.1,
                    capsize=4.0, error_kw=dict(lw=1.2, capthick=1.2))
    rects2 = ax.bar(x + width/2, p_means, width, yerr=p_stds, label="Pair Mode (Ours)",
                    color=_COLOR_PAIR, edgecolor="#222222", linewidth=1.1,
                    capsize=4.0, error_kw=dict(lw=1.2, capthick=1.2))

    ax.set_xticks(x)
    ax.set_xticklabels(_BACKBONE_SHORT, fontsize=11.5, fontweight="bold", color="#111111")
    ax.set_ylabel("MAE ($\Delta \log P_{\mathrm{app}}$)", fontsize=13.0, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=13.5, fontweight="bold", pad=12)
    ax.set_ylim(0.0, 0.22)
    ax.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20])
    ax.set_yticklabels(["0.00", "0.05", "0.10", "0.15", "0.20"], fontsize=11.5)

    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.2)

    ax.tick_params(direction="out", length=4.0, width=1.1, color="#333333")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=11.0, loc="upper left")

def render_panel_b(ax: plt.Axes, data: dict) -> None:
    """Render multi-subset relational error reduction scatter plot."""
    subsets = ["taechalertpaisarn", "wang", "faris"]
    subset_labels = ["Taechalertpaisarn\n($N=50$)", "Wang\n($N=62$)", "Faris\n($N=200$)"]

    x_positions = np.arange(len(subsets))
    ax.axhline(0.0, color="#777777", linestyle="--", linewidth=1.4, alpha=0.85, zorder=1)

    # Backbone offsets for clear scatter visibility
    offsets = {
        "Chemprop (D-MPNN)": -0.18,
        "GIN-VN":            -0.06,
        "GraphGPS":          +0.06,
        "AttentiveFP":       +0.18,
    }

    for i, s in enumerate(subsets):
        s_color = _SUBSET_COLORS[s]
        for b in _BACKBONES:
            s_mae, p_mae = data[b]["subsets"][s]
            delta_mae = s_mae - p_mae
            x_pos = x_positions[i] + offsets[b]
            marker = _BACKBONE_MARKERS[b]

            ax.scatter(
                x_pos, delta_mae,
                color=s_color,
                edgecolor="#222222",
                linewidth=1.3,
                marker=marker,
                s=110,
                zorder=4,
            )

    # Annotate gain band
    ax.axhspan(0.0, 0.15, color="#009E73", alpha=0.08, zorder=0)
    ax.text(2.35, 0.08, "Pair Mode Advantage\n($\Delta\mathrm{MAE} > 0$)",
            va="center", ha="right", fontsize=10.5, fontweight="bold", color="#0072B2",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F9FF", edgecolor="#0072B2", alpha=0.9))

    ax.set_xticks(x_positions)
    ax.set_xticklabels(subset_labels, fontsize=12.0, fontweight="bold", color="#111111")
    ax.set_ylabel("Error Reduction $\Delta\mathrm{MAE}$ ($\log P_{\mathrm{app}}$)", fontsize=13.0, fontweight="bold", labelpad=8)
    ax.set_title("Multi-Subset Low-Data Generalization", fontsize=13.5, fontweight="bold", pad=12)
    ax.set_ylim(-0.08, 0.16)
    ax.set_yticks([-0.05, 0.00, 0.05, 0.10, 0.15])
    ax.set_yticklabels(["$-0.05$", "$0.00$", "$+0.05$", "$+0.10$", "$+0.15$"], fontsize=11.5)

    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.2)

    ax.tick_params(direction="out", length=4.0, width=1.1, color="#333333")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)

    # Custom legend for backbone marker types
    legend_elements = [
        plt.Line2D([0], [0], marker=_BACKBONE_MARKERS[b], color="w", label=b.replace(" (D-MPNN)", "").replace(" (Transformer)", ""),
                   markerfacecolor="#555555", markeredgecolor="#222222", markersize=9)
        for b in _BACKBONES
    ]
    ax.legend(handles=legend_elements, frameon=True, facecolor="white", edgecolor="#cccccc",
              fontsize=10.0, loc="lower left", ncol=2)

def build_fig3(out_path: pathlib.Path, dpi: int = 300) -> None:
    data = load_metrics(_METRICS_PATH)

    fig = plt.figure(figsize=(17.0, 6.2), dpi=dpi)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.22)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Render Panel A (R3 De Novo Ranking Benchmark)
    render_panel_a(ax_a, data, task_key="r3", title="Cross-Backbone De Novo Series Ranking ($R3$)")
    ax_a.text(-0.12, 1.04, "a", transform=ax_a.transAxes, fontsize=24, fontweight="bold", va="top", ha="right")

    # Render Panel B (Multi-Subset Transfer Advantage)
    render_panel_b(ax_b, data)
    ax_b.text(-0.12, 1.04, "b", transform=ax_b.transAxes, fontsize=24, fontweight="bold", va="top", ha="right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated Figure 3 -> {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(_FIGS_DIR / "fig3.png"), help="Output path for Fig 3")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI")
    args = parser.parse_args()
    build_fig3(pathlib.Path(args.out), dpi=args.dpi)
