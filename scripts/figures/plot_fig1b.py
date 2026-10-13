"""figs/plot_fig1b.py — Empirical Permeability Shift Magnitude Distributions across the 4 Modification Types.

Generates compact Figure 1B with full 4-sided frame.
"""

import argparse
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
_FIGS_DIR = _REPO_ROOT / "figs"
_DATA_DIR = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")

_PALETTE = {
    "N-methylation": "#D55E00",   # Vermillion
    "D/L flip":      "#0072B2",   # Blue
    "Sidechain swap": "#009E73",  # Bluish Green
    "Mainchain swap": "#E69F00",  # Orange
}

_AXIS_ORDER = ["N-methylation", "D/L flip", "Sidechain swap", "Mainchain swap"]
_AXIS_LABELS = ["$N$-methylation", "D/L flip", "Sidechain\nswap", "Mainchain\nswap"]

_RAW_TYPE_MAP = {
    "methyl": "N-methylation",
    "stereo": "D/L flip",
    "side_chain": "Sidechain swap",
    "main_chain": "Mainchain swap",
}


def load_dist1_data(data_dir: pathlib.Path) -> pd.DataFrame:
    """Load single-step modification pairs across 7 sources."""
    sources = ("kelly", "furukawa", "townsend", "naylor", "wang", "faris", "taechalertpaisarn")
    suffix = "_pair_graph.pkl"
    frames = []
    for name in sources:
        pkl_path = data_dir / f"{name}{suffix}"
        if not pkl_path.exists():
            continue
        df = pd.read_pickle(pkl_path)
        d1 = df[df.dis == 1].copy()
        d1["raw_type"] = [e[0]["axes"][0] for e in d1.events]
        d1["type"] = d1["raw_type"].map(_RAW_TYPE_MAP)
        d1["source"] = name
        # unnormalize: normalized PAMPA [-1, 1] spans 4.0 log units ([-8, -4]), factor is 2.0
        d1["delta_log"] = d1["pampa_diff"] * 2.0
        d1["abs_delta_log"] = np.abs(d1["delta_log"])
        frames.append(d1)

    all_df = pd.concat(frames, ignore_index=True)
    return all_df.dropna(subset=["type", "abs_delta_log"])

def render_panel_b(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Render compact Panel B with a clean full frame."""
    grouped_data = [df.loc[df["type"] == axis, "abs_delta_log"].values for axis in _AXIS_ORDER]
    positions = np.arange(len(_AXIS_ORDER))

    display_data = [np.clip(vals, 0.0, 2.60) for vals in grouped_data]
    violins = ax.violinplot(
        display_data,
        positions=positions,
        widths=0.74,
        showextrema=False,
        showmedians=False
    )

    for body, axis in zip(violins["bodies"], _AXIS_ORDER):
        color = _PALETTE[axis]
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.35)
        body.set_linewidth(1.8)
        body.set_zorder(2)

    bp = ax.boxplot(
        grouped_data,
        positions=positions,
        widths=0.16,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="white", linewidth=2.4),
        whiskerprops=dict(color="#333333", linewidth=1.3),
        capprops=dict(color="#333333", linewidth=1.3),
        zorder=3
    )

    for box, axis in zip(bp["boxes"], _AXIS_ORDER):
        color = _PALETTE[axis]
        box.set_facecolor(color)
        box.set_edgecolor("#222222")
        box.set_linewidth(1.2)
        box.set_alpha(0.95)

    ax.set_xticks(positions)
    ax.set_xticklabels(_AXIS_LABELS, fontsize=12.5, fontweight="bold", color="#111111")
    for pos, vals in zip(positions, grouped_data):
        ax.text(pos, 2.78, f"n = {len(vals):,}", ha="center", va="top",
                fontsize=12.5, color="#444444",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.set_ylim(-0.05, 2.85)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_yticklabels(["0.0", "0.5", "1.0", "1.5", "2.0", "2.5"], fontsize=12.0)
    ax.set_ylabel(r"Shift Magnitude $|\Delta \log P_{\mathrm{app}}|$", fontsize=13.0, fontweight="bold", labelpad=8)

    # Full 4-sided frame
    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.2)

    ax.tick_params(direction="in", length=4.5, width=1.1, color="#333333")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)

def build_fig1b(out_path: pathlib.Path, dpi: int = 300) -> None:
    df = load_dist1_data(_DATA_DIR)
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=dpi)
    render_panel_b(ax, df)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated Figure 1B -> {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(_FIGS_DIR / "fig1b.png"), help="Output path for Fig 1B")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI")
    args = parser.parse_args()
    build_fig1b(pathlib.Path(args.out), dpi=args.dpi)
