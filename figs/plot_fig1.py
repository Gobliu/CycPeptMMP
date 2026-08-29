"""figs/plot_fig1.py — Master Script for Figure 1 (Panels A & B).

Generates Nature Machine Intelligence publication-grade Figure 1:
- Panel A: 4-Axis Macrocyclic Mutation Schematic (Original balanced layout)
- Panel B: Permeability Shift Magnitude Distributions (Full 4-sided frame)

Saves:
- figs/fig1.png (300 DPI composite figure)
- figs/fig1a.png
- figs/fig1b.png
"""

import argparse
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_FIGS_DIR = _REPO_ROOT / "figs"
_DATA_DIR = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

_PALETTE = {
    "N-methylation": "#D55E00",   # Vermillion
    "D/L flip":      "#0072B2",   # Blue
    "Sidechain swap": "#009E73",  # Bluish Green
    "Peptoid swap":   "#E69F00",  # Orange
}

_AXIS_ORDER = ["N-methylation", "D/L flip", "Sidechain swap", "Peptoid swap"]
_AXIS_LABELS = ["$N$-methylation", "D/L flip", "Sidechain\nswap", "Peptoid\nswap"]

_RAW_TYPE_MAP = {
    "methyl": "N-methylation",
    "stereo": "D/L flip",
    "side_chain": "Sidechain swap",
    "family_swap": "Peptoid swap",
}

def make_transparent(img: Image.Image, threshold: int = 240) -> Image.Image:
    """Convert white background to transparent alpha."""
    rgba = img.convert("RGBA")
    data = np.array(rgba)
    r, g, b, a = data.T
    white_areas = (r > threshold) & (g > threshold) & (b > threshold)
    data[..., 3][white_areas.T] = 0
    return Image.fromarray(data)

def load_dist1_data(data_dir: pathlib.Path, unclamped: bool = True) -> pd.DataFrame:
    """Load single-step mutation pairs across 7 sources."""
    sources = ("kelly", "furukawa", "townsend", "naylor", "wang", "faris", "taechalertpaisarn")
    suffix = "_noclip_pair_graph.pkl" if unclamped else "_pair_graph.pkl"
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

def render_panel_a(ax: plt.Axes) -> None:
    """Render Panel A: 4-Axis Macrocyclic Mutation Schematic."""
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 76)
    ax.axis("off")

    parent_img = make_transparent(Image.open(_FIGS_DIR / "2315-black-B0.08-parent-CP.png"))
    top_left_img = make_transparent(Image.open(_FIGS_DIR / "2362-black-B0.08_no-methylation.png"))
    top_right_img = make_transparent(Image.open(_FIGS_DIR / "2311-black-B0.08_no-methylation.png"))
    bot_left_img = make_transparent(Image.open(_FIGS_DIR / "2328-black-B0.08_no-methylation.png"))
    bot_right_img = make_transparent(Image.open(_FIGS_DIR / "2315-black-B0.08-peptoid.png"))

    c_box = [37.0, 24.5, 26.0, 26.0]
    tl_box = [2.0, 48.5, 25.5, 25.5]
    tr_box = [72.0, 48.5, 25.5, 25.5]
    bl_box = [2.0, 0.0, 25.5, 26.5]
    br_box = [72.0, 1.5, 25.5, 24.0]

    ax.imshow(parent_img, extent=[c_box[0], c_box[0]+c_box[2], c_box[1], c_box[1]+c_box[3]], zorder=2)
    ax.imshow(top_left_img, extent=[tl_box[0], tl_box[0]+tl_box[2], tl_box[1], tl_box[1]+tl_box[3]], zorder=2)
    ax.imshow(top_right_img, extent=[tr_box[0], tr_box[0]+tr_box[2], tr_box[1], tr_box[1]+tr_box[3]], zorder=2)
    ax.imshow(bot_left_img, extent=[bl_box[0], bl_box[0]+bl_box[2], bl_box[1], bl_box[1]+bl_box[3]], zorder=2)
    ax.imshow(bot_right_img, extent=[br_box[0], br_box[0]+br_box[2], br_box[1], br_box[1]+br_box[3]], zorder=2)

    arrow_props = dict(
        arrowstyle="-|>,head_length=0.9,head_width=0.55",
        color="#0072B2",
        lw=2.8,
        shrinkA=0,
        shrinkB=0,
        mutation_scale=15
    )

    ax.annotate("", xy=(26.0, 54.0), xytext=(38.0, 45.0), arrowprops=arrow_props, zorder=5)
    ax.annotate("", xy=(74.0, 54.0), xytext=(62.0, 45.0), arrowprops=arrow_props, zorder=5)
    ax.annotate("", xy=(26.0, 21.0), xytext=(38.0, 30.0), arrowprops=arrow_props, zorder=5)
    ax.annotate("", xy=(74.0, 21.0), xytext=(62.0, 30.0), arrowprops=arrow_props, zorder=5)

    font_kwargs = dict(fontsize=13.5, fontweight="bold", color="#111111", rotation=0, zorder=6)
    ax.text(26.0, 44.0, "$N$-methylation", ha="center", va="center", **font_kwargs)
    ax.text(74.0, 44.0, "D/L flip", ha="center", va="center", **font_kwargs)
    ax.text(26.0, 31.0, "Sidechain swap", ha="center", va="center", **font_kwargs)
    ax.text(74.0, 31.0, "Peptoid swap", ha="center", va="center", **font_kwargs)

def render_panel_b(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Render compact Panel B with a clean full frame."""
    grouped_data = [df.loc[df["type"] == axis, "abs_delta_log"].values for axis in _AXIS_ORDER]
    positions = np.arange(len(_AXIS_ORDER))

    display_data = [np.clip(vals, 0.0, 2.60) for vals in grouped_data]
    violins = ax.violinplot(
        display_data,
        positions=positions,
        vert=True,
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
        vert=True,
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
    ax.set_ylim(-0.05, 2.85)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_yticklabels(["0.0", "0.5", "1.0", "1.5", "2.0", "2.5"], fontsize=12.0)
    ax.set_ylabel(r"Shift Magnitude $|\Delta \log P_{\mathrm{app}}|$", fontsize=13.5, fontweight="bold", labelpad=10)

    # Full 4-sided frame with crisp boundaries
    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.2)

    ax.tick_params(direction="out", length=4.5, width=1.1, color="#333333")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)

def build_master_fig1(out_path: pathlib.Path, dpi: int = 300, unclamped: bool = True) -> None:
    """Build composite Nature-grade Figure 1 with original balanced layout."""
    df = load_dist1_data(_DATA_DIR, unclamped=unclamped)

    fig = plt.figure(figsize=(18.0, 6.2), dpi=dpi)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.22)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Render Panel A
    render_panel_a(ax_a)
    ax_a.text(-0.02, 1.03, "a", transform=ax_a.transAxes, fontsize=24, fontweight="bold", va="top", ha="right")

    # Render Panel B
    render_panel_b(ax_b, df)
    ax_b.text(-0.14, 1.03, "b", transform=ax_b.transAxes, fontsize=24, fontweight="bold", va="top", ha="right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated Master Figure 1 -> {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(_FIGS_DIR / "fig1.png"), help="Output path for Fig 1")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI")
    parser.add_argument("--clamped", action="store_true", help="Use clamped data")
    args = parser.parse_args()
    build_master_fig1(pathlib.Path(args.out), dpi=args.dpi, unclamped=not args.clamped)
