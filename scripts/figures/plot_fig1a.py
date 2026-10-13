"""figs/plot_fig1a.py — 4-Axis Macrocyclic Modification Schematic.

Generates standalone high-resolution Panel 1A schematic with original balanced layout.
"""

import argparse
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from PIL import Image
import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
_FIGS_DIR = _REPO_ROOT / "figs"

# Exact ink extent of the schematic in data coordinates, taken from the placement boxes
# below (left/bottom of `tl_box`/`bl_box`, right/top of `tr_box`/`tl_box`). The axes are
# limited to this box so no dead margin is baked into the panel. Kept in sync with
# `_PANEL_A_XLIM` / `_PANEL_A_YLIM` in figs/plot_fig1.py.
_PANEL_A_XLIM = (2.0, 97.5)
_PANEL_A_YLIM = (0.0, 74.0)

def make_transparent(img: Image.Image, threshold: int = 240) -> Image.Image:
    """Convert white background to transparent alpha."""
    rgba = img.convert("RGBA")
    data = np.array(rgba)
    r, g, b, a = data.T
    white_areas = (r > threshold) & (g > threshold) & (b > threshold)
    data[..., 3][white_areas.T] = 0
    return Image.fromarray(data)

def render_panel_a(ax: plt.Axes) -> None:
    """Render Panel A: 4-Axis Macrocyclic Modification Schematic."""
    ax.set_xlim(*_PANEL_A_XLIM)
    ax.set_ylim(*_PANEL_A_YLIM)
    ax.axis("off")

    parent_img = make_transparent(Image.open(_FIGS_DIR / "2315-black-B0.08-parent-CP.png"))
    top_left_img = make_transparent(Image.open(_FIGS_DIR / "2362-black-B0.08_no-methylation.png"))
    top_right_img = make_transparent(Image.open(_FIGS_DIR / "2311-black-B0.08_no-methylation.png"))
    bot_left_img = make_transparent(Image.open(_FIGS_DIR / "2328-black-B0.08_no-methylation.png"))
    bot_right_img = make_transparent(Image.open(_FIGS_DIR / "2315-black-B0.08-peptoid.png"))

    c_box = [37.0, 24.5, 26.0, 26.0]
    tl_box = [2.0, 48.5, 25.5, 25.5]
    tr_box = [72.0, 48.5, 25.5, 25.5]
    bl_box = [2.0, 1.5, 25.5, 26.5]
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
    ax.text(74.0, 31.0, "Mainchain swap", ha="center", va="center", **font_kwargs)

    purple = "#7B1FA2"
    dashes = (0, (3, 2.5))
    lw = 2.2

    # Top-left: N-methylation (methylated backbone nitrogen)
    ax.add_patch(Ellipse((7.1, 63.9), width=4.8, height=3.8, angle=35,
                         edgecolor=purple, linestyle=dashes, linewidth=lw, fill=False, zorder=7))
    # Top-right: D/L stereochemical flip (inverted alpha carbon)
    ax.add_patch(Ellipse((86.8, 69.3), width=4.5, height=3.8, angle=-10,
                         edgecolor=purple, linestyle=dashes, linewidth=lw, fill=False, zorder=7))
    # Bottom-left: Sidechain swap (tyrosine -OH addition)
    ax.add_patch(Ellipse((21.0, 2.9), width=4.2, height=4.2, angle=0,
                         edgecolor=purple, linestyle=dashes, linewidth=lw, fill=False, zorder=7))
    # Bottom-right: Mainchain swap (exocyclic peptoid sidechain)
    ax.add_patch(Ellipse((74.6, 16.8), width=7.2, height=5.5, angle=25,
                         edgecolor=purple, linestyle=dashes, linewidth=lw, fill=False, zorder=7))

def build_fig1a(out_path: pathlib.Path, dpi: int = 300) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=dpi)
    render_panel_a(ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print(f"Generated Figure 1A -> {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(_FIGS_DIR / "fig1a.png"), help="Output path for Fig 1A")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI")
    args = parser.parse_args()
    build_fig1a(pathlib.Path(args.out), dpi=args.dpi)
