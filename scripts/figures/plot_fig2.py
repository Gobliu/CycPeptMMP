"""figs/plot_fig2.py — Figure 2: single-peptide baseline vs antisymmetric pair model.

Panel a: the baseline regressor. One peptide goes through the backbone to a feature
vector, and an MLP maps that feature to log P.

Panel b: the pair model. Peptides A and B pass through the same backbone to features
f_A and f_B. The two features are cross-fed into two concatenations built in swapped
order, each stacking [first, second, difference, elementwise product], and a shared MLP
maps each to a signed shift. Antisymmetrising the two readings gives the prediction:

    D_AB = 1/2 * (D~_AB - D~_BA)

so the model cannot express a preferred ordering of the pair.

Feature vectors are drawn as vertical columns of cells, so a concatenation is literally
four blocks stacked and its height is four times a single feature's.

Authored at final published size per figs/nature_style.py, saved as vector PDF.

Saves:
- figs/fig2_architecture.pdf (vector, for submission)
- figs/fig2_architecture.png (raster companion)
"""

import argparse
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyArrowPatch, Rectangle

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
from src.plotting import nature_style as ns  # noqa: E402

_FIGS_DIR = _REPO_ROOT / "figs"

_WIDTH_MM = ns.TWO_COLUMN_WIDTH_MM
_HEIGHT_MM = 99.0

# Point sizes at final published size. The target is Journal of Cheminformatics, which
# sets no cap, so these are sized to read at 180 mm rather than to Nature's 5-7 pt band.
# The two longest strings are stepped down only as far as needed to fit the column.
_FONT_PT = {
    "panel_letter": 10.0,
    "io_label": 9.0,
    "box_label": 9.0,
    "feature_label": 9.0,
    "composition": 8.5,
    "output_label": 9.0,
    "equation": 9.0,
    "annotation": 8.0,
}

_LINE_PT = {"box": 0.6, "arrow": 0.7, "merge": 0.6, "cell": 0.25, "tie": 0.5}

# A feature vector is a column of _FEATURE_CELLS cells. Cell height is fixed, so column
# height reads as dimensionality and a 4-block concatenation is exactly 4x as tall.
_CELL_MM = 1.8
_FEATURE_CELLS = 4
_FEATURE_H = _CELL_MM * _FEATURE_CELLS
_CONCAT_H = 4.0 * _FEATURE_H
_VEC_W = 8.0

_INK = "#111111"
_BOX_FILL = "#F2F2F2"
_BOX_EDGE = "#444444"

# Colour follows CONTENT, not slot: f_A is always blue and f_B always orange, in the
# feature columns and inside both concatenations. That is what makes the swapped order
# legible -- the top two blocks trade colour between the two rows.
_FEATURE_COLOR = {"A": ns.PALETTE["blue"], "B": ns.PALETTE["orange"]}
# The two derived blocks behave differently under the swap, and colour says which:
#   f_A - f_B  and  f_B - f_A  are negatives of each other -> distinct colours
#   f_A (*) f_B and f_B (*) f_A are identical (Hadamard commutes) -> one colour
# So every block that changes when A and B trade places changes colour, and the one
# block that is invariant to the swap keeps its own.
_DIFF_COLOR_AB = ns.PALETTE["green"]
_DIFF_COLOR_BA = ns.PALETTE["purple"]
_PROD_COLOR = ns.PALETTE["vermillion"]


def draw_box(ax, x0: float, x1: float, y: float, height: float, label: str) -> None:
    """Draw a labelled process box centred vertically on y."""
    ax.add_patch(Rectangle(
        (x0, y - height / 2.0), x1 - x0, height,
        facecolor=_BOX_FILL, edgecolor=_BOX_EDGE, linewidth=_LINE_PT["box"], zorder=3,
    ))
    ax.text((x0 + x1) / 2.0, y, label, ha="center", va="center",
            fontsize=_FONT_PT["box_label"], color=_INK, zorder=4)


def draw_vector_block(ax, x_centre: float, y_bottom: float, height: float, color: str) -> None:
    """Draw one vector block as a vertical column of _CELL_MM cells."""
    x0 = x_centre - _VEC_W / 2.0
    ax.add_patch(Rectangle((x0, y_bottom), _VEC_W, height,
                           facecolor=color, edgecolor="none", alpha=0.45, zorder=3))
    for i in range(1, int(round(height / _CELL_MM))):
        cy = y_bottom + i * _CELL_MM
        ax.plot([x0, x0 + _VEC_W], [cy, cy], color=color,
                linewidth=_LINE_PT["cell"], alpha=0.9, zorder=4)
    ax.add_patch(Rectangle((x0, y_bottom), _VEC_W, height,
                           facecolor="none", edgecolor=color, linewidth=_LINE_PT["box"], zorder=5))


def draw_concat_column(ax, x_centre: float, y_centre: float, colors: tuple) -> None:
    """Draw a concatenation as four feature-sized blocks stacked top to bottom."""
    top = y_centre + _CONCAT_H / 2.0
    for i, color in enumerate(colors):
        draw_vector_block(ax, x_centre, top - (i + 1) * _FEATURE_H, _FEATURE_H, color)


def draw_weight_tie(ax, x: float, y_top: float, y_bottom: float, label: str) -> None:
    """Mark two boxes as one parameter set with a dashed tie -- the siamese convention.

    Drawn rather than collapsing the twins into a single box, because the two-row layout
    is what makes the A/B swap legible and is worth keeping.

    The tie alone carries the claim, so the boxes stay unsubscripted. Naming parameters
    (f_theta, g_phi) inside panel b would force panel a's baseline to either reuse those
    symbols -- asserting it shares weights with the pair model, which it does not -- or
    carry a second set of symbols for no gain.
    """
    ax.plot([x, x], [y_bottom, y_top], color=_BOX_EDGE, linewidth=_LINE_PT["tie"],
            linestyle=(0, (2.2, 1.8)), zorder=2)
    ax.text(x, (y_top + y_bottom) / 2.0, label, ha="center", va="center",
            fontsize=_FONT_PT["annotation"], color=_BOX_EDGE, zorder=3,
            bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="none"))


def draw_arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str) -> None:
    """Draw a plain directed arrow between two points."""
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=5.0,
        linewidth=_LINE_PT["arrow"], color=color, shrinkA=0.0, shrinkB=0.0, zorder=6,
    ))


def render_panel_a(ax, y: float) -> None:
    """Panel a: single peptide -> backbone -> feature -> MLP -> log P."""
    box_h = 11.0
    vec_x = 90.0

    ax.text(13.0, y, "Peptide", ha="center", va="center", fontsize=_FONT_PT["io_label"], color=_INK)
    draw_arrow(ax, 23.0, y, 28.0, y, _INK)
    draw_box(ax, 28.0, 64.0, y, box_h, "Backbone")
    draw_arrow(ax, 64.0, y, vec_x - _VEC_W / 2.0, y, _INK)

    draw_vector_block(ax, vec_x, y - _FEATURE_H / 2.0, _FEATURE_H, ns.PALETTE["blue"])
    ax.text(vec_x, y + _FEATURE_H / 2.0 + 1.4, r"feature $\mathbf{h}$", ha="center", va="bottom",
            fontsize=_FONT_PT["feature_label"], color=_INK)

    draw_arrow(ax, vec_x + _VEC_W / 2.0, y, 112.0, y, _INK)
    draw_box(ax, 112.0, 148.0, y, box_h, "MLP")
    draw_arrow(ax, 148.0, y, 158.0, y, _INK)
    ax.text(160.0, y, r"$\hat{y}$", ha="left", va="center", fontsize=_FONT_PT["io_label"], color=_INK)


def render_panel_b(ax, y_a: float, y_b: float) -> None:
    """Panel b: cross-fed pair with an antisymmetrised readout."""
    box_h = 11.0
    feat_x, cat_x = 60.0, 96.0
    mlp_x0, mlp_x1 = 110.0, 132.0

    rows = (
        (y_a, "Peptide $i$", r"$\mathbf{h}_i$", _FEATURE_COLOR["A"],
         (_FEATURE_COLOR["A"], _FEATURE_COLOR["B"], _DIFF_COLOR_AB, _PROD_COLOR),
         r"$\mathbf{h}_i\,|\,\mathbf{h}_j\,|\,\mathbf{h}_i - \mathbf{h}_j\,|\,\mathbf{h}_i \odot \mathbf{h}_j$", r"$\widetilde{\Delta}_{ij}$"),
        (y_b, "Peptide $j$", r"$\mathbf{h}_j$", _FEATURE_COLOR["B"],
         (_FEATURE_COLOR["B"], _FEATURE_COLOR["A"], _DIFF_COLOR_BA, _PROD_COLOR),
         r"$\mathbf{h}_j\,|\,\mathbf{h}_i\,|\,\mathbf{h}_j - \mathbf{h}_i\,|\,\mathbf{h}_j \odot \mathbf{h}_i$", r"$\widetilde{\Delta}_{ji}$"),
    )

    for y, peptide, feat_label, color, block_colors, composition, out_label in rows:
        ax.text(10.0, y, peptide, ha="center", va="center", fontsize=_FONT_PT["io_label"], color=_INK)
        draw_arrow(ax, 22.0, y, 26.0, y, _INK)
        draw_box(ax, 26.0, 48.0, y, box_h, "Backbone")
        draw_arrow(ax, 48.0, y, feat_x - _VEC_W / 2.0, y, _INK)

        draw_vector_block(ax, feat_x, y - _FEATURE_H / 2.0, _FEATURE_H, color)
        ax.text(feat_x, y + _FEATURE_H / 2.0 + 1.2, feat_label, ha="center", va="bottom",
                fontsize=_FONT_PT["feature_label"], color=_INK)

        draw_concat_column(ax, cat_x, y, block_colors)
        ax.text(cat_x, y + _CONCAT_H / 2.0 + 1.2, composition, ha="center", va="bottom",
                fontsize=_FONT_PT["composition"], color=_INK)

        draw_arrow(ax, cat_x + _VEC_W / 2.0, y, mlp_x0, y, _INK)
        draw_box(ax, mlp_x0, mlp_x1, y, box_h, "MLP")
        draw_arrow(ax, mlp_x1, y, mlp_x1 + 3.0, y, _INK)
        ax.text(mlp_x1 + 4.0, y, out_label, ha="left", va="center",
                fontsize=_FONT_PT["output_label"], color=_INK)

    # The same backbone and the same head are applied to both orderings: without that,
    # antisymmetrising the two readings would be meaningless.
    tie_top, tie_bottom = y_a - box_h / 2.0, y_b + box_h / 2.0
    draw_weight_tie(ax, 37.0, tie_top, tie_bottom, "shared weights")
    draw_weight_tie(ax, (mlp_x0 + mlp_x1) / 2.0, tie_top, tie_bottom, "shared weights")

    # Cross-feed: each feature enters both concatenations, so the swapped-order pair is
    # built from the same two encodings.
    for y_src, color in ((y_a, _FEATURE_COLOR["A"]), (y_b, _FEATURE_COLOR["B"])):
        for y_dst in (y_a, y_b):
            draw_arrow(ax, feat_x + _VEC_W / 2.0 + 1.0, y_src, cat_x - _VEC_W / 2.0 - 1.0, y_dst, color)

    # Antisymmetric combination of the two readings.
    y_mid = (y_a + y_b) / 2.0
    # Arms start just past the output labels (which end at ~140 mm), not off the bus, so
    # the bracket visibly gathers the two readings instead of floating clear of them.
    bus_x = 152.0
    for y in (y_a, y_b):
        ax.plot([142.0, bus_x], [y, y], color=_INK, linewidth=_LINE_PT["merge"], zorder=5)
    ax.plot([bus_x, bus_x], [y_b, y_a], color=_INK, linewidth=_LINE_PT["merge"], zorder=5)
    draw_arrow(ax, bus_x, y_mid, bus_x + 3.0, y_mid, _INK)
    ax.text(157.0, y_mid, r"$\Delta \hat{y}_{ij} = \frac{1}{2}(\widetilde{\Delta}_{ij} - \widetilde{\Delta}_{ji})$",
            ha="left", va="center", fontsize=_FONT_PT["equation"], color=_INK)


def build_fig2(out_path: pathlib.Path, font_family: str, bitmap_dpi: int, companion_png_dpi: int) -> None:
    """Build Figure 2 at final published size and save it as vector PDF plus a PNG companion."""
    ns.check_font_sizes(_FONT_PT, min_pt=8.0, max_pt=10.0)
    resolved = ns.apply_style(font_family)

    fig, ax = ns.new_figure(_WIDTH_MM, _HEIGHT_MM)

    letter = dict(fontsize=_FONT_PT["panel_letter"], fontweight="bold", color=_INK, va="top", ha="left")
    ax.text(2.0, 97.0, "a", **letter)
    render_panel_a(ax, y=88.0)

    ax.text(2.0, 79.0, "b", **letter)
    render_panel_b(ax, y_a=57.0, y_b=17.0)

    print(f"Font family: {resolved} (regular/bold/italic faces verified distinct)")
    print(f"Text sizes (pt at final size): {_FONT_PT}")
    ns.save_exact(fig, out_path, _WIDTH_MM, _HEIGHT_MM, bitmap_dpi, companion_png_dpi)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(_FIGS_DIR / "fig2_architecture.pdf"), help="Output path for Fig 2 (PDF)")
    parser.add_argument("--font-family", type=str, default="auto", help="Font family, or 'auto' to pick an installed one")
    parser.add_argument("--bitmap-dpi", type=int, default=500, help="DPI for any embedded bitmap (this figure is pure vector)")
    parser.add_argument("--companion-png-dpi", type=int, default=600, help="DPI of the PNG companion")
    args = parser.parse_args()
    build_fig2(pathlib.Path(args.out), font_family=args.font_family,
               bitmap_dpi=args.bitmap_dpi, companion_png_dpi=args.companion_png_dpi)
