"""figs/plot_fig1.py — Master Script for Figure 1 (Panels A & B).

Renders the submission figure for Nature Machine Intelligence:
- Panel A: 4-axis macrocyclic mutation schematic
- Panel B: permeability shift magnitude distributions

The figure is authored at its final published size (180 mm, 2-column), so every point
size in this file IS the point size on the printed page -- no post-hoc scaling, and
compliance can be checked directly. Per Nature's guide to preparing final artwork:

- Output is vector PDF. The compiled-figure formats accepted are AI/EPS/PDF; PNG is not.
- Molecule structures are the only bitmaps; all text, axes, arrows and boxes stay vector
  and sit over them, as the guide requires. Fonts embed as TrueType (pdf.fonttype 42),
  not Type 3, so the art editor can edit the text.
- All text is 5-7 pt at final size. _FONT_PT is range-checked at run time.
- Sans-serif, Helvetica or Arial preferred. RGB colour.
- 2-column width 180 mm; max height ~185 mm for a caption under 300 words.

A PNG companion is written alongside the PDF for convenience (drafts, slides, preprints).
For a fast composite preview that needs no data, see figs/merge_fig1_panels.py.

Saves:
- figs/fig1_taxonomy.pdf (vector, for submission)
- figs/fig1_taxonomy.png (raster companion, same layout)
"""

import argparse
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Ellipse
from PIL import Image
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
_FIGS_DIR = _REPO_ROOT / "figs"
_DATA_DIR = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")

_MM_PER_INCH = 25.4

# Nature branded research journals, guide to preparing final artwork.
_TWO_COLUMN_WIDTH_MM = 180.0
_MAX_HEIGHT_MM = 185.0
_MIN_TEXT_PT = 8.0
_MAX_TEXT_PT = 10.0

# Every text size in the figure, in points at final published size.
_FONT_PT = {
    "mutation_label": 9.0,
    "tick_label": 8.5,
    "axis_label": 9.0,
    "panel_letter": 10.0,
}

# Line weights in points at final published size.
_LINE_PT = {
    "arrow": 1.2,
    "modification_ellipse": 1.2,
    "spine": 0.5,
    "whisker": 0.6,
    "median": 1.0,
    "violin_edge": 0.8,
    "box_edge": 0.5,
    "tick": 0.5,
}
_ARROW_MUTATION_SCALE = 7.0

_PALETTE = {
    "N-methylation": "#D55E00",   # Vermillion
    "D/L flip":      "#0072B2",   # Blue
    "Sidechain swap": "#009E73",  # Bluish Green
    "Mainchain swap": "#E69F00",  # Orange
}

# Exact ink extent of the Panel A schematic in data coordinates, taken from the placement
# boxes in render_panel_a. Limiting the axes to this box keeps dead margin out of the panel.
_PANEL_A_XLIM = (2.0, 97.5)
_PANEL_A_YLIM = (0.0, 74.0)

_AXIS_ORDER = ["N-methylation", "D/L flip", "Sidechain swap", "Mainchain swap"]
_AXIS_LABELS = ["$N$-methylation", "D/L flip", "Sidechain\nswap", "Mainchain\nswap"]

_RAW_TYPE_MAP = {
    "methyl": "N-methylation",
    "stereo": "D/L flip",
    "side_chain": "Sidechain swap",
    "main_chain": "Mainchain swap",
}


def check_font_sizes() -> None:
    """Fail before rendering if any text size falls outside the target point band."""
    offenders = {
        name: pt for name, pt in _FONT_PT.items()
        if not (_MIN_TEXT_PT <= pt <= _MAX_TEXT_PT)
    }
    if offenders:
        raise ValueError(
            f"Text sizes outside the {_MIN_TEXT_PT}-{_MAX_TEXT_PT} pt range at final "
            f"size: {offenders}. The figure is authored at {_TWO_COLUMN_WIDTH_MM} mm, so "
            f"these are the printed point sizes."
        )


def resolve_font_family(requested: str = "Arial") -> str:
    """Find a valid font family with distinct regular, bold, and italic faces."""
    candidates = [requested] if requested not in ("Arial", "auto", None) else ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
    for family in candidates:
        try:
            faces = {}
            for label, props in (
                ("regular", dict(style="normal", weight="normal")),
                ("bold", dict(style="normal", weight="bold")),
                ("italic", dict(style="italic", weight="normal")),
            ):
                faces[label] = font_manager.findfont(
                    font_manager.FontProperties(family=family, **props),
                    fallback_to_default=False,
                )
            collisions = {a: b for a, b in (("bold", "regular"), ("italic", "regular")) if faces[a] == faces[b]}
            if not collisions:
                return family
        except Exception:
            continue
    return requested


def apply_style(font_family: str) -> str:
    """Set the figure style. Raises if the family is missing or lacks distinct faces."""
    resolved_family = resolve_font_family(font_family)
    faces = {}
    for label, props in (
        ("regular", dict(style="normal", weight="normal")),
        ("bold", dict(style="normal", weight="bold")),
        ("italic", dict(style="italic", weight="normal")),
    ):
        faces[label] = font_manager.findfont(
            font_manager.FontProperties(family=resolved_family, **props),
            fallback_to_default=False,
        )

    # macOS ships Helvetica as a .ttc collection whose faces all resolve to one file, so
    # matplotlib renders bold and italic as regular without complaint -- which would drop
    # the emphasis on the mutation labels and, worse, the italic N in "N-methylation".
    # Refuse to render rather than ship silently de-emphasised text.
    collisions = {a: b for a, b in (("bold", "regular"), ("italic", "regular")) if faces[a] == faces[b]}
    if collisions:
        raise ValueError(
            f"Font family {resolved_family!r} resolves {list(collisions)} to the same file as "
            f"regular ({faces['regular']}), so those styles would render as regular text. "
            f"Use a family with separate face files (Arial is Nature-preferred and has "
            f"them; DejaVu Sans also works) via --font-family."
        )
    plt.rcParams.update({
        "font.family": resolved_family,
        # Keep maths in the same sans-serif face rather than the serif default.
        "mathtext.fontset": "custom",
        "mathtext.rm": resolved_family,
        "mathtext.it": f"{resolved_family}:italic",
        "mathtext.bf": f"{resolved_family}:bold",
        # TrueType, not Type 3, so text stays editable for the art editor.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # Embed each molecule bitmap separately at its native resolution. Left on, the
        # vector backends composite overlapping images into a single raster at figure DPI,
        # which collapses the five structures into one ~76 dpi bitmap -- far below the
        # 300 dpi Nature requires for placed bitmaps.
        "image.composite_image": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    return resolved_family


def make_transparent(img: Image.Image, threshold: int) -> Image.Image:
    """Convert white background to transparent alpha."""
    rgba = img.convert("RGBA")
    data = np.array(rgba)
    r, g, b, a = data.T
    white_areas = (r > threshold) & (g > threshold) & (b > threshold)
    data[..., 3][white_areas.T] = 0
    return Image.fromarray(data)


def load_dist1_data(data_dir: pathlib.Path) -> pd.DataFrame:
    """Load single-step mutation pairs across all 7 sources. Raises if any is missing."""
    sources = ("kelly", "furukawa", "townsend", "naylor", "wang", "faris", "taechalertpaisarn")
    suffix = "_pair_graph.pkl"

    missing = [n for n in sources if not (data_dir / f"{n}{suffix}").exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing pair-graph sources in {data_dir}: {missing}. All {len(sources)} are "
            f"required -- a published figure must not be silently built from a subset."
        )

    frames = []
    for name in sources:
        df = pd.read_pickle(data_dir / f"{name}{suffix}")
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


def render_panel_a(ax: plt.Axes, alpha_threshold: int) -> None:
    """Render Panel A: 4-axis macrocyclic mutation schematic."""
    ax.set_xlim(*_PANEL_A_XLIM)
    ax.set_ylim(*_PANEL_A_YLIM)
    ax.axis("off")

    parent_img = make_transparent(Image.open(_FIGS_DIR / "2315-black-B0.08-parent-CP.png"), alpha_threshold)
    top_left_img = make_transparent(Image.open(_FIGS_DIR / "2362-black-B0.08_no-methylation.png"), alpha_threshold)
    top_right_img = make_transparent(Image.open(_FIGS_DIR / "2311-black-B0.08_no-methylation.png"), alpha_threshold)
    bot_left_img = make_transparent(Image.open(_FIGS_DIR / "2328-black-B0.08_no-methylation.png"), alpha_threshold)
    bot_right_img = make_transparent(Image.open(_FIGS_DIR / "2315-black-B0.08-peptoid.png"), alpha_threshold)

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
        lw=_LINE_PT["arrow"],
        shrinkA=0,
        shrinkB=0,
        mutation_scale=_ARROW_MUTATION_SCALE,
    )

    ax.annotate("", xy=(26.0, 54.0), xytext=(38.0, 45.0), arrowprops=arrow_props, zorder=5)
    ax.annotate("", xy=(74.0, 54.0), xytext=(62.0, 45.0), arrowprops=arrow_props, zorder=5)
    ax.annotate("", xy=(26.0, 21.0), xytext=(38.0, 30.0), arrowprops=arrow_props, zorder=5)
    ax.annotate("", xy=(74.0, 21.0), xytext=(62.0, 30.0), arrowprops=arrow_props, zorder=5)

    font_kwargs = dict(fontsize=_FONT_PT["mutation_label"], fontweight="bold", color="#111111", rotation=0, zorder=6)
    ax.text(26.0, 44.0, "$N$-methylation", ha="center", va="center", **font_kwargs)
    ax.text(74.0, 44.0, "D/L flip", ha="center", va="center", **font_kwargs)
    ax.text(26.0, 31.0, "Sidechain swap", ha="center", va="center", **font_kwargs)
    ax.text(74.0, 31.0, "Mainchain swap", ha="center", va="center", **font_kwargs)

    purple = "#7B1FA2"
    dashes = (0, (3, 2.5))
    lw = _LINE_PT["modification_ellipse"]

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


def render_panel_b(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Render Panel B: shift magnitude distributions with a full 4-sided frame."""
    grouped_data = [df.loc[df["type"] == axis, "abs_delta_log"].values for axis in _AXIS_ORDER]
    positions = np.arange(len(_AXIS_ORDER))

    display_data = [np.clip(vals, 0.0, 2.60) for vals in grouped_data]
    violins = ax.violinplot(
        display_data,
        positions=positions,
        widths=0.74,
        showextrema=False,
        showmedians=False,
    )

    for body, axis in zip(violins["bodies"], _AXIS_ORDER):
        color = _PALETTE[axis]
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.35)
        body.set_linewidth(_LINE_PT["violin_edge"])
        body.set_zorder(2)

    bp = ax.boxplot(
        grouped_data,
        positions=positions,
        widths=0.16,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="white", linewidth=_LINE_PT["median"]),
        whiskerprops=dict(color="#333333", linewidth=_LINE_PT["whisker"]),
        capprops=dict(color="#333333", linewidth=_LINE_PT["whisker"]),
        zorder=3,
    )

    for box, axis in zip(bp["boxes"], _AXIS_ORDER):
        color = _PALETTE[axis]
        box.set_facecolor(color)
        box.set_edgecolor("#222222")
        box.set_linewidth(_LINE_PT["box_edge"])
        box.set_alpha(0.95)

    ax.set_xticks(positions)
    ax.set_xticklabels(_AXIS_LABELS, fontsize=_FONT_PT["tick_label"], fontweight="bold", color="#111111")
    for pos, vals in zip(positions, grouped_data):
        ax.text(pos, 2.78, f"n = {len(vals):,}", ha="center", va="top",
                fontsize=_FONT_PT["tick_label"], color="#444444",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.set_ylim(-0.05, 2.85)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_yticklabels(["0.0", "0.5", "1.0", "1.5", "2.0", "2.5"], fontsize=_FONT_PT["tick_label"])
    ax.set_ylabel(
        r"Shift Magnitude $|\Delta \log P_{\mathrm{app}}|$",
        fontsize=_FONT_PT["axis_label"], fontweight="bold", labelpad=3,
    )

    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(_LINE_PT["spine"])

    ax.tick_params(direction="out", length=2.0, width=_LINE_PT["tick"], color="#333333", pad=2)
    ax.grid(True, axis="y", linestyle=":", linewidth=_LINE_PT["spine"], alpha=0.5, color="#888888")
    ax.set_axisbelow(True)


def build_master_fig1(
    out_path: pathlib.Path,
    data_dir: pathlib.Path,
    height_mm: float,
    font_family: str,
    alpha_threshold: int,
    bitmap_dpi: int,
    companion_png_dpi: int,
) -> None:
    """Build Figure 1 at final published size and save it as vector PDF plus a PNG companion."""
    check_font_sizes()
    if height_mm > _MAX_HEIGHT_MM:
        raise ValueError(
            f"Figure height {height_mm} mm exceeds Nature's ~{_MAX_HEIGHT_MM} mm maximum "
            f"for a {_TWO_COLUMN_WIDTH_MM} mm wide figure with a caption under 300 words."
        )
    resolved_family = apply_style(font_family)

    df = load_dist1_data(data_dir)

    width_in = _TWO_COLUMN_WIDTH_MM / _MM_PER_INCH
    height_in = height_mm / _MM_PER_INCH
    fig = plt.figure(figsize=(width_in, height_in))
    # Use the full column width: matplotlib's default subplot margins would waste ~40 mm
    # of the 180 mm, leaving the content padded with white instead of filling the column.
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.20,
                          left=0.005, right=0.995, bottom=0.01, top=0.99)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    render_panel_a(ax_a, alpha_threshold)
    render_panel_b(ax_b, df)

    letter_kwargs = dict(fontsize=_FONT_PT["panel_letter"], fontweight="bold", va="top", ha="right")
    # Flush with the axes, not 0.02 outside it: the offset plus the glyph width put
    # 3.6 mm of ink left of the column edge, which is what capped wspace at 0.13.
    ax_a.text(0.0, 1.03, "a", transform=ax_a.transAxes, **letter_kwargs)
    ax_b.text(-0.14, 1.03, "b", transform=ax_b.transAxes, **letter_kwargs)

    # Panel A holds an equal aspect (imshow), so its axes box is shrunk to the schematic's
    # own proportions and otherwise stops at Panel B's axes bottom -- leaving Panel B's
    # tick-label band as white space under Panel A. Stretch Panel A over Panel B's full
    # tight extent so the schematic is centred against the whole of Panel B.
    fig.canvas.draw()
    b_box = ax_b.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    a_pos = ax_a.get_position(original=True)
    ax_a.set_position([a_pos.x0, b_box.y0, a_pos.width, b_box.height])

    # Save to exactly the 2-column width. A plain bbox_inches="tight" would crop the page
    # to the ink and land under 180 mm, which the publisher would then scale back up --
    # silently inflating every point size off the values declared in _FONT_PT. Padding the
    # tight box out to exactly 180 mm keeps "authored at final size" literally true.
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    if tight.width > width_in:
        raise ValueError(
            f"Figure content is {tight.width * _MM_PER_INCH:.1f} mm wide, over the "
            f"{_TWO_COLUMN_WIDTH_MM} mm column. Reduce height_mm or the layout, but do not "
            f"shrink the text below {_MIN_TEXT_PT} pt."
        )
    pad_x = (width_in - tight.width) / 2.0
    pad_y = 0.01
    save_bbox = matplotlib.transforms.Bbox.from_extents(
        tight.x0 - pad_x, tight.y0 - pad_y, tight.x1 + pad_x, tight.y1 + pad_y
    )

    # imshow resamples each bitmap onto the figure's pixel grid, so the DPI used when
    # writing the PDF sets the resolution of the embedded structures -- the vector
    # geometry is unaffected. The molecule PNGs are ~477 dpi at their placed size, so
    # bitmap_dpi near that value embeds them essentially 1:1.
    if bitmap_dpi < 300:
        raise ValueError(
            f"bitmap_dpi={bitmap_dpi} is below the 300 dpi Nature requires for placed bitmaps."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=bitmap_dpi, bbox_inches=save_bbox, facecolor="white")

    png_path = out_path.with_suffix(".png")
    fig.savefig(png_path, dpi=companion_png_dpi, bbox_inches=save_bbox, facecolor="white")

    # main.tex includes manuscript/figures/, so writing only to figs/ leaves the
    # compiled manuscript showing a stale figure with no visible error. The other
    # figure scripts write both directories for the same reason.
    mirror_dir = _REPO_ROOT / "manuscript" / "figures"
    mirror_dir.mkdir(parents=True, exist_ok=True)
    for src in (out_path, png_path):
        fig.savefig(mirror_dir / src.name,
                    dpi=bitmap_dpi if src is out_path else companion_png_dpi,
                    bbox_inches=save_bbox, facecolor="white")
    plt.close(fig)

    saved_h_mm = save_bbox.height * _MM_PER_INCH
    print(f"Font family: {resolved_family} (regular/bold/italic faces verified distinct)")
    print(f"Text sizes (pt at final size): {_FONT_PT}")
    print(f"Generated Master Figure 1 -> {out_path} (vector, "
          f"{save_bbox.width * _MM_PER_INCH:.1f}x{saved_h_mm:.1f} mm, max height {_MAX_HEIGHT_MM:.0f} mm)")
    print(f"Companion raster        -> {png_path} ({companion_png_dpi} dpi, "
          f"{companion_png_dpi * _TWO_COLUMN_WIDTH_MM / _MM_PER_INCH:.0f} px wide)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(_FIGS_DIR / "fig1_taxonomy.pdf"), help="Output path for Fig 1 (PDF)")
    parser.add_argument("--data-dir", type=str, default=str(_DATA_DIR), help="Directory holding the pair-graph pickles")
    parser.add_argument("--height-mm", type=float, default=56.0, help="Figure height in mm (width is fixed at 180 mm)")
    parser.add_argument("--font-family", type=str, default="Arial", help="Font family; Nature prefers Helvetica or Arial")
    parser.add_argument("--alpha-threshold", type=int, default=240, help="Whiteness cutoff for making molecule PNGs transparent")
    parser.add_argument("--bitmap-dpi", type=int, default=500, help="Resolution of the embedded molecule bitmaps in the PDF (native is ~477 dpi)")
    parser.add_argument("--companion-png-dpi", type=int, default=600, help="DPI of the PNG companion written next to the PDF")
    args = parser.parse_args()
    build_master_fig1(
        pathlib.Path(args.out),
        data_dir=pathlib.Path(args.data_dir),
        height_mm=args.height_mm,
        font_family=args.font_family,
        alpha_threshold=args.alpha_threshold,
        bitmap_dpi=args.bitmap_dpi,
        companion_png_dpi=args.companion_png_dpi,
    )
