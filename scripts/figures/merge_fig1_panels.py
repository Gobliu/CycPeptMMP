"""figs/merge_fig1_panels.py — quick raster preview of Figure 1.

Merges figs/fig1a.png and figs/fig1b.png side by side at native pixel size, so it needs
no access to the pair-graph data. Useful for a fast look at the composite while iterating
on a panel.

NOT for submission. Nature's guide to preparing final artwork does not accept PNG for
compiled figures, and flattening the panels to pixels discards the vector text that the
guide requires to sit over the bitmaps. Build the submission figure with
figs/plot_fig1.py, which renders both panels natively to a vector PDF.

Saves:
- figs/fig1_preview.png (composite preview, at the panels' own DPI)
"""

import argparse
import pathlib
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
_FIGS_DIR = _REPO_ROOT / "figs"

_BACKGROUND = (255, 255, 255)
_LABEL_COLOR = (17, 17, 17)


def load_panel(panel_path: pathlib.Path, panel_name: str, builder_script: str) -> tuple[Image.Image, float]:
    """Open a panel PNG and return it with its DPI. Raises if it is missing or has no DPI."""
    if not panel_path.exists():
        raise FileNotFoundError(
            f"Panel {panel_name} not found at {panel_path}. "
            f"Build it first with: python figs/{builder_script}"
        )

    img = Image.open(panel_path)
    dpi = img.info.get("dpi")
    if dpi is None:
        raise ValueError(
            f"Panel {panel_name} at {panel_path} carries no DPI metadata, so it cannot be "
            f"composed at a known physical scale. Re-generate it with figs/{builder_script}."
        )
    return img.convert("RGB"), float(dpi[0])


def load_label_font(label_font_px: int) -> ImageFont.FreeTypeFont:
    """Load DejaVu Sans Bold at the given pixel size, matching the panels' font family."""
    font_path = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold"),
        fallback_to_default=False,
    )
    return ImageFont.truetype(font_path, label_font_px)


def compose_fig1(
    panel_a_path: pathlib.Path,
    panel_b_path: pathlib.Path,
    out_path: pathlib.Path,
    label_font_px: int,
    label_gap_px: int,
    panel_gap_px: int,
    margin_px: int,
) -> None:
    """Merge the two panel PNGs side by side, at native resolution, with 'a'/'b' labels."""
    panel_a, dpi_a = load_panel(panel_a_path, "A", "plot_fig1a.py")
    panel_b, dpi_b = load_panel(panel_b_path, "B", "plot_fig1b.py")

    if round(dpi_a, 3) != round(dpi_b, 3):
        raise ValueError(
            f"Panel DPI mismatch: {panel_a_path.name} is {dpi_a:.1f} DPI but "
            f"{panel_b_path.name} is {dpi_b:.1f} DPI. Merging them at native pixel size "
            f"would render them at different physical scales. Re-generate both at one DPI."
        )
    dpi = dpi_a

    width_a, height_a = panel_a.size
    width_b, height_b = panel_b.size
    band_height = max(height_a, height_b)

    # Labels sit in a band above the panels; each panel's label is left-aligned with the
    # panel itself, matching the 'a'/'b' placement of the previous native-render layout.
    font = load_label_font(label_font_px)
    label_height = max(
        ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=font)[3]
        for text in ("a", "b")
    )

    panel_a_x = margin_px
    panel_b_x = panel_a_x + width_a + panel_gap_px
    band_top = margin_px + label_height + label_gap_px

    canvas_width = panel_b_x + width_b + margin_px
    canvas_height = band_top + band_height + margin_px
    canvas = Image.new("RGB", (canvas_width, canvas_height), _BACKGROUND)

    # Centre each panel in the band; the height difference between the panels is absorbed
    # as background padding rather than by rescaling a panel.
    canvas.paste(panel_a, (panel_a_x, band_top + (band_height - height_a) // 2))
    canvas.paste(panel_b, (panel_b_x, band_top + (band_height - height_b) // 2))

    draw = ImageDraw.Draw(canvas)
    draw.text((panel_a_x, margin_px), "a", font=font, fill=_LABEL_COLOR)
    draw.text((panel_b_x, margin_px), "b", font=font, fill=_LABEL_COLOR)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, dpi=(dpi, dpi))

    print(f"Panel A: {panel_a_path} {width_a}x{height_a} px")
    print(f"Panel B: {panel_b_path} {width_b}x{height_b} px")
    print(
        f"Generated Master Figure 1 -> {out_path} "
        f"{canvas_width}x{canvas_height} px at {dpi:.0f} DPI "
        f"({canvas_width / dpi:.2f}x{canvas_height / dpi:.2f} in), panels pasted unscaled"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel-a", type=str, default=str(_FIGS_DIR / "fig1a.png"), help="Path to Panel A PNG")
    parser.add_argument("--panel-b", type=str, default=str(_FIGS_DIR / "fig1b.png"), help="Path to Panel B PNG")
    parser.add_argument("--out", type=str, default=str(_FIGS_DIR / "fig1_preview.png"), help="Output path for the preview")
    parser.add_argument("--label-font-px", type=int, default=100, help="Panel label height in px (100 px = 24 pt at 300 DPI)")
    parser.add_argument("--label-gap-px", type=int, default=10, help="Gap between the label band and the panels, px")
    parser.add_argument("--panel-gap-px", type=int, default=120, help="Horizontal gap between Panel A and Panel B, px")
    parser.add_argument("--margin-px", type=int, default=30, help="Outer margin around the composite, px")
    args = parser.parse_args()
    compose_fig1(
        pathlib.Path(args.panel_a),
        pathlib.Path(args.panel_b),
        pathlib.Path(args.out),
        label_font_px=args.label_font_px,
        label_gap_px=args.label_gap_px,
        panel_gap_px=args.panel_gap_px,
        margin_px=args.margin_px,
    )
