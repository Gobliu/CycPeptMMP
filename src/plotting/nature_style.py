"""figs/nature_style.py — shared Nature Machine Intelligence artwork rules.

Per Nature's guide to preparing final artwork, for original research content:
- 2-column width 180 mm, 1-column 88 mm; max height ~185 mm for a caption under 300 words
- All text 5-7 pt at final published size, sans-serif, Helvetica or Arial preferred
- Compiled figures as vector (AI/EPS/PDF); PNG is not accepted
- Fonts embedded as TrueType, not Type 3, so an art editor can edit the text
- Placed bitmaps at >=300 dpi; RGB colour

Figures using this module are authored at final published size, so the point sizes
declared in their _FONT_PT tables ARE the printed point sizes.
"""

import pathlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

MM_PER_INCH = 25.4
TWO_COLUMN_WIDTH_MM = 180.0
ONE_COLUMN_WIDTH_MM = 88.0
MAX_HEIGHT_MM = 185.0
MIN_TEXT_PT = 5.0
MAX_TEXT_PT = 7.0

# Okabe-Ito, colourblind-safe. Shared across figures so a colour means one thing.
PALETTE = {
    "blue":       "#0072B2",
    "orange":     "#E69F00",
    "green":      "#009E73",
    "vermillion": "#D55E00",
    "purple":     "#CC79A7",
    "grey":       "#666666",
}

_FONT_CANDIDATES = ("Arial", "Liberation Sans", "Helvetica", "DejaVu Sans")


def check_font_sizes(font_pt: dict, min_pt: float = MIN_TEXT_PT, max_pt: float = MAX_TEXT_PT) -> None:
    """Fail before rendering if any text size falls outside the caller's point band.

    Defaults to Nature's 5-7 pt. A figure bound for a journal that sets no cap
    passes its own band instead.
    """
    offenders = {name: pt for name, pt in font_pt.items() if not (min_pt <= pt <= max_pt)}
    if offenders:
        raise ValueError(
            f"Text sizes outside the {min_pt}-{max_pt} pt range at final "
            f"size: {offenders}. Figures here are authored at final size, so these are the "
            f"printed point sizes."
        )


def _faces_for(family: str) -> dict:
    """Resolve the regular, bold and italic face files for a family. Raises if absent."""
    return {
        label: font_manager.findfont(
            font_manager.FontProperties(family=family, **props), fallback_to_default=False
        )
        for label, props in (
            ("regular", dict(style="normal", weight="normal")),
            ("bold", dict(style="normal", weight="bold")),
            ("italic", dict(style="italic", weight="normal")),
        )
    }


def _collisions(faces: dict) -> dict:
    """Report styles that resolve to the same file as regular, i.e. would render as regular."""
    return {a: faces[a] for a, b in (("bold", "regular"), ("italic", "regular")) if faces[a] == faces[b]}


def resolve_font_family(requested: str) -> str:
    """Pick a family with distinct regular/bold/italic faces.

    A bare family name is honoured as an explicit choice and returned as given, so
    apply_style can fail loudly on it. Only the sentinel "auto" searches the candidate
    list, which exists because macOS ships Helvetica as a .ttc whose faces all resolve
    to one file and most Linux boxes have Liberation Sans rather than Arial.
    """
    if requested != "auto":
        return requested

    for family in _FONT_CANDIDATES:
        try:
            faces = _faces_for(family)
        except ValueError:
            continue  # family not installed; try the next candidate
        if not _collisions(faces):
            return family

    raise ValueError(
        f"No font family among {_FONT_CANDIDATES} has distinct regular, bold and italic "
        f"faces on this machine. Install one (Arial or Liberation Sans) or pass an "
        f"explicit --font-family."
    )


def apply_style(font_family: str) -> str:
    """Set rcParams for a Nature-compliant vector figure. Returns the resolved family."""
    resolved = resolve_font_family(font_family)
    faces = _faces_for(resolved)

    # macOS ships Helvetica as a .ttc whose faces all resolve to one file, so matplotlib
    # renders bold and italic as regular without complaint. Refuse rather than silently
    # drop emphasis -- in these figures italics carry meaning (the N of N-methylation).
    collisions = _collisions(faces)
    if collisions:
        raise ValueError(
            f"Font family {resolved!r} resolves {list(collisions)} to the same file as "
            f"regular ({faces['regular']}), so those styles would render as regular text. "
            f"Use a family with separate face files, or pass --font-family auto."
        )

    plt.rcParams.update({
        "font.family": resolved,
        "mathtext.fontset": "custom",
        "mathtext.rm": resolved,
        "mathtext.it": f"{resolved}:italic",
        "mathtext.bf": f"{resolved}:bold",
        "pdf.fonttype": 42,   # TrueType, not Type 3: text stays editable
        "ps.fonttype": 42,
        "image.composite_image": False,   # embed bitmaps separately at native resolution
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    return resolved


def new_figure(width_mm: float, height_mm: float) -> tuple:
    """Create a figure at exactly the given physical size, with one full-bleed mm-unit axes.

    The axes spans the whole figure and its data coordinates are millimetres, so layout
    can be reasoned about directly in final printed units.
    """
    if width_mm > TWO_COLUMN_WIDTH_MM:
        raise ValueError(f"Width {width_mm} mm exceeds the {TWO_COLUMN_WIDTH_MM} mm 2-column limit.")
    if height_mm > MAX_HEIGHT_MM:
        raise ValueError(f"Height {height_mm} mm exceeds Nature's ~{MAX_HEIGHT_MM} mm maximum.")

    fig = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, width_mm)
    ax.set_ylim(0.0, height_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save_exact(fig, out_path: pathlib.Path, width_mm: float, height_mm: float,
               bitmap_dpi: int, companion_png_dpi: int) -> None:
    """Save at exactly the authored physical size, as vector PDF plus a raster companion.

    No tight bounding box: cropping to the ink would land under the column width, and the
    publisher scaling it back up would silently inflate every declared point size.
    """
    if bitmap_dpi < 300:
        raise ValueError(f"bitmap_dpi={bitmap_dpi} is below the 300 dpi required for placed bitmaps.")
    if out_path.suffix != ".pdf":
        raise ValueError(f"Expected a .pdf output path for the vector figure, got {out_path.name}.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=bitmap_dpi, facecolor="white")
    png_path = out_path.with_suffix(".png")
    fig.savefig(png_path, dpi=companion_png_dpi, facecolor="white")
    plt.close(fig)

    print(f"Generated -> {out_path} (vector, {width_mm:.1f}x{height_mm:.1f} mm)")
    print(f"Companion -> {png_path} ({companion_png_dpi} dpi)")
