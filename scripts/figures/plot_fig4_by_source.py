"""Figure 4 drawn once per source: pair-mode gain by modification distance and type.

A 7 x 2 grid, one row per source ordered smallest to largest as in Figure 3.
- Left column: pair-mode gain against modification distance, as measured
  (Figure 4a restricted to one source).
- Right column: pair-mode gain on each modification type at d = 1, with the
  pair count at the top (Figure 4b restricted to one source).

Markers, error bars (standard error over pairs) and the in-range R2 test pair
population are Figure 4's; ``plot_fig4.py`` supplies them and is not changed.

One thing differs from Figure 4 because a single source can be thin: a
modification type a source does not contain has no marker and an en dash for
its pair count; a type with a single pair has a marker and no error bar.

Saves figs/fig4_distance_and_axis_by_source.{png,pdf}. Nothing is written to
manuscript/figures/ and Figure 4's own files are not touched.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "figures"))

from plot_fig3_gain_by_source import _BACKBONE_INFO, _SOURCES  # noqa: E402
from plot_fig4 import _AXES, _DISTANCES, per_pair_errors, scatter_panel  # noqa: E402

_COUNT_BAND = 0.17  # height of the pair-count band, as a share of the data span


def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path) -> None:
    """Draw the 7 x 2 grid under one shared y label and write the PNG and PDF."""
    errors = {name: per_pair_errors(pair_dir, single_dir)
              for name, _, _, _, pair_dir, single_dir in _BACKBONE_INFO}

    # Figure 4's width and 3:4 panel ratio; the x tick labels are shared down
    # each column, so only the bottom row carries them.
    fig, axes = plt.subplots(len(_SOURCES), 2, figsize=(7.4, 11.0), layout="constrained",
                             sharex="col", gridspec_kw={"width_ratios": [3, 4]})
    for row, (source_key, source_label, _, _) in zip(axes, _SOURCES):
        of_source = {name: e[e.source == source_key] for name, e in errors.items()}
        distance_panel(row[0], of_source)
        type_panel(row[1], of_source)
        source_strip(row[1], source_label)

    axes[-1, 0].set_xlabel("Modification distance $d$")
    axes[-1, 1].set_xlabel("Modification type at $d = 1$")
    ylabel = fig.supylabel(
        r"MAE$_{\mathrm{single}}$ $-$ MAE$_{\mathrm{pair}}$  ($\log P_{\mathrm{app}}$)",
        fontsize=10.0)
    for ax, letter in zip(axes[0], "ab"):
        ax.text(-0.02, 1.0, letter, transform=ax.transAxes, fontsize=12.0,
                fontweight="bold", ha="right", va="bottom")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(_BACKBONE_INFO),
               frameon=False, fontsize=8.5, handlelength=1.0, handletextpad=0.4,
               columnspacing=1.2, numpoints=1)
    fig.align_xlabels(axes[-1])

    # supylabel centres on the figure, but the legend above and the tick labels
    # below are unequal, so recentre it on the panels and freeze the layout, as
    # plot_fig4.py does.
    fig.draw_without_rendering()
    spans = [ax.get_position() for ax in axes[:, 0]]
    ylabel.set_y((min(sp.y0 for sp in spans) + max(sp.y1 for sp in spans)) / 2.0)
    fig.set_layout_engine("none")

    for path in (out_png, out_pdf):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_pdf}")


def source_strip(ax, source_label: str) -> None:
    """Source name in a shaded strip on the right edge of its row."""
    width = 0.062
    ax.add_patch(mpatches.Rectangle((1.0, 0.0), width, 1.0, transform=ax.transAxes,
                                    facecolor="#e9e9e9", edgecolor="#333333",
                                    linewidth=0.8, clip_on=False, zorder=3))
    ax.text(1.0 + width / 2, 0.5, source_label, transform=ax.transAxes, rotation=270,
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#222222",
            zorder=4)


def distance_panel(ax, of_source: dict) -> None:
    """One source's raw gain against modification distance."""
    by_distance = {name: [pooled_gain(e[e.dis == d]) for d in _DISTANCES]
                   for name, e in of_source.items()}
    scatter_panel(ax, by_distance, [str(d) for d in _DISTANCES], legend=False,
                  connect=True, dodge=False)
    padded_y_axis(ax, by_distance, headroom=0.0)


def type_panel(ax, of_source: dict) -> None:
    """One source's gain on each modification type at d = 1, pair counts on top."""
    by_type = {name: [pooled_gain(e[(e.dis == 1) & e.type.isin(labels)]) for labels, _ in _AXES]
               for name, e in of_source.items()}
    scatter_panel(ax, by_type, [label for _, label in _AXES], legend=False)
    # The counts go inside the frame, as Figure 4b writes them, in a shaded band
    # of their own so no marker or grid line shares the space.
    data_top = padded_y_axis(ax, by_type, headroom=_COUNT_BAND)
    ax.axhspan(data_top, ax.get_ylim()[1], facecolor="#f3f3f3", edgecolor="none", zorder=1)
    ax.axhline(data_top, color="#cccccc", lw=0.6, zorder=1)

    # A type the source lacks gets a pale dash, so the eye lands on the counts
    # that back a marker instead of on a row of "0 pairs".
    counts = [cell["n"] for cell in by_type[_BACKBONE_INFO[0][0]]]
    for i, count in enumerate(counts):
        ax.text(i, 1.0 - _COUNT_BAND / (1.0 + _COUNT_BAND) / 2.0, pair_count_label(count),
                transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=8.0,
                color="#444444" if count else "#999999", zorder=6)


def pair_count_label(count: int) -> str:
    """ "1,695 pairs", "1 pair", or an en dash for a type the source lacks."""
    if count == 0:
        return "\u2013"
    return f"{count:,} pair" if count == 1 else f"{count:,} pairs"


def padded_y_axis(ax, values: dict, headroom: float) -> float:
    """Y limits from the drawn markers and bars, always showing the zero line.

    Autoscaling ignores a marker that has no error bar and lets the zero line
    sit on the frame, so the limits are set from the cells themselves: every
    mean +/- standard error plus zero, padded by 12% of the span on both sides.
    ``headroom`` adds a further share of the padded span on top, for text;
    ticks and grid lines stop below it so none runs through that text.
    Returns the y value where that headroom starts.
    """
    cells = [cell for per_backbone in values.values() for cell in per_backbone
             if np.isfinite(cell["mean"])]
    extremes = [0.0]
    for cell in cells:
        sem = cell["sem"] if np.isfinite(cell["sem"]) else 0.0
        extremes += [cell["mean"] - sem, cell["mean"] + sem]
    lo, hi = min(extremes), max(extremes)
    pad = 0.12 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    ax.set_ylim(lo, hi + headroom * (hi - lo))
    ticks = mticker.MaxNLocator(nbins=4, min_n_ticks=3).tick_values(lo, hi)
    # A tick within 4% of either end would sit on the frame or under the text.
    inset = 0.04 * (hi - lo)
    ax.set_yticks([t for t in ticks if lo + inset <= t <= hi - inset])
    ax.tick_params(axis="y", labelsize=8.0)
    return hi


def pooled_gain(cell: pd.DataFrame) -> dict:
    """Pooled mean single-minus-pair error with the standard error over pairs.

    Figure 4's ``pooled`` without the per-split p-value. An empty cell gives no
    marker and a single pair gives a marker with no error bar.
    """
    diff = (cell.err_single - cell.err_pair).to_numpy()
    return {"mean": float(diff.mean()) if len(diff) else np.nan,
            "sem": float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else np.nan,
            "n": len(diff)}


if __name__ == "__main__":
    OUT_DIR = _REPO_ROOT / "figs"
    STEM = "fig4_distance_and_axis_by_source"
    build_figure(OUT_DIR / f"{STEM}.png", OUT_DIR / f"{STEM}.pdf")
