"""Prediction error of each mutation axis, single versus pair mode, at d = 1.

Restricting to single-step edits isolates one chemical transformation per pair,
so the four axes can be read as four difficulty levels rather than as a mixture.
Backbones are averaged within a split, as in Figure 3a, and the bar is the mean
over the 10 splits with its standard error.

Axes are ordered by difficulty. Sidechain swaps are the easiest by a wide
margin and the only axis where pair mode is ahead; mainchain swaps are the
hardest, but they carry 40 test pairs per split against sidechain's 709 and sit
almost entirely inside Townsend, so that bar is the least comparable of the
four.

Saves manuscript/figures/sfig_axis_difficulty.{png,pdf} and the same under figs/.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "figures"))

from plot_fig3_cos1000 import _BACKBONE_INFO  # noqa: E402

_EXPERIMENTS = _REPO_ROOT / "experiments"
_REGIME = "R2_test"
_LOG = 2.0
_COLOR_SINGLE = "#BDB8B2"
_COLOR_PAIR = "#F28E2B"
# subset key -> axis label, ordered easiest to hardest. Labels follow
# ``plot_fig1.py``'s ``_AXIS_LABELS`` so the four axes read the same everywhere.
_AXES = [
    ("dist=1,sidechain", "Sidechain swap"),
    ("dist=1,stereo",    "D/L flip"),
    ("dist=1,methyl",    "$N$-methylation"),
    ("dist=1,mainchain", "Mainchain swap"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 9.0,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.5,
})


def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path) -> None:
    """Draw the per-axis bars and write the PNG and PDF."""
    stats_by_axis = [axis_stats(subset) for subset, _ in _AXES]
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    x = np.arange(len(_AXES))
    width = 0.38
    for offset, mode, colour in ((-width / 2, "single", _COLOR_SINGLE),
                                 (width / 2, "pair", _COLOR_PAIR)):
        ax.bar(x + offset, [s[mode].mean() for s in stats_by_axis], width,
               yerr=[s[mode].std(ddof=1) / np.sqrt(len(s[mode])) for s in stats_by_axis],
               color=colour, label=f"{mode} mode", capsize=2.5,
               error_kw={"elinewidth": 1.0, "capthick": 1.0})
    _mark_significance(ax, x, stats_by_axis)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{label}\n({s['n']:.0f} pairs)"
                        for (_, label), s in zip(_AXES, stats_by_axis)], linespacing=1.3)
    ax.set_ylabel(r"$R_2^{\mathrm{test}}$ MAE (log $P_{\mathrm{app}}$)")
    ax.set_ylim(0, max(s["pair"].mean() for s in stats_by_axis) * 1.32)
    ax.legend(frameon=False, loc="upper left", handlelength=1.4)
    _style(ax)
    fig.tight_layout()
    for path in (out_png, out_pdf):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_pdf}")


def axis_stats(subset: str) -> dict:
    """Per-split MAE of each mode for one axis, backbones averaged within a split."""
    frames = {"single": [], "pair": []}
    counts = []
    for _, _, _, _, pair_dir, single_dir in _BACKBONE_INFO:
        for mode, run in (("single", single_dir), ("pair", pair_dir)):
            table = pd.read_csv(_EXPERIMENTS / run / "perf_metrics.csv")
            rows = table[(table.level == "delta") & (table.regime == _REGIME)
                         & (table.subset == subset) & (table.bucket == "in_range")
                         & (table.source == "all")]
            frames[mode].append(rows.set_index("split").mae * _LOG)
            if mode == "single":
                counts.append(rows.n.mean())
    out = {mode: pd.concat(series, axis=1).mean(axis=1) for mode, series in frames.items()}
    out["n"] = float(np.mean(counts))
    return out


def _mark_significance(ax, x, stats_by_axis) -> None:
    """Star the axes where the two modes differ over the 10 splits."""
    for position, cell in zip(x, stats_by_axis):
        p = stats.wilcoxon(cell["single"] - cell["pair"]).pvalue
        if p >= 0.05:
            continue
        top = max(cell["single"].mean(), cell["pair"].mean())
        ax.text(position, top * 1.10, "**" if p < 0.01 else "*", ha="center",
                va="bottom", fontsize=11.0)


def _style(ax) -> None:
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(direction="out", length=3.0, width=0.8, color="#333333")


if __name__ == "__main__":
    for directory in (_REPO_ROOT / "manuscript" / "figures", _REPO_ROOT / "figs"):
        build_figure(directory / "sfig_axis_difficulty.png",
                     directory / "sfig_axis_difficulty.pdf")
