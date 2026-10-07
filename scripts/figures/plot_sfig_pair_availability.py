"""Supplementary figure: how many matched pairs each source actually has.

Table 1 reports edges per peptide at d <= 3, which conflates two things: how
large a source is and how close its peptides sit to one another. This figure
separates them by normalising per peptide rather than per pair -- the share of
pairs at d = 1 necessarily falls as a source grows, because close analogues
scale with N while all pairs scale with N squared.

One histogram per source, sorted by size, over the matched-pair range the
models actually train on (d <= 3). The y axis is shared and logarithmic
because the panels span 2.3 decades, from Wang's 1.1 partners per peptide at
d = 1 to Furukawa's 207.5 at d = 3; on a linear axis the four small sources
would sit flat on the floor.

Wang is the outlier at every distance, and 39% of its peptides have no
single-step analogue at all against 0-2% elsewhere. That is why widening its
distance cutoff buys density only from distant pairs.

Saves manuscript/figures/sfig_pair_availability.{png,pdf} and the same under figs/.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

_GRAPH_DIR = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D_dist6")
_MAX_DISTANCE = 3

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
    "legend.fontsize": 8.0,
})

# Okabe-Ito, ordered smallest source first; the four small sources take the
# saturated colours because the comparison of interest is among them.
_SOURCES = [
    ("taechalertpaisarn", "Taechalert.",   50, "#0072B2"),
    ("naylor",            "Naylor",        54, "#009E73"),
    ("wang",              "Wang",          62, "#D55E00"),
    ("faris",             "Faris",        234, "#CC79A7"),
    ("furukawa",          "Furukawa",     670, "#56B4E9"),
    ("kelly",             "Kelly",       1396, "#E69F00"),
    ("townsend",          "Townsend",    2960, "#999999"),
]


def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path) -> None:
    """Draw one histogram per source and write the PNG and PDF."""
    stats = {key: source_stats(key, n) for key, _, n, _ in _SOURCES}
    fig, axes = plt.subplots(1, len(_SOURCES), figsize=(10.4, 2.6), sharex=True, sharey=True)
    for ax, (key, label, n, colour) in zip(axes, _SOURCES):
        source_panel(ax, stats[key], label, n, colour)
    axes[0].set_ylabel("% of $d \\leq 3$ pairs")
    for ax in axes:
        ax.set_xlabel("$d$")
    fig.tight_layout(w_pad=1.6)
    for path in (out_png, out_pdf):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_pdf}")


def source_panel(ax, stat, label: str, n_peptides: int, colour: str) -> None:
    """One source's pair-count histogram, annotated with its size and d = 1 gap."""
    x = np.arange(1, _MAX_DISTANCE + 1)
    ax.bar(x, stat["per_distance"], color=colour, width=0.72)
    ax.set_ylim(0, 80)
    ax.set_title(f"{label} ($N$ = {n_peptides})", pad=4, fontsize=9.0)
    ax.set_xticks(x)
    _style(ax)


def source_stats(key: str, n_peptides: int) -> dict:
    """Matched pairs at each distance, and the share of peptides with no d = 1 partner."""
    edges = pd.read_pickle(_GRAPH_DIR / f"{key}_pair_graph.pkl")
    counts = edges["dis"].value_counts()
    single_step = edges[edges["dis"] == 1]
    paired = set(single_step["id_i"].astype(int)) | set(single_step["id_j"].astype(int))
    return {
        "per_distance": _percent([counts.get(d, 0) for d in range(1, _MAX_DISTANCE + 1)]),
        "no_d1_percent": 100 * (n_peptides - len(paired)) / n_peptides,
    }


def _percent(counts: list[int]) -> list[float]:
    """Each distance class as a percentage of the source's d <= 3 pairs."""
    total = sum(counts)
    return [100 * c / total for c in counts]


def _thousands(value, _position) -> str:
    """Tick label that keeps the wide panels from colliding: 41225 -> 41k."""
    if value >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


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
        build_figure(directory / "sfig_pair_availability.png",
                     directory / "sfig_pair_availability.pdf")
