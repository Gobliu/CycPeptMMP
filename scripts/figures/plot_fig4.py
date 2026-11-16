"""Figure 4: where pair mode's advantage sits, by modification distance and by axis.

Both panels pool every pair across the ten splits for the mean and give the
standard error of the ten per-split values, but they cover different
populations, each the one its question needs.

Both panels cover the sources below 1,000 peptides less Wang, the regime where
pair mode leads, so both are read where the method is useful. Wang is left out
because it contributes 3.2 test pairs per split at d = 1.

Scoring the axes on all seven sources instead measures source size, not
chemistry: N-methylation is 96% Kelly plus Townsend and mainchain swaps 96%
Townsend, the two sources single mode wins, which flips three of the four axes
negative. Mainchain swaps are the price of restricting the panel -- 17 in-range
pairs over all ten splits, all Faris -- so that marker carries an error bar
three to ten times the others and settles nothing on its own.

Panel a: pair-mode gain against modification distance, as measured. The gain
falls from d = 1 to d = 3 in all five backbones, by 0.004 to 0.013 log Papp.
Part of that is magnitude, not distance: a d = 1 pair differs less in
permeability than a d = 3 pair (mean |dy| 0.731, 0.863, 0.911 log Papp) and the
gain itself shrinks as |dy| grows. Scoring the three distances on a common |dy|
distribution (``standardized``, kept for that check) leaves a drop of 0.001 to
0.010, so distance still matters with magnitude held fixed. The raw number is
plotted because it is the gain a reader with a d = 1 analogue in hand would
see: its smaller |dy| comes with it.

Panel b: pair-mode gain on each modification type at d = 1, where one edit
separates the two peptides. Pair mode gains in all twenty axis-backbone
combinations, 14 of them significant. Within the small sources the axes still
lean on one source each --
sidechain swaps are 91% Furukawa, N-methylation is entirely Furukawa, mainchain
swaps entirely Faris -- so the ordering across axes is weaker evidence than the
sign of any one of them.

Mainchain swaps are matched on two labels. ``classify_edge_change_type`` was
renamed from ``peptoid`` to ``mainchain`` in late September 2026 and
``per_pair_predictions.pkl`` stores whichever name was current at inference
time, so three backbones say one and two say the other for the same pairs.

Saves manuscript/figures/fig4_distance_and_axis.{png,pdf} and the same under figs/.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "figures"))

from plot_fig3_gain_by_source import _BACKBONE_INFO  # noqa: E402
from src.loaders import clipped_endpoint_mask  # noqa: E402
from src.metrics.performance_metrics import y_to_delta_y  # noqa: E402

_EXPERIMENTS = _REPO_ROOT / "experiments"
_REGIME = "R2_test"
_LOG = 2.0
_DISTANCES = (1, 2, 3)
_ALPHA = 0.05  # one star, one level
_N_BINS = 20  # quantile bins of |dy| used to standardize across distances
# Below 1,000 peptides, less Wang -- see the module docstring.
_SMALL_SOURCES = ["taechalertpaisarn", "naylor", "faris", "furukawa"]
_AXES = [
    (("sidechain",),           "Sidechain\nswap"),
    (("stereo",),              "D/L flip"),
    (("methyl",),              "$N$-methylation"),
    (("mainchain", "peptoid"), "Mainchain\nswap"),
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
    "legend.fontsize": 8.0,
})


def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path) -> None:
    """Draw both panels under one shared y label and write the PNG and PDF.

    The two panels carry different y ranges, so each keeps its own ticks, but
    both plot the same quantity and so share a single figure-level label.
    """
    errors = {name: per_pair_errors(pair_dir, single_dir)
              for name, _, _, _, pair_dir, single_dir in _BACKBONE_INFO}
    small = {n: binned_by_abs_dy(e[e.source.isin(_SMALL_SOURCES)]) for n, e in errors.items()}
    by_distance = {n: [pooled(e[e.dis == d]) for d in _DISTANCES] for n, e in small.items()}
    by_axis = {n: [pooled(e[(e.dis == 1) & e.type.isin(a)]) for a, _ in _AXES]
               for n, e in small.items()}

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained",
                             gridspec_kw={"width_ratios": [3, 4]})
    scatter_panel(axes[0], by_distance, [str(d) for d in _DISTANCES], legend=False,
                  connect=True, dodge=False)
    axes[0].set_xlabel("Modification distance $d$")

    counts = [by_axis[_BACKBONE_INFO[0][0]][i]["n"] for i in range(len(_AXES))]
    scatter_panel(axes[1], by_axis, [label for _, label in _AXES], legend=True)
    axes[1].set_xlabel("Modification type at $d = 1$")

    # Counts go inside the frame, as Figure 1b writes them, so the x axis carries
    # the axis names alone. Headroom first: the tallest error bar reaches the old
    # top, and the legend drops below the count row rather than through it.
    lo, hi = axes[1].get_ylim()
    axes[1].set_ylim(lo, hi + 0.16 * (hi - lo))
    lo, hi = axes[1].get_ylim()
    for i, count in enumerate(counts):
        axes[1].text(i, hi - 0.015 * (hi - lo), f"{count:,} pairs", ha="center",
                     va="top", fontsize=8.5, color="#444444", zorder=6)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, labels, frameon=False, loc="upper left",
                   bbox_to_anchor=(0.0, 0.88), ncol=1, handlelength=1.0,
                   labelspacing=0.28, borderpad=0.2, handletextpad=0.4, numpoints=1)
    ylabel = fig.supylabel(r"MAE$_{\mathrm{single}}$ $-$ MAE$_{\mathrm{pair}}$  ($\log P_{\mathrm{app}}$)", fontsize=10.0)

    for ax, letter in zip(axes, "ab"):
        # Right-aligned just outside the spine, so the letter clears the tick
        # labels in both panels although they differ in width.
        ax.text(-0.02, 1.0, letter, transform=ax.transAxes, fontsize=12.0,
                fontweight="bold", ha="right", va="bottom")
    fig.align_xlabels(axes)
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.02, hspace=0.0, wspace=0.02)

    # supylabel centres on the figure, but the x label and the two-line axis
    # tick labels make the furniture below the panels taller than the titles
    # above, so the figure centre sits below the panel centre. Let the layout
    # settle, recentre the label on the panels, then freeze it.
    fig.draw_without_rendering()
    spans = [ax.get_position() for ax in axes]
    panel_centre = (min(s.y0 for s in spans) + max(s.y1 for s in spans)) / 2.0
    ylabel.set_y(panel_centre)
    fig.set_layout_engine("none")

    for path in (out_png, out_pdf):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_pdf}")


def scatter_panel(ax, values, tick_labels, legend: bool, connect: bool = False,
                  dodge: bool = True, stars: bool = False) -> None:
    """One backbone marker per category, dodged, with the pooled standard error.

    ``connect`` joins a backbone's markers with a line, which suits an ordered
    x axis such as modification distance and not a nominal one such as the axis.

    ``stars`` puts a star above each marker whose gain clears the paired
    Wilcoxon signed-rank test over the 10 splits at p < 0.05. It is off in this
    figure: the error bars pool pairs, so a star beside one would put a
    split-level test next to a pair-level bar.
    """
    x = np.arange(len(tick_labels))
    span, n = (0.40 if dodge else 0.30), len(_BACKBONE_INFO)
    offsets = [-span / 2 + span * i / (n - 1) for i in range(n)] if n > 1 else [0.0]
    for offset, (name, full, colour, marker, _, _) in zip(offsets, _BACKBONE_INFO):
        cells, xs = values[name], x + offset
        ax.errorbar(xs, [c["mean"] for c in cells], yerr=[c["sem"] for c in cells],
                    color=colour, marker=marker, markersize=5.5,
                    linestyle="-" if connect else "none", linewidth=1.3,
                    markeredgecolor="#111111", markeredgewidth=0.6, capsize=0.0,
                    elinewidth=1.0, alpha=1.0, zorder=5, label=full)
        if stars:
            for xi, cell in zip(xs, cells):
                if cell["p"] < _ALPHA:
                    ax.annotate("*", (xi, cell["mean"] + cell["sem"]),
                                textcoords="offset points", xytext=(0, 2),
                                ha="center", va="bottom", fontsize=9.0,
                                color=colour, zorder=7, annotation_clip=False)
    ax.axhline(0.0, color="#222222", linestyle="--", lw=0.9, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, linespacing=1.3, fontsize=8.5)
    ax.set_xlim(-0.55, len(tick_labels) - 0.45)
    if legend:
        ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=1.0,
                  labelspacing=0.28, borderpad=0.2, handletextpad=0.4, numpoints=1)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.8)
    ax.tick_params(direction="in", length=3.0, width=0.8, color="#333333")


def standardized(errors: pd.DataFrame, distance: int) -> dict:
    """Pair-mode gain at one distance, on a common |dy| distribution.

    Single-step pairs differ less in permeability than three-step pairs -- mean
    |dy| runs 0.731, 0.863, 0.911 log Papp over d = 1, 2, 3 -- and a smaller
    difference is easier to predict, so the raw gain confounds distance with
    magnitude. Scoring each distance within |dy| bins and recombining the bins
    under one shared set of weights takes that out: every distance is then read
    off the same spread of true differences.

    The mean pools the pairs inside each bin. The error bar pools pairs too, as
    in ``pooled``, but the plotted value is a weighted sum of per-bin means, so
    the pairs cannot simply be flattened: var(sum_b w_b * gbar_b) = sum_b w_b^2
    * s_b^2 / n_b, each bin's own squared standard error carried through its
    weight. The p-value is still computed over splits but is no longer drawn.
    """
    weights = errors.bin.value_counts(normalize=True).sort_index()
    cell = errors[errors.dis == distance].assign(gain=lambda f: f.err_single - f.err_pair)
    by_split = _reweight(cell.groupby(["split", "bin"]).gain.mean().unstack("bin"), weights)
    by_bin = cell.groupby("bin").gain.agg(["mean", "std", "count"])
    shared = [b for b in weights.index if b in by_bin.index]
    w = weights[shared] / weights[shared].sum()
    var = ((w ** 2) * (by_bin.loc[shared, "std"] ** 2 / by_bin.loc[shared, "count"])).sum()
    return {"mean": _reweight(cell.groupby("bin").gain.mean().to_frame().T, weights).iloc[0],
            "sem": float(np.sqrt(var)),
            "p": wilcoxon(by_split.to_numpy()).pvalue,
            "n": len(cell)}


def binned_by_abs_dy(errors: pd.DataFrame) -> pd.DataFrame:
    """Label each pair with its |dy| quantile bin, taken over all three distances."""
    return errors.assign(bin=pd.qcut(errors.abs_dy, _N_BINS, labels=False, duplicates="drop"))


def _reweight(by_bin: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Recombine per-bin gains under the pooled bin weights, renormalized.

    Raises:
        ValueError: A bin is empty for this distance, which would make the
            weighted sum skip it and silently renormalize over the rest.
    """
    if by_bin.isna().any().any():
        raise ValueError(f"empty |dy| bins: {by_bin.columns[by_bin.isna().any()].tolist()}")
    shared = [b for b in weights.index if b in by_bin.columns]
    return (by_bin[shared] * (weights[shared] / weights[shared].sum())).sum(axis=1)


def pooled(cell: pd.DataFrame) -> dict:
    """Pooled mean single-minus-pair error, with the standard error over pairs.

    Both the mean and the error bar pool every pair, so each pair counts once.

    Note what this error bar is not. A pair recurs across splits and all five
    backbones score the same pair, so pooling pairs treats correlated rows as
    independent and the bar comes out roughly five times tighter than one taken
    over the ten per-split values. The p-value is still computed over splits but is no longer drawn.
    """
    diff = (cell.err_single - cell.err_pair).to_numpy()
    by_split = cell.assign(d=cell.err_single - cell.err_pair).groupby("split").d.mean()
    return {"mean": diff.mean(),
            "sem": diff.std(ddof=1) / np.sqrt(len(diff)),
            "p": wilcoxon(by_split.to_numpy()).pvalue,
            "n": len(diff)}


def per_pair_errors(pair_dir: str, single_dir: str) -> pd.DataFrame:
    """One row per in-range test pair and split, with each mode's absolute error."""
    peptides = pd.read_csv(_REPO_ROOT / "data/CycPeptMPDB-4D_7sources.csv")
    pampa = dict(zip(peptides.CycPeptMPDB_ID.astype(int), peptides.PAMPA_norm.astype(float)))
    rows = []
    for split_k in range(10):
        pairs = pd.read_pickle(_EXPERIMENTS / pair_dir / f"split{split_k}/run_0/per_pair_predictions.pkl")
        pairs = pairs[(pairs.regime == _REGIME) & (pairs.dis <= 3)]
        clipped = (np.asarray(clipped_endpoint_mask(pairs.id_i.map(pampa)))
                   | np.asarray(clipped_endpoint_mask(pairs.id_j.map(pampa))))
        pairs = pairs[~clipped]
        truth = pairs.delta_y_true.to_numpy(float)
        train = set(peptides.loc[peptides[f"strat_split_{split_k}"] == "train",
                                 "CycPeptMPDB_ID"].astype(int))
        preds = pd.read_csv(_EXPERIMENTS / single_dir / f"split{split_k}/run_0/per_peptide_predictions.csv")
        pcol = [c for c in preds.columns if "pred" in c.lower()][0]
        icol = "pid" if "pid" in preds.columns else "CycPeptMPDB_ID"
        d_single = y_to_delta_y(dict(zip(preds[icol].astype(int), preds[pcol].astype(float))),
                                pairs, _REGIME, pampa, train)
        rows.append(pd.DataFrame({
            "split": split_k, "dis": pairs.dis.to_numpy(),
            "type": pairs.type.to_numpy(), "source": pairs.source.to_numpy(),
            "abs_dy": np.abs(truth) * _LOG,
            "err_single": np.abs(d_single - truth) * _LOG,
            "err_pair": np.abs(pairs.delta_y_pred.to_numpy(float) - truth) * _LOG}))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    for directory in (_REPO_ROOT / "manuscript" / "figures", _REPO_ROOT / "figs"):
        build_figure(directory / "fig4_distance_and_axis.png",
                     directory / "fig4_distance_and_axis.pdf")
