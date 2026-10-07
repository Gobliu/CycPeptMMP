"""Direction-only accuracy against the true difference, on censored pairs.

Covers the four sources below 1,000 peptides and the out-of-range
R2_test pairs only -- those with at least one endpoint at an assay bound.
Every such pair already clears the decisiveness threshold: load_edge_pools
drops clipped edges with |dy| <= 0.42 log Papp when it builds the pools, so
the smallest true difference here is 0.424 and the median is 2.21.

Accuracy is direction only: the predicted shift has the same sign as the true
one. A prediction inside the noise dead zone still counts as correct, which is
the looser of the two rules -- the strict rule also demands |pred| > 0.42.

The curve answers where the two modes separate. Both are near chance at the
smallest differences and saturate above about 2 log Papp, so any advantage has
to come from the lower bins, which hold a quarter of the pairs.

One panel per backbone, all on one y axis so the levels compare directly.
Error bars are the standard error of the ten per-split accuracies.

Saves manuscript/figures/sfig_censored_accuracy_by_delta.{png,pdf} and the same
under figs/.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "figures"))

from plot_fig3_cos1000 import _BACKBONE_INFO  # noqa: E402
from src.loaders import clipped_endpoint_mask  # noqa: E402
from src.metrics.performance_metrics import y_to_delta_y  # noqa: E402

_EXPERIMENTS = _REPO_ROOT / "experiments"
_REGIME = "R2_test"
_LOG = 2.0                                     # PAMPA_norm -> log Papp
_SMALL_SOURCES = ["taechalertpaisarn", "naylor", "faris", "furukawa"]
_EDGES = np.array([0.42, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.3])  # log Papp
_SINGLE_COLOUR = "#D55E00"
_PAIR_COLOUR = "#0072B2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 9.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.0,
})


def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path) -> None:
    """One panel per backbone, single against pair, sharing one y axis."""
    errors = {name: censored_pair_errors(pair_dir, single_dir)
              for name, _, _, _, pair_dir, single_dir in _BACKBONE_INFO}
    bins = list(zip(_EDGES[:-1], _EDGES[1:]))
    centres = (_EDGES[:-1] + _EDGES[1:]) / 2

    # 6.3 in is \textwidth on A4 with 2.5 cm margins, so the figure is printed 1:1
    # and the 8 pt tick labels stay 8 pt. Five panels in one row at that width
    # leave 1.15 in each, too narrow for the x labels, hence 2 x 3.
    fig, grid = plt.subplots(2, 3, figsize=(6.3, 4.3), sharey=True,
                             layout="constrained")
    axes, spare = grid.ravel()[:len(_BACKBONE_INFO)], grid.ravel()[-1]
    for ax, (name, full, _, _, _, _) in zip(axes, _BACKBONE_INFO):
        for mode, colour, marker, face, label in (
                ("single", _SINGLE_COLOUR, "o", "white", "single mode"),
                ("pair", _PAIR_COLOUR, "s", _PAIR_COLOUR, "pair mode")):
            cells = [accuracy(errors[name], mode, lo, hi) for lo, hi in bins]
            ax.errorbar(centres, [c["mean"] for c in cells],
                        yerr=[c["sem"] for c in cells], color=colour, marker=marker,
                        markersize=5.0, linewidth=1.5, markerfacecolor=face,
                        markeredgecolor=colour, markeredgewidth=1.0, capsize=0.0,
                        elinewidth=1.0, zorder=5, label=label)
        ax.set_title(full, fontsize=9.0, pad=4, color="#333333")
        ticks = np.arange(0.5, 3.3, 0.5)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.1f}" for t in ticks], fontsize=8.0)
        ax.set_xlim(_EDGES[0] - 0.15, _EDGES[-1] + 0.15)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    spare.axis("off")
    spare.legend(handles, labels, frameon=False, loc="center", handlelength=1.6,
                 labelspacing=0.5, borderpad=0.2, numpoints=1, fontsize=9.0)
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("direction-only accuracy (%)", fontsize=9.0)
    counts = ", ".join(f"{c['n'] // 10:,}" for c in
                       [accuracy(errors[_BACKBONE_INFO[0][0]], "pair", lo, hi)
                        for lo, hi in bins])
    fig.supxlabel(r"true $|\Delta y|$  (log $P_{\mathrm{app}}$)", fontsize=9.5)
    print(f"pairs per split by bin: {counts}")
    for path in (out_png, out_pdf):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_pdf}")


def accuracy(errors: pd.DataFrame, mode: str, low: float, high: float) -> dict:
    """Pooled direction-only accuracy in one |dy| bin."""
    cell = errors[(errors.abs_dy >= low) & (errors.abs_dy < high)]
    correct = np.sign(cell[mode]) == np.sign(cell.true)
    by_split = 100 * correct.groupby(cell.split).mean()
    return {"mean": 100 * correct.mean(),
            "sem": by_split.std(ddof=1) / np.sqrt(len(by_split)),
            "n": len(cell)}


def censored_pair_errors(pair_dir: str, single_dir: str) -> pd.DataFrame:
    """One row per out-of-range test pair and split, with both modes' delta."""
    peptides = pd.read_csv(_REPO_ROOT / "data/CycPeptMPDB-4D_7sources.csv")
    pampa = dict(zip(peptides.CycPeptMPDB_ID.astype(int), peptides.PAMPA_norm.astype(float)))
    rows = []
    for split_k in range(10):
        pairs = pd.read_pickle(
            _EXPERIMENTS / pair_dir / f"split{split_k}/run_0/per_pair_predictions.pkl")
        pairs = pairs[(pairs.regime == _REGIME) & pairs.source.isin(_SMALL_SOURCES)]
        clipped = (np.asarray(clipped_endpoint_mask(pairs.id_i.map(pampa)))
                   | np.asarray(clipped_endpoint_mask(pairs.id_j.map(pampa))))
        pairs = pairs[clipped]
        train = set(peptides.loc[peptides[f"strat_split_{split_k}"] == "train",
                                 "CycPeptMPDB_ID"].astype(int))
        preds = pd.read_csv(
            _EXPERIMENTS / single_dir / f"split{split_k}/run_0/per_peptide_predictions.csv")
        pcol = [c for c in preds.columns if "pred" in c.lower()][0]
        icol = "pid" if "pid" in preds.columns else "CycPeptMPDB_ID"
        d_single = y_to_delta_y(dict(zip(preds[icol].astype(int), preds[pcol].astype(float))),
                                pairs, _REGIME, pampa, train)
        truth = pairs.delta_y_true.to_numpy(float)
        rows.append(pd.DataFrame({
            "split": split_k, "source": pairs.source.to_numpy(),
            "true": truth, "abs_dy": np.abs(truth) * _LOG,
            "single": d_single, "pair": pairs.delta_y_pred.to_numpy(float)}))
    return pd.concat(rows, ignore_index=True)


def _style(ax) -> None:
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.8)
    ax.tick_params(direction="out", length=3.0, width=0.8, color="#333333")
    ax.tick_params(which="minor", direction="out", length=1.8, width=0.7, color="#333333")


if __name__ == "__main__":
    for directory in (_REPO_ROOT / "manuscript" / "figures", _REPO_ROOT / "figs"):
        build_figure(directory / "sfig_censored_accuracy_by_delta.png",
                     directory / "sfig_censored_accuracy_by_delta.pdf")
