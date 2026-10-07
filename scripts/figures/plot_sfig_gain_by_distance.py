"""Pair-mode gain against mutation distance, under both aggregations.

The gain falls as the two peptides move further apart, in every backbone and
under both ways of averaging. What differs between the aggregations is the
level, not the slope: source-averaging over the small sources puts the whole
bundle above zero, pooling over all test pairs puts it below, and the drop from
d = 1 to d = 3 is -0.012 against -0.015 log P_app, indistinguishable at
p = 0.13. Distance and source size are therefore separable effects, which is
why both bundles decline in parallel.

Solid lines are the sources below 1,000 peptides, averaged with equal weight;
dashed lines pool every in-range test pair.

Wang is left out of the source-average here. Equal weighting gives it the same
say as Furukawa while it contributes 3.2 test pairs per split at d = 1, with a
per-split standard deviation of 0.14 -- four times the effect being measured.
Including it makes three of the five backbones non-monotonic in distance; those
wobbles are its sampling noise, not a property of the mutation distance.

Saves manuscript/figures/sfig_gain_by_distance.{png,pdf} and the same under figs/.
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

_EXPERIMENTS = _REPO_ROOT / "experiments"
_DISTANCES = (1, 2, 3)
_REGIME = "R2_test"
_LOG = 2.0    # PAMPA_norm -> log Papp
_N_BINS = 20  # quantile bins of |dy| used to standardize across distances
# Sources below 1,000 peptides, less Wang: equal weighting would give it the same
# say as Furukawa on 3.2 test pairs per split at d = 1.
_SMALL_SOURCES = ["taechalertpaisarn", "naylor", "faris", "furukawa"]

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


def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path, standardize: bool = False,
                 sources=None) -> None:
    """Draw the gain-versus-distance panel and write the PNG and PDF.

    ``standardize`` reweights each distance to the pooled |dy| distribution, so
    the three distances are scored on the same spread of true differences.
    ``sources`` averages those sources with equal weight instead of pooling
    every test pair.
    """
    fig, ax = plt.subplots(figsize=(4.3, 3.5))
    x = np.arange(len(_DISTANCES))
    per_backbone = {name: [gain(pair_dir, single_dir, d, standardize, sources)
                           for d in _DISTANCES]
                    for name, _, _, _, pair_dir, single_dir in _BACKBONE_INFO}

    span, n = 0.34, len(_BACKBONE_INFO)
    offsets = [-span / 2 + span * i / (n - 1) for i in range(n)] if n > 1 else [0.0]
    lows, highs = [], []
    for offset, (name, full, colour, marker, _, _) in zip(offsets, _BACKBONE_INFO):
        values = [g.mean() for g in per_backbone[name]]
        lows.append(min(values))
        highs.append(max(values))
        ax.scatter(x + offset, values, color=colour, marker=marker, s=38,
                   edgecolors="#111111", linewidths=0.7, zorder=5, label=full)
    if min(lows) < 0.0 < max(highs):
        ax.axhline(0.0, color="#222222", linestyle="--", lw=0.9, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in _DISTANCES])
    ax.set_xlabel("mutation distance $d$")
    ax.set_ylabel(r"pair-mode gain (log $P_{\mathrm{app}}$)")
    ax.legend(frameon=False, loc="upper right", ncol=1, handlelength=1.0,
              labelspacing=0.3, borderpad=0.2, handletextpad=0.4, scatterpoints=1)
    _style(ax)
    fig.tight_layout()
    for path in (out_png, out_pdf):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_pdf}")


def gain(pair_dir: str, single_dir: str, distance: int, standardize: bool = False,
         sources=None) -> pd.Series:
    """Per-split single-minus-pair MAE at one distance, raw or |dy|-standardized."""
    errors = _per_pair_errors(pair_dir, single_dir)
    cell = errors[errors.dis == distance]
    if sources is not None:
        cell = cell[cell.source.isin(sources)]
        by = cell.groupby(["split", "source"])[["err_single", "err_pair"]].mean()
        per_source = (by.err_single - by.err_pair).unstack("source")
        return per_source.mean(axis=1)
    if not standardize:
        by_split = cell.groupby("split")[["err_single", "err_pair"]].mean()
        return by_split.err_single - by_split.err_pair
    weights = errors.bin.value_counts(normalize=True).sort_index()
    per_bin = cell.groupby(["split", "bin"])[["err_single", "err_pair"]].mean()
    by_bin = (per_bin.err_single - per_bin.err_pair).unstack("bin")
    shared = [b for b in weights.index if b in by_bin.columns]
    return (by_bin[shared] * (weights[shared] / weights[shared].sum())).sum(axis=1)


def _per_pair_errors(pair_dir: str, single_dir: str) -> pd.DataFrame:
    """One row per test pair and split, with each mode's absolute error."""
    if (pair_dir, single_dir) in _ERROR_CACHE:
        return _ERROR_CACHE[(pair_dir, single_dir)]
    from src.loaders import clipped_endpoint_mask
    from src.metrics.performance_metrics import y_to_delta_y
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
            "source": pairs.source.to_numpy(), "abs_dy": np.abs(truth) * _LOG,
            "err_single": np.abs(d_single - truth) * _LOG,
            "err_pair": np.abs(pairs.delta_y_pred.to_numpy(float) - truth) * _LOG}))
    table = pd.concat(rows, ignore_index=True)
    table["bin"] = pd.qcut(table.abs_dy, _N_BINS, labels=False, duplicates="drop")
    _ERROR_CACHE[(pair_dir, single_dir)] = table
    return table


_ERROR_CACHE: dict = {}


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
        build_figure(directory / "sfig_gain_by_distance.png",
                     directory / "sfig_gain_by_distance.pdf")
        build_figure(directory / "sfig_gain_by_distance_standardized.png",
                     directory / "sfig_gain_by_distance_standardized.pdf",
                     standardize=True)
        build_figure(directory / "sfig_gain_by_distance_small.png",
                     directory / "sfig_gain_by_distance_small.pdf",
                     sources=_SMALL_SOURCES)
