"""Pair-mode gain on each mutation axis at d = 1, over the small sources.

Restricting to single-step edits isolates one chemical transformation per pair,
so the four axes read as four transformations rather than as a mixture. Every
in-range test pair counts once, pooled over the ten splits, and the error bar
is the standard error over pairs.

This is the per-axis resolution of the All test pairs row of
``tab:single_vs_pair_summary``, so single mode leads on three of the four axes
for the same reason it leads there. The axes are not evenly spread across
sources -- sidechain swaps are 91% Furukawa, N-methylation 96% Kelly plus
Townsend, mainchain swaps 96% Townsend -- so the ordering reflects which
library each transformation lives in as much as the chemistry of the
transformation itself.

Mainchain swaps are matched on two labels. ``classify_edge_change_type`` was
renamed from ``peptoid`` to ``mainchain`` in late September 2026, and
``per_pair_predictions.pkl`` stores whatever the name was at inference time:
Chemprop, GIN-VN and GraphGPS say ``peptoid``, AttentiveFP and PNA say
``mainchain``, for the same 404 pairs. Matching one name alone drops three
backbones or two without erroring. perf_metrics.csv is unaffected, because
main_perf.py reclassifies from ``events`` on every run.

Saves manuscript/figures/sfig_axis_difficulty.{png,pdf} and the same under figs/.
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
_REGIME = "R2_test"
_LOG = 2.0
# subset key -> axis label, ordered easiest to hardest. Labels follow
# ``plot_fig1.py``'s ``_AXIS_LABELS`` so the four axes read the same everywhere.
_AXES = [
    (("sidechain",),             "Sidechain swap"),
    (("stereo",),                "D/L flip"),
    (("methyl",),                "$N$-methylation"),
    (("mainchain", "peptoid"),   "Mainchain swap"),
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
    """Draw the per-axis gain scatter and write the PNG and PDF."""
    stats_by_backbone = {name: [pooled_gain(pair_dir, single_dir, axis)
                                for axis, _ in _AXES]
                         for name, _, _, _, pair_dir, single_dir in _BACKBONE_INFO}
    first = stats_by_backbone[_BACKBONE_INFO[0][0]]

    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    x = np.arange(len(_AXES))
    span, n = 0.34, len(_BACKBONE_INFO)
    offsets = [-span / 2 + span * i / (n - 1) for i in range(n)] if n > 1 else [0.0]
    for offset, (name, full, colour, marker, _, _) in zip(offsets, _BACKBONE_INFO):
        cells = stats_by_backbone[name]
        ax.errorbar(x + offset, [c["mean"] for c in cells], yerr=[c["sem"] for c in cells],
                    color=colour, marker=marker, markersize=6.0, linestyle="none",
                    markeredgecolor="#111111", markeredgewidth=0.7, capsize=2.0,
                    capthick=0.9, elinewidth=0.9, zorder=5, label=full)
    ax.axhline(0.0, color="#222222", linestyle="--", lw=0.9, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{label}\n({c['n']:,} pairs)" for (_, label), c in zip(_AXES, first)],
                       linespacing=1.3)
    ax.set_ylabel(r"pair-mode gain (log $P_{\mathrm{app}}$)")
    ax.set_xlim(-0.5, len(_AXES) - 0.5)
    ax.legend(frameon=False, loc="upper right", ncol=1, handlelength=1.0,
              labelspacing=0.3, borderpad=0.2, handletextpad=0.4, numpoints=1)
    _style(ax)
    fig.tight_layout()
    for path in (out_png, out_pdf):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_png}\nsaved {out_pdf}")


def pooled_gain(pair_dir: str, single_dir: str, axis: tuple[str, ...]) -> dict:
    """Mean and standard error of single-minus-pair error over every pooled pair."""
    from src.loaders import clipped_endpoint_mask
    from src.metrics.performance_metrics import y_to_delta_y
    peptides = pd.read_csv(_REPO_ROOT / "data/CycPeptMPDB-4D_7sources.csv")
    pampa = dict(zip(peptides.CycPeptMPDB_ID.astype(int), peptides.PAMPA_norm.astype(float)))
    diffs = []
    for split_k in range(10):
        pairs = pd.read_pickle(_EXPERIMENTS / pair_dir / f"split{split_k}/run_0/per_pair_predictions.pkl")
        pairs = pairs[(pairs.regime == _REGIME) & (pairs.dis == 1) & (pairs.type.isin(axis))]
        clipped = (np.asarray(clipped_endpoint_mask(pairs.id_i.map(pampa)))
                   | np.asarray(clipped_endpoint_mask(pairs.id_j.map(pampa))))
        pairs = pairs[~clipped]
        if pairs.empty:
            continue
        truth = pairs.delta_y_true.to_numpy(float)
        train = set(peptides.loc[peptides[f"strat_split_{split_k}"] == "train",
                                 "CycPeptMPDB_ID"].astype(int))
        preds = pd.read_csv(_EXPERIMENTS / single_dir / f"split{split_k}/run_0/per_peptide_predictions.csv")
        pcol = [c for c in preds.columns if "pred" in c.lower()][0]
        icol = "pid" if "pid" in preds.columns else "CycPeptMPDB_ID"
        d_single = y_to_delta_y(dict(zip(preds[icol].astype(int), preds[pcol].astype(float))),
                                pairs, _REGIME, pampa, train)
        diffs.append((np.abs(d_single - truth)
                      - np.abs(pairs.delta_y_pred.to_numpy(float) - truth)) * _LOG)
    pooled = np.concatenate(diffs)
    return {"mean": pooled.mean(), "sem": pooled.std(ddof=1) / np.sqrt(len(pooled)),
            "n": len(pooled)}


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
