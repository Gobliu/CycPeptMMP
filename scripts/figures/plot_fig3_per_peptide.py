"""Figure 3, per-peptide version: single versus pair error by source.

Same two-panel layout as ``plot_fig3.py``, with two changes. The metric is the
per-peptide error on in-range test peptides (the ``y`` level), which is what
Table 3 of the manuscript reports, instead of the per-edge Delta_y error of the
earlier figure. The runs are the matched four-backbone benchmark with readout
width 1024 and a 1000-epoch cosine.

  panel a   mean MAE per source, single beside pair, averaged over the four
            backbones; a star marks a paired Wilcoxon over the 10 splits on the
            backbone-averaged error.
  panel b   pair-mode gain (single minus pair) per source: a bar for the mean
            over the four backbones, with one point per backbone on top.

Sources run smallest to largest, matching Table 1 and Table 3. All numbers are
in log P_app units: PAMPA_norm errors times two.
"""

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 7.5,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
})

# Wong / Okabe-Ito palette
_COLOR_SINGLE = "#B0B0B0"
_COLOR_PAIR = "#0072B2"
_COLOR_PAIR_LIGHT = "#D8E6F8"

# short label, marker colour, marker, pair run, single run
_BACKBONES = [
    ("Chemprop (D-MPNN)", "#0072B2", "o",
     "pair_chemprop2d_7sources_h1024_cos1000", "single_chemprop2d_7sources_h1024_cos1000"),
    ("GIN-VN", "#E69F00", "^",
     "pair_gin_vn_7sources_h1024_cos1000", "single_gin_vn_7sources_h1024_cos1000"),
    ("GraphGPS", "#009E73", "s",
     "pair_graphgps_lr3e4_7sources_h1024_cos1000", "single_graphgps_lr3e4_7sources_h1024_cos1000"),
    ("AttentiveFP", "#D55E00", "D",
     "pair_attentivefp_7sources_h1024_cos1000", "single_attentivefp_7sources_h1024_cos1000"),
]

# perf_metrics key, axis label, peptide nodes, MMP edges (Table 1), smallest first
_SOURCES = [
    ("taechalertpaisarn", "Taechalert.", "50",   "885"),
    ("naylor",            "Naylor",      "54",   "602"),
    ("wang",              "Wang",        "62",   "173"),
    ("faris",             "Faris",       "234",  "4.4k"),
    ("furukawa",          "Furukawa",    "670",  "108k"),
    ("kelly",             "Kelly",       "1.4k", "59k"),
    ("townsend",          "Townsend",    "3.0k", "151k"),
]

_NORM_TO_LOGP = 2.0


def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path) -> None:
    """Draw both panels from the per-peptide test metrics and save them."""
    errors = per_peptide_errors()
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7.2, 5.9), dpi=300,
                                     gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.35,
                                                  "left": 0.080, "right": 0.980,
                                                  "top": 0.940, "bottom": 0.10})
    draw_error_panel(ax_a, errors)
    draw_gain_panel(ax_b, errors)

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"\nwrote\n  {out_png}\n  {out_pdf}")


def draw_error_panel(ax, errors: pd.DataFrame) -> None:
    """Panel a: single and pair MAE side by side, averaged over the backbones."""
    x = np.arange(len(_SOURCES))
    bar_width = 0.34
    single_mean, single_sem, pair_mean, pair_sem, stars = [], [], [], [], []

    print(f"{'source':>18s} {'single':>8s} {'pair':>8s} {'gain':>8s} {'p':>8s}")
    for key, label, _, _ in _SOURCES:
        by_split = errors[errors["source"] == key].groupby("split")[["single", "pair"]].mean()
        single_mean.append(by_split["single"].mean())
        pair_mean.append(by_split["pair"].mean())
        single_sem.append(by_split["single"].std() / np.sqrt(len(by_split)))
        pair_sem.append(by_split["pair"].std() / np.sqrt(len(by_split)))
        p_value = wilcoxon(by_split["single"], by_split["pair"]).pvalue
        stars.append(significance_star(p_value))
        print(f"{label:>18s} {single_mean[-1]:8.3f} {pair_mean[-1]:8.3f} "
              f"{single_mean[-1] - pair_mean[-1]:+8.3f} {p_value:8.4f}")

    ax.bar(x - bar_width / 2, single_mean, width=bar_width, yerr=single_sem, color=_COLOR_SINGLE,
           edgecolor="#333333", linewidth=0.8, capsize=2.5, error_kw=dict(lw=0.8, capthick=0.8),
           label="Single mode", zorder=2)
    ax.bar(x + bar_width / 2, pair_mean, width=bar_width, yerr=pair_sem, color=_COLOR_PAIR,
           edgecolor="#111111", linewidth=0.8, capsize=2.5, error_kw=dict(lw=0.8, capthick=0.8),
           label="Pair mode", zorder=2)

    for i, star in enumerate(stars):
        if star is None:
            continue
        top = max(single_mean[i] + single_sem[i], pair_mean[i] + pair_sem[i]) + 0.012
        better = _COLOR_PAIR if single_mean[i] > pair_mean[i] else "#444444"
        ax.text(x[i], top, star, ha="center", va="bottom", fontsize=8.0,
                fontweight="bold", color=better)

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label, _, _ in _SOURCES], fontsize=7.2, fontweight="bold")
    ax.set_ylabel(r"Per-peptide MAE ($\log P_{\mathrm{app}}$)", fontsize=8.0,
                  fontweight="bold", labelpad=6)
    ax.text(-0.06, 1.07, "a", transform=ax.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax.set_title("Per-peptide test error by source, averaged over four backbones",
                 fontsize=8.5, fontweight="bold", loc="left", pad=8)
    ax.set_ylim(0.00, 0.58)
    ax.set_yticks([0.00, 0.10, 0.20, 0.30, 0.40, 0.50])
    style_axes(ax)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white",
              edgecolor="#cccccc", fontsize=6.8)


def draw_gain_panel(ax, errors: pd.DataFrame) -> None:
    """Panel b: pair-mode gain per source, mean bar with one point per backbone."""
    x = np.arange(len(_SOURCES))
    pooled_gain, pooled_sem = [], []
    per_backbone = {name: [] for name, _, _, _, _ in _BACKBONES}

    for key, _, _, _ in _SOURCES:
        rows = errors[errors["source"] == key]
        by_split = rows.groupby("split")[["single", "pair"]].mean()
        gains = by_split["single"] - by_split["pair"]
        pooled_gain.append(gains.mean())
        pooled_sem.append(gains.std() / np.sqrt(len(gains)))
        for name, _, _, _, _ in _BACKBONES:
            one = rows[rows["backbone"] == name]
            per_backbone[name].append((one["single"] - one["pair"]).mean())

    ax.axhline(0.0, color="#222222", linestyle="--", lw=0.9, zorder=2)
    ax.bar(x, pooled_gain, width=0.48, yerr=pooled_sem,
           color=[_COLOR_PAIR_LIGHT if g > 0 else "#EDEDED" for g in pooled_gain],
           edgecolor="#444444", linewidth=0.8, capsize=2.5,
           error_kw=dict(lw=0.8, capthick=0.8), zorder=2,
           label=r"Mean over backbones ($\pm\mathrm{SEM}$)")

    for offset, (name, color, marker, _, _) in zip([-0.15, -0.05, 0.05, 0.15], _BACKBONES):
        ax.scatter(x + offset, per_backbone[name], color=color, marker=marker, s=38,
                   edgecolors="#111111", linewidths=0.7, zorder=5, label=name)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{label}\n{n} peptides\n{e} pairs" for _, label, n, e in _SOURCES],
                       fontsize=6.8, fontweight="bold", linespacing=1.15)
    ax.set_ylabel(r"Pair-mode gain, single $-$ pair ($\log P_{\mathrm{app}}$)",
                  fontsize=8.0, fontweight="bold", labelpad=6)
    ax.text(-0.06, 1.07, "b", transform=ax.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax.set_title("Pair-mode gain by source, per backbone",
                 fontsize=8.5, fontweight="bold", loc="left", pad=9)
    ax.set_ylim(-0.060, 0.135)
    ax.set_yticks([-0.05, 0.00, 0.05, 0.10])
    ax.set_yticklabels(["-0.05", "0.00", "+0.05", "+0.10"], fontsize=6.8)
    style_axes(ax)
    ax.legend(loc="upper right", ncol=5, frameon=True, facecolor="white",
              edgecolor="#cccccc", fontsize=6.4, handletextpad=0.2, columnspacing=0.8)


def per_peptide_errors() -> pd.DataFrame:
    """One row per (backbone, split, source) with the single and pair MAE."""
    rows = []
    for name, _, _, pair_dir, single_dir in _BACKBONES:
        single = test_metrics(single_dir).rename(columns={"mae": "single"})
        pair = test_metrics(pair_dir).rename(columns={"mae": "pair"})
        merged = pd.merge(single, pair, on=["split", "source"])
        merged["backbone"] = name
        rows.append(merged)
    return pd.concat(rows, ignore_index=True)


def test_metrics(run_dir: str) -> pd.DataFrame:
    """In-range per-peptide test MAE per split and source, in log P_app units."""
    metrics = pd.read_csv(_REPO_ROOT / "experiments" / run_dir / "perf_metrics.csv")
    keep = ((metrics["level"] == "y") & (metrics["group"] == "test")
            & (metrics["bucket"] == "in_range") & (metrics["subset"] == "all"))
    table = metrics.loc[keep, ["split", "source", "mae"]].copy()
    table["mae"] *= _NORM_TO_LOGP
    return table


def significance_star(p_value: float):
    """Star string for a p-value, or None when the difference is not significant."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return None


def style_axes(ax) -> None:
    """Shared grid, spine and tick styling."""
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax.set_axisbelow(True)
    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(direction="out", length=3.0, width=0.8, color="#333333")


if __name__ == "__main__":
    FIGURE_STEM = "fig3_per_peptide"

    for out_dir in (_REPO_ROOT / "figs", _REPO_ROOT / "manuscript" / "figures"):
        build_figure(out_dir / f"{FIGURE_STEM}.png", out_dir / f"{FIGURE_STEM}.pdf")
