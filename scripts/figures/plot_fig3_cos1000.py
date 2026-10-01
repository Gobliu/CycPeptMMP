"""figs/plot_fig3.py — Figure 3: Raw Performance Comparison (Single vs. Pair) & Dataset Scaling Staircase Advantage.

Nature Machine Intelligence (NMI) Compliant Layout:
- Panel a (Top): MAE (Single Mode vs. Pair Mode) across the 7 literature source subsets,
  demonstrating statistically significant baseline error reductions on small/dense series.
- Panel b (Bottom): Multi-Backbone Advantage (Option B: Pooled Mean Staircase Bar + 4 GNN Scatter Points),
  illustrating the decaying advantage from small/dense boutique datasets to massive libraries.

Saves:
- figs/fig3.png (300 DPI)
- figs/fig3.pdf (Vector)
"""

import sys
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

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

# Okabe-Ito Color Palette
_COLOR_SINGLE = "#BDB8B2"   # warm grey
_COLOR_PAIR = "#F28E2B"     # warm orange
_COLOR_PAIR_LIGHT = "#CFEBE0"   # panel b fill only -- deliberately not the
                                # panel a orange, which would sit under the
                                # orange GIN-VN and AttentiveFP markers
_BACKBONE_INFO = [
    ("Chemprop",    "Chemprop (D-MPNN)", "#0072B2", "o", "pair_chemprop2d_7sources_h1024_cos1000",     "single_chemprop2d_7sources_h1024_cos1000"),
    ("GIN-VN",      "GIN-VN",            "#E69F00", "^", "pair_gin_vn_7sources_h1024_cos1000",         "single_gin_vn_7sources_h1024_cos1000"),
    ("AttentiveFP", "AttentiveFP",       "#D55E00", "D", "pair_attentivefp_lr3e4_7sources_h1024_cos1000", "single_attentivefp_lr3e4_7sources_h1024_cos1000"),
    ("GraphGPS",    "GraphGPS",          "#009E73", "s", "pair_graphgps_lr3e4_7sources_h1024_cos1000", "single_graphgps_lr3e4_7sources_h1024_cos1000"),
    ("PNA",         "PNA",               "#CC79A7", "v", "pair_pna_7sources_h1024_cos1000",             "single_pna_7sources_h1024_cos1000"),
]

# 7 sources metadata: key -> (short_label, n_str, e_str)
_SOURCES = [
    ("taechalertpaisarn", "Taechalert.", "50",   "885"),
    ("naylor",            "Naylor",      "54",   "602"),
    ("wang",              "Wang",        "62",   "173"),
    ("faris",             "Faris",       "234",  "4.4k"),
    ("furukawa",          "Furukawa",    "670",  "108k"),
    ("kelly",             "Kelly",       "1.4k", "59k"),
    ("townsend",          "Townsend",    "3.0k", "151k"),
]

def load_data(regime: str):
    records = []
    for short_b, full_b, col, mark, p_dir, s_dir in _BACKBONE_INFO:
        df_p = pd.read_csv(_REPO_ROOT / 'experiments' / p_dir / 'perf_metrics.csv')
        df_s = pd.read_csv(_REPO_ROOT / 'experiments' / s_dir / 'perf_metrics.csv')
        merged = pd.merge(
            df_s, df_p,
            on=['split', 'level', 'regime', 'group', 'source', 'subset', 'bucket'],
            suffixes=('_single', '_pair')
        )
        merged['backbone'] = short_b
        records.append(merged)
    all_df = pd.concat(records, ignore_index=True)
    return all_df[(all_df['level'] == 'delta') & (all_df['regime'] == regime)
                  & (all_df['subset'] == 'all') & (all_df['bucket'] == 'in_range')]

def build_figure(regime: str, regime_label: str, out_png: pathlib.Path, out_pdf: pathlib.Path):
    df_r2 = load_data(regime)

    # 7.2 in width (183 mm), 5.9 in height (150 mm)
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(8.2, 6.9), dpi=300,
                                     gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.35,
                                                  "left": 0.080, "right": 0.980, "top": 0.940, "bottom": 0.10})

    x = np.arange(len(_SOURCES))
    bar_width = 0.34

    # -------------------------------------------------------------------------
    # Panel a: Raw R2 MAE Comparison (Single Mode vs. Pair Mode by Source)
    # -------------------------------------------------------------------------
    s_means, s_sems = [], []
    p_means, p_sems = [], []
    
    # Average the four backbones within a split first, so the bar is the macro
    # mean over backbones and the error bar is the spread over the 10 splits --
    # the convention of Table 2. Pooling all backbone x split values instead
    # would treat the four backbones on one split as independent samples.
    for src_k, _, _, _ in _SOURCES:
        by_split = df_r2[df_r2['source'] == src_k].groupby('split')[['mae_single', 'mae_pair']].mean() * 2.0
        s_means.append(by_split['mae_single'].mean())
        s_sems.append(by_split['mae_single'].std() / np.sqrt(len(by_split)))
        p_means.append(by_split['mae_pair'].mean())
        p_sems.append(by_split['mae_pair'].std() / np.sqrt(len(by_split)))

    # Plot Side-by-Side Bars in Panel a
    ax_a.bar(x - bar_width/2, s_means, width=bar_width, yerr=s_sems, color=_COLOR_SINGLE,
             edgecolor="#333333", linewidth=0.8, capsize=2.5, error_kw=dict(lw=0.8, capthick=0.8),
             label="Single Mode", zorder=2)
    ax_a.bar(x + bar_width/2, p_means, width=bar_width, yerr=p_sems, color=_COLOR_PAIR,
             edgecolor="#111111", linewidth=0.8, capsize=2.5, error_kw=dict(lw=0.8, capthick=0.8),
             label="Pair Mode", zorder=2)

    # Significance stars: two-sided paired Wilcoxon signed-rank test over the 10
    # splits, as in Table 2. Blue marks a win for pair mode and grey one for
    # single mode, so a loss is as visible as a win.
    for i, (src_k, _, _, _) in enumerate(_SOURCES):
        by_split = df_r2[df_r2['source'] == src_k].groupby('split')[['mae_single', 'mae_pair']].mean()
        _, p_val = stats.wilcoxon(by_split['mae_single'] - by_split['mae_pair'])

        y_max = max(s_means[i] + s_sems[i], p_means[i] + p_sems[i]) + 0.025
        if p_val < 0.001:
            sig = "***"
        elif p_val < 0.01:
            sig = "**"
        elif p_val < 0.05:
            sig = "*"
        else:
            sig = "ns"

        if sig != "ns":
            colour = _COLOR_PAIR if s_means[i] > p_means[i] else "#8A817A"
            ax_a.text(x[i], y_max, sig, ha="center", va="bottom", fontsize=10.0,
                      fontweight="bold", color=colour)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"{lbl}" for _, lbl, _, _ in _SOURCES], fontsize=9.0, fontweight="bold")
    ax_a.set_ylabel(r"MAE ($\log P_{\mathrm{app}}$)", fontsize=11.0, fontweight="bold", labelpad=1)
    ax_a.text(-0.06, 1.07, "a", transform=ax_a.transAxes, fontsize=13.0, fontweight="bold", va="top")
    ax_a.set_title(f"Lead-Optimization Performance by Literature Source ({regime_label} Test MAE)",
                   fontsize=10.5, fontweight="bold", loc="center", pad=8)
    # Headroom above the tallest bar for the significance stars and the legend.
    a_top = _round_up(max(m + s for m, s in zip(s_means, s_sems)) * 1.15, 0.05)
    ax_a.set_ylim(0.00, a_top)
    ax_a.set_yticks(np.round(np.arange(0.0, a_top, 0.10), 2))
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)

    for spine in ["top", "bottom", "left", "right"]:
        ax_a.spines[spine].set_visible(True)
        ax_a.spines[spine].set_color("#333333")
        ax_a.spines[spine].set_linewidth(0.8)
    ax_a.tick_params(direction="out", length=3.0, width=0.8, color="#333333")

    # -------------------------------------------------------------------------
    # Panel b: Option B — Pooled Mean Staircase Bar + 4-Backbone Scatter
    # -------------------------------------------------------------------------
    pooled_gains, pooled_sems = [], []
    bb_gain_matrix = {short_b: [] for short_b, _, _, _, _, _ in _BACKBONE_INFO}

    for src_k, _, _, _ in _SOURCES:
        sub = df_r2[df_r2['source'] == src_k]
        by_split = sub.groupby('split')[['mae_single', 'mae_pair']].mean() * 2.0
        diffs = by_split['mae_single'] - by_split['mae_pair']
        pooled_gains.append(diffs.mean())
        pooled_sems.append(diffs.std() / np.sqrt(len(diffs)))

        for short_b, _, _, _, _, _ in _BACKBONE_INFO:
            b_sub = sub[sub['backbone'] == short_b]
            b_diff = (b_sub['mae_single'] - b_sub['mae_pair']) * 2.0
            bb_gain_matrix[short_b].append(b_diff.mean())

    ax_b.axhline(0.0, color="#222222", linestyle="--", lw=0.9, zorder=2)

    # 1. Background Staircase Bar for Pooled Mean Gain
    bar_cols = [_COLOR_PAIR_LIGHT if g > 0 else "#EDEDED" for g in pooled_gains]
    ax_b.bar(x, pooled_gains, width=0.48, yerr=pooled_sems, color=bar_cols,
             edgecolor="#444444", linewidth=0.8, capsize=2.5, error_kw=dict(lw=0.8, capthick=0.8),
             zorder=2, label="Backbone mean")

    # 2. Overlaid individual backbone jitter points
    # Spread the per-backbone points evenly about the bar centre, derived from the
    # backbone count so adding one cannot run off the end of a fixed list.
    _span = 0.30
    _n = len(_BACKBONE_INFO)
    jitter_offsets = [-_span / 2 + _span * i / (_n - 1) for i in range(_n)] if _n > 1 else [0.0]
    for idx, (short_b, full_b, col, mark, _, _) in enumerate(_BACKBONE_INFO):
        g_vals = bb_gain_matrix[short_b]
        x_jitter = x + jitter_offsets[idx]
        ax_b.scatter(x_jitter, g_vals, color=col, marker=mark, s=38, edgecolors="#111111",
                     linewidths=0.7, zorder=5, label=f"{full_b}")

    # X-axis 3-tier clean labels: Name / N=peptides / E=edges
    # Source name only. The N and E fields in _SOURCES are whole-source totals
    # (every peptide, every graph edge across R1/R2/R3), so printing them under a
    # panel that plots R2_test alone invited reading them as this panel's sample
    # size. They stay in _SOURCES for reference but are not drawn.
    x_tick_labels = [lbl for _, lbl, _, _ in _SOURCES]

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(x_tick_labels, fontsize=9.0, fontweight="bold", linespacing=1.15)
    ax_b.set_ylabel(r"Pair Mode Gain $\Delta\mathrm{MAE}$ ($\log P_{\mathrm{app}}$)",
                    fontsize=11.0, fontweight="bold", labelpad=1)
    ax_b.text(-0.06, 1.07, "b", transform=ax_b.transAxes, fontsize=13.0, fontweight="bold", va="top")
    ax_b.set_title(r"Multi-Backbone Pair Mode Advantage Across Literature Subsets ($\Delta\mathrm{MAE}$)",
                   fontsize=10.5, fontweight="bold", loc="center", pad=9)
    
    # Limits follow the data: every backbone marker and error bar stays inside the
    # frame, with extra headroom on top for the legend.
    drawn = [g for vals in bb_gain_matrix.values() for g in vals]
    drawn += [g + s for g, s in zip(pooled_gains, pooled_sems)]
    drawn += [g - s for g, s in zip(pooled_gains, pooled_sems)]
    b_bottom = -_round_up(-min(drawn) * 1.04, 0.05)
    b_top = _round_up(max(drawn) * 1.60, 0.05)
    ax_b.set_ylim(b_bottom, b_top)
    ticks = np.round(np.arange(b_bottom, b_top, 0.05), 2)
    ax_b.set_yticks(ticks)
    ax_b.set_yticklabels([f"{t:+.2f}".replace("+0.00", "0.00") for t in ticks], fontsize=8.5)
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax_b.set_axisbelow(True)

    # Legend for Panel B
    ax_b.legend(loc="upper right", ncol=3, frameon=True, facecolor="white",
                edgecolor="#cccccc", fontsize=8.5, handletextpad=0.2, columnspacing=0.8)

    for spine in ["top", "bottom", "left", "right"]:
        ax_b.spines[spine].set_visible(True)
        ax_b.spines[spine].set_color("#333333")
        ax_b.spines[spine].set_linewidth(0.8)
    ax_b.tick_params(direction="out", length=3.0, width=0.8, color="#333333")

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Generated Figure 3 (Option B Implemented) ->\n  PNG: {out_png}\n  PDF: {out_pdf}")

def _round_up(value: float, step: float) -> float:
    """Smallest multiple of ``step`` at or above ``value``."""
    return float(np.ceil(value / step) * step)


if __name__ == "__main__":
    # Both directories, as plot_fig5.py does: main.tex includes
    # manuscript/figures/, so writing only to figs/ leaves the compiled
    # manuscript showing a stale figure with no visible error.
    OUT_DIRS = [_REPO_ROOT / "figs", _REPO_ROOT / "manuscript" / "figures"]
    # One entry per regime: perf_metrics label, axis/title label, file stem.
    REGIMES = [
        ("R2_test", r"$R_2$", "fig3_cos1000"),
        ("R3_test", r"$R_3$", "fig4_r3_cos1000"),
    ]
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        for regime, regime_label, stem in REGIMES:
            build_figure(
                regime=regime,
                regime_label=regime_label,
                out_png=out_dir / f"{stem}.png",
                out_pdf=out_dir / f"{stem}.pdf",
            )
