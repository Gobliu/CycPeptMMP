"""figs/plot_fig3.py — Figure 3: Raw Performance Comparison (Single vs. Pair) & Dataset Scaling Staircase Advantage.

Nature Machine Intelligence (NMI) Compliant Layout:
- Panel a (Top): Raw Physical MAE (Single Mode vs. Pair Mode) across the 7 literature source subsets,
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
    "font.size": 7.5,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
})

# Okabe-Ito Color Palette
_COLOR_SINGLE = "#888888"   # Slate Gray
_COLOR_PAIR = "#0072B2"     # Nature Blue
_COLOR_PAIR_LIGHT = "#D8E6F8"
_BACKBONE_INFO = [
    ("Chemprop",    "Chemprop (D-MPNN)", "#0072B2", "o", "pair_chemprop2d_7sources_h1024_cos1000",     "single_chemprop2d_7sources_h1024_cos1000"),
    ("GIN-VN",      "GIN-VN",            "#E69F00", "^", "pair_gin_vn_7sources_h1024_cos1000",         "single_gin_vn_7sources_h1024_cos1000"),
    ("GraphGPS",    "GraphGPS",          "#009E73", "s", "pair_graphgps_lr3e4_7sources_h1024_cos1000", "single_graphgps_lr3e4_7sources_h1024_cos1000"),
    ("AttentiveFP", "AttentiveFP",       "#D55E00", "D", "pair_attentivefp_7sources_h1024_cos1000",    "single_attentivefp_7sources_h1024_cos1000"),
]

# 7 sources metadata: key -> (short_label, n_str, e_str)
_SOURCES = [
    ("naylor",            "Naylor",      "54",   "602"),
    ("taechalertpaisarn", "Taechalert.", "50",   "885"),
    ("wang",              "Wang",        "62",   "173"),
    ("faris",             "Faris",       "234",  "4.4k"),
    ("furukawa",          "Furukawa",    "670",  "108k"),
    ("kelly",             "Kelly",       "1.4k", "59k"),
    ("townsend",          "Townsend",    "3.0k", "151k"),
]

def load_data():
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
    return all_df[(all_df['level'] == 'delta') & (all_df['regime'] == 'R2_test')
                  & (all_df['subset'] == 'all') & (all_df['bucket'] == 'in_range')]

def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path):
    df_r2 = load_data()
    
    # 7.2 in width (183 mm), 5.9 in height (150 mm)
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7.2, 5.9), dpi=300,
                                     gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.35,
                                                  "left": 0.080, "right": 0.980, "top": 0.940, "bottom": 0.10})

    x = np.arange(len(_SOURCES))
    bar_width = 0.34

    # -------------------------------------------------------------------------
    # Panel a: Raw R2 MAE Comparison (Single Mode vs. Pair Mode by Source)
    # -------------------------------------------------------------------------
    s_means, s_sems = [], []
    p_means, p_sems = [], []
    
    for src_k, _, _, _ in _SOURCES:
        sub = df_r2[df_r2['source'] == src_k]
        s_vals = sub['mae_single'] * 2.0
        p_vals = sub['mae_pair'] * 2.0
        s_means.append(s_vals.mean())
        s_sems.append(s_vals.std() / np.sqrt(len(s_vals)))
        p_means.append(p_vals.mean())
        p_sems.append(p_vals.std() / np.sqrt(len(p_vals)))

    # Plot Side-by-Side Bars in Panel a
    ax_a.bar(x - bar_width/2, s_means, width=bar_width, yerr=s_sems, color="#B0B0B0",
             edgecolor="#333333", linewidth=0.8, capsize=2.5, error_kw=dict(lw=0.8, capthick=0.8),
             label="Single Mode", zorder=2)
    ax_a.bar(x + bar_width/2, p_means, width=bar_width, yerr=p_sems, color=_COLOR_PAIR,
             edgecolor="#111111", linewidth=0.8, capsize=2.5, error_kw=dict(lw=0.8, capthick=0.8),
             label="Pair Mode (Ours)", zorder=2)

    # Statistical significance stars
    for i, (src_k, _, _, _) in enumerate(_SOURCES):
        sub = df_r2[df_r2['source'] == src_k]
        s_v = sub['mae_single'] * 2.0
        p_v = sub['mae_pair'] * 2.0
        _, p_val = stats.ttest_rel(s_v, p_v)
        
        y_max = max(s_means[i] + s_sems[i], p_means[i] + p_sems[i]) + 0.025
        if p_val < 0.001:
            sig = "***"
        elif p_val < 0.01:
            sig = "**"
        elif p_val < 0.05:
            sig = "*"
        else:
            sig = "ns"
            
        if sig != "ns" and s_means[i] > p_means[i]:
            ax_a.text(x[i], y_max, sig, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0072B2")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"{lbl}" for _, lbl, _, _ in _SOURCES], fontsize=7.2, fontweight="bold")
    ax_a.set_ylabel(r"Physical MAE ($\log P_{\mathrm{app}}$)", fontsize=8.0, fontweight="bold", labelpad=6)
    ax_a.text(-0.06, 1.07, "a", transform=ax_a.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax_a.set_title(r"Lead-Optimization Performance by Literature Source ($R_2$ Test MAE)",
                   fontsize=8.5, fontweight="bold", loc="left", pad=8)
    ax_a.set_ylim(0.00, 0.48)
    ax_a.set_yticks([0.00, 0.10, 0.20, 0.30, 0.40])
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=6.8)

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
        diffs = (sub['mae_single'] - sub['mae_pair']) * 2.0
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
             zorder=2, label=r"Pooled Mean Gain ($\pm\mathrm{SEM}$)")

    # 2. Overlaid individual backbone jitter points
    jitter_offsets = [-0.15, -0.05, 0.05, 0.15]
    for idx, (short_b, full_b, col, mark, _, _) in enumerate(_BACKBONE_INFO):
        g_vals = bb_gain_matrix[short_b]
        x_jitter = x + jitter_offsets[idx]
        ax_b.scatter(x_jitter, g_vals, color=col, marker=mark, s=38, edgecolors="#111111",
                     linewidths=0.7, zorder=5, label=f"{full_b}")

    # X-axis 3-tier clean labels: Name / N=peptides / E=edges
    x_tick_labels = [
        f"{lbl}\n$N={n_str}$\n$E={e_str}$" for _, lbl, n_str, e_str in _SOURCES
    ]

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(x_tick_labels, fontsize=6.8, fontweight="bold", linespacing=1.15)
    ax_b.set_ylabel(r"Pair Mode Gain $\Delta\mathrm{MAE}$ ($\log P_{\mathrm{app}}$)",
                    fontsize=8.0, fontweight="bold", labelpad=6)
    ax_b.text(-0.06, 1.07, "b", transform=ax_b.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax_b.set_title(r"Multi-Backbone Pair Mode Advantage Across Literature Subsets ($\Delta\mathrm{MAE}$)",
                   fontsize=8.5, fontweight="bold", loc="left", pad=9)
    
    ax_b.set_ylim(-0.060, 0.135)
    ax_b.set_yticks([-0.05, 0.00, 0.05, 0.10])
    ax_b.set_yticklabels(["-0.05", "0.00", "+0.05", "+0.10"], fontsize=6.8)
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax_b.set_axisbelow(True)

    # Legend for Panel B
    ax_b.legend(loc="upper right", ncol=5, frameon=True, facecolor="white",
                edgecolor="#cccccc", fontsize=6.4, handletextpad=0.2, columnspacing=0.8)

    for spine in ["top", "bottom", "left", "right"]:
        ax_b.spines[spine].set_visible(True)
        ax_b.spines[spine].set_color("#333333")
        ax_b.spines[spine].set_linewidth(0.8)
    ax_b.tick_params(direction="out", length=3.0, width=0.8, color="#333333")

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Generated Figure 3 (Option B Implemented) ->\n  PNG: {out_png}\n  PDF: {out_pdf}")

if __name__ == "__main__":
    out_dir = _REPO_ROOT / "figs"
    build_figure(
        out_png=out_dir / "fig3_cos1000.png",
        out_pdf=out_dir / "fig3_cos1000.pdf"
    )
