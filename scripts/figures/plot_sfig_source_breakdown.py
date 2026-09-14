"""figs/plot_sfig_source_breakdown.py — Standalone Supplementary Figure: Absolute & Relative Pair Gain by Source.

Generates a publication-grade standalone figure:
- Absolute Pair Gain (ΔMAE = MAE_Single - MAE_Pair) across 7 source subsets, pooled across all 4 GNN backbones (40 independent runs per source).
- Relative percentage gain (%) and statistical significance stars (**p < 0.01, *p < 0.05, ***p < 0.001) labeled above bars.

Saves:
- figs/sfig_source_breakdown.png (300 DPI)
- figs/sfig_source_breakdown.pdf (Vector)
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
})

_COLOR_SINGLE = "#888888"   # Slate Gray
_COLOR_PAIR   = "#0072B2"   # Nature Blue

# 7 sources metadata: key -> (label, n_peptides, density)
_SOURCES = [
    ("naylor",            "Naylor",      54,   2.0),
    ("taechalertpaisarn", "Taechalert.", 50,   3.5),
    ("wang",              "Wang",        62,   0.3),
    ("faris",             "Faris",       234,  2.1),
    ("furukawa",          "Furukawa",    670,  21.1),
    ("kelly",             "Kelly",       1396, 6.8),
    ("townsend",          "Townsend",    2960, 7.1),
]

def load_data():
    backbones = [
        ('Chemprop', 'pair_chemprop2d_7sources', 'single_chemprop2d_7sources'),
        ('GIN-VN', 'pair_gin_vn_7sources', 'single_gin_vn_7sources'),
        ('GraphGPS', 'pair_graphgps_lr3e4_7sources', 'single_graphgps_lr3e4_7sources'),
        ('AttentiveFP', 'pair_attentivefp_7sources', 'single_attentivefp_7sources')
    ]
    records = []
    for b_name, p_dir, s_dir in backbones:
        df_p = pd.read_csv(_REPO_ROOT / 'experiments' / p_dir / 'perf_metrics.csv')
        df_s = pd.read_csv(_REPO_ROOT / 'experiments' / s_dir / 'perf_metrics.csv')
        merged = pd.merge(
            df_s, df_p,
            on=['split', 'level', 'regime', 'group', 'source', 'subset', 'bucket'],
            suffixes=('_single', '_pair')
        )
        merged['backbone'] = b_name
        records.append(merged)
    all_df = pd.concat(records, ignore_index=True)
    return all_df[(all_df['level'] == 'delta') & (all_df['regime'] == 'R2_test')
                  & (all_df['subset'] == 'all') & (all_df['bucket'] == 'in_range')]

def build_figure(out_png: pathlib.Path, out_pdf: pathlib.Path):
    df_r2 = load_data()
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=300)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.22, top=0.90)

    n_src = len(_SOURCES)
    x = np.arange(n_src)

    gains, gain_sems, rel_gains, sig_labels = [], [], [], []

    for src_key, _, n_pep, _ in _SOURCES:
        sub = df_r2[df_r2['source'] == src_key]
        mae_s = (sub['mae_single'] * 2.0).values
        mae_p = (sub['mae_pair'] * 2.0).values
        diff = mae_s - mae_p
        
        s_mean, p_mean = mae_s.mean(), mae_p.mean()
        g_mean = diff.mean()
        g_sem = diff.std() / np.sqrt(len(diff))
        
        gains.append(g_mean)
        gain_sems.append(g_sem)
        rel_gains.append((s_mean - p_mean) / s_mean * 100.0)
        
        # Paired t-test across 40 runs
        _, p_val = stats.ttest_rel(mae_s, mae_p)
        if p_val < 0.001:
            sig_labels.append("***")
        elif p_val < 0.01:
            sig_labels.append("**")
        elif p_val < 0.05:
            sig_labels.append("*")
        else:
            sig_labels.append("ns")

    bar_colors = [_COLOR_PAIR if g > 0 else _COLOR_SINGLE for g in gains]
    rects = ax.bar(x, gains, width=0.55, yerr=gain_sems, color=bar_colors,
                   edgecolor="#222222", linewidth=1.1, capsize=4.0,
                   error_kw=dict(lw=1.1, capthick=1.1), zorder=3)

    ax.axhline(0.0, color="#222222", linestyle="--", lw=1.2, zorder=2)

    # Annotate percentage gain & significance stars above each bar
    for i in range(n_src):
        val = gains[i]
        rel = rel_gains[i]
        sign = "+" if rel > 0 else ""
        stars = sig_labels[i]
        
        # Format text: e.g. "+16.5% (**)" or "-4.7% (***)"
        star_str = f" ({stars})" if stars != "ns" else ""
        label_text = f"{sign}{rel:.1f}%{star_str}"
        
        y_text = val + gain_sems[i] + 0.003 if val >= 0 else val - gain_sems[i] - 0.008
        va_align = "bottom" if val >= 0 else "top"
        text_col = _COLOR_PAIR if rel > 0 else "#444444"
        
        ax.text(x[i], y_text, label_text, ha="center", va=va_align,
                fontsize=9.2, fontweight="bold", color=text_col)

    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name, _, _ in _SOURCES], fontsize=10.0, fontweight="bold", rotation=25, ha="right")
    ax.set_ylabel("Absolute Pair Mode Gain $\Delta$MAE ($\log P_{\mathrm{app}}$)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_title("Pair Mode Performance Gain Across Source Subsets ($R_2$ Test)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylim(-0.032, 0.078)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)

    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.1)
    ax.tick_params(direction="out", length=4.0, width=1.1, color="#333333")

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Generated standalone Supplementary Figure ->\n  PNG: {out_png}\n  PDF: {out_pdf}")

if __name__ == "__main__":
    out_dir = _REPO_ROOT / "figs"
    build_figure(
        out_png=out_dir / "sfig_source_breakdown.png",
        out_pdf=out_dir / "sfig_source_breakdown.pdf"
    )
