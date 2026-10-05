"""Figure 3: single versus pair mode by literature source, in both pair regimes.

Four stacked panels sharing one x-axis of the 7 sources, smallest to largest:
- Panel a: $R_2^{test}$ MAE, single mode against pair mode.
- Panel b: $R_2^{test}$ pair-mode gain (single minus pair), backbone mean plus
  one marker per backbone.
- Panel c: $R_3^{test}$ MAE, as panel a.
- Panel d: $R_3^{test}$ pair-mode gain, as panel b.

The two MAE panels share one y-axis and the two gain panels share another, so
the error growth from the anchored to the unanchored regime is readable off the
figure rather than only by comparing numbers between panels.

Saves manuscript/figures/fig3_r2_r3_by_source.{png,pdf} and the same under figs/.
"""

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
_COLOR_SINGLE = "#BDB8B2"   # warm gray
_COLOR_PAIR = "#F28E2B"     # warm orange
_COLOR_PAIR_LIGHT = "#CFEBE0"   # gain panel fill only -- deliberately not the
                                # MAE panel orange, which would sit under the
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


def build_merged_figure(out_png: pathlib.Path, out_pdf: pathlib.Path):
    """Draw both regimes as four stacked panels and write the PNG and PDF."""
    r2 = source_stats(load_data("R2_test"))
    r3 = source_stats(load_data("R3_test"))

    # Each panel spans only its own data. Panels of the same kind keep a common
    # tick step -- 0.10 for MAE, 0.05 for gain -- so the grids read alike
    # without a wide-ranging panel forcing an empty half onto a narrow one.
    # Equal pt-per-unit instead would need d about 1.6x the height of b, which
    # at this figure height leaves b too short for its tick labels.
    # Headroom clears the significance stars, which are drawn above the tallest
    # bar and whose text rises further; panel a also carries the legend.
    mae_tops = {"r2": _round_up(r2["mae_ceiling"] * 1.22, 0.05),
                "r3": _round_up(r3["mae_ceiling"] * 1.14, 0.05)}
    # Panel b holds the six-entry backbone legend, so it takes extra top room;
    # d needs only enough to clear its highest marker.
    gain_limits = {k: (-_round_up(-st["gain_floor"] * 1.06, 0.05),
                       _round_up(st["gain_ceiling"] * head, 0.05))
                   for k, st, head in (("r2", r2, 2.10), ("r3", r3, 1.14))}

    fig, axes = plt.subplots(
        4, 1, figsize=(8.2, 10.2), dpi=300,
        gridspec_kw={"height_ratios": [1.0, 1.25, 1.0, 1.15], "hspace": 0.22,
                     "left": 0.085, "right": 0.980, "top": 0.965, "bottom": 0.070},
    )

    mae_by_source_panel(axes[0], r2, "a", r"$R_2$", mae_tops["r2"], show_legend=True)
    pair_gain_by_source_panel(axes[1], r2, "b", r"$R_2$", *gain_limits["r2"],
                              show_legend=True)
    mae_by_source_panel(axes[2], r3, "c", r"$R_3$", mae_tops["r3"], show_legend=False)
    pair_gain_by_source_panel(axes[3], r3, "d", r"$R_3$", *gain_limits["r3"],
                              show_legend=False, show_xticklabels=True)

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Generated merged Figure 3 (R2 panels a,b; R3 panels c,d) ->\n  PNG: {out_png}\n  PDF: {out_pdf}")


def mae_by_source_panel(ax, st, letter: str, regime_label: str, y_top: float,
                        show_legend: bool, show_xticklabels: bool = False):
    """Side-by-side single and pair MAE bars per source, with significance stars."""
    x = np.arange(len(_SOURCES))
    bar_width = 0.34

    ax.bar(x - bar_width/2, st["s_means"], width=bar_width, yerr=st["s_sems"], color=_COLOR_SINGLE,
           edgecolor="#333333", linewidth=0.8, capsize=2.5, error_kw=dict(lw=0.8, capthick=0.8),
           label="Single Mode", zorder=2)
    ax.bar(x + bar_width/2, st["p_means"], width=bar_width, yerr=st["p_sems"], color=_COLOR_PAIR,
           edgecolor="#111111", linewidth=0.8, capsize=2.5, error_kw=dict(lw=0.8, capthick=0.8),
           label="Pair Mode", zorder=2)

    # Two-sided paired Wilcoxon signed-rank test over the 10 splits, as in
    # Table 2. Orange marks a win for pair mode and gray one for single mode,
    # so a loss is as visible as a win.
    for i in range(len(_SOURCES)):
        sig = _significance_stars(st["p_values"][i])
        if sig is None:
            continue
        y_max = max(st["s_means"][i] + st["s_sems"][i], st["p_means"][i] + st["p_sems"][i]) + 0.025
        color = _COLOR_PAIR if st["s_means"][i] > st["p_means"][i] else "#8A817A"
        ax.text(x[i], y_max, sig, ha="center", va="bottom", fontsize=10.0,
                fontweight="bold", color=color)

    ax.set_ylabel(r"MAE ($\log P_{\mathrm{app}}$)", fontsize=11.0, fontweight="bold", labelpad=1)
    ax.set_title(f"{regime_label} Test MAE by Literature Source",
                 fontsize=10.5, fontweight="bold", loc="center", pad=8)
    ax.set_ylim(0.00, y_top)
    ax.set_yticks(np.round(np.arange(0.0, y_top, 0.10), 2))
    if show_legend:
        ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white",
                  edgecolor="#cccccc", fontsize=8.5)
    _style_axis(ax, letter, x, show_xticklabels)


def pair_gain_by_source_panel(ax, st, letter: str, regime_label: str, y_bottom: float,
                              y_top: float, show_legend: bool = False,
                              show_xticklabels: bool = False):
    """Backbone-mean gain bar per source, with one marker per backbone over it."""
    x = np.arange(len(_SOURCES))
    ax.axhline(0.0, color="#222222", linestyle="--", lw=0.9, zorder=2)

    bar_cols = [_COLOR_PAIR_LIGHT if g > 0 else "#EDEDED" for g in st["pooled_gains"]]
    ax.bar(x, st["pooled_gains"], width=0.48, yerr=st["pooled_sems"], color=bar_cols,
           edgecolor="#444444", linewidth=0.8, capsize=2.5, error_kw=dict(lw=0.8, capthick=0.8),
           zorder=2, label="Backbone mean")

    # Spread the per-backbone points evenly about the bar center, derived from the
    # backbone count so adding one cannot run off the end of a fixed list.
    _span = 0.30
    _n = len(_BACKBONE_INFO)
    jitter_offsets = [-_span / 2 + _span * i / (_n - 1) for i in range(_n)] if _n > 1 else [0.0]
    for idx, (short_b, full_b, col, mark, _, _) in enumerate(_BACKBONE_INFO):
        ax.scatter(x + jitter_offsets[idx], st["bb_gain_matrix"][short_b], color=col, marker=mark,
                   s=38, edgecolors="#111111", linewidths=0.7, zorder=5, label=full_b)

    # Two lines: on one, this label is taller than the panel and runs into the
    # panel letter above it.
    ax.set_ylabel("Pair Mode Gain\n" + r"$\Delta\mathrm{MAE}$ ($\log P_{\mathrm{app}}$)",
                  fontsize=11.0, fontweight="bold", labelpad=1)
    ax.set_title(rf"{regime_label} Pair Mode Advantage Across Literature Subsets ($\Delta\mathrm{{MAE}}$)",
                 fontsize=10.5, fontweight="bold", loc="center", pad=9)
    ax.set_ylim(y_bottom, y_top)
    ticks = np.round(np.arange(y_bottom, y_top, 0.05), 2)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:+.2f}".replace("+0.00", "0.00") for t in ticks], fontsize=8.5)
    if show_legend:
        ax.legend(loc="upper right", ncol=3, frameon=True, facecolor="white",
                  edgecolor="#cccccc", fontsize=8.5, handletextpad=0.4,
                  columnspacing=1.0, labelspacing=0.5, borderpad=0.6)
    _style_axis(ax, letter, x, show_xticklabels)


def source_stats(df):
    """Per-source means, standard errors, Wilcoxon p-values and per-backbone gains.

    Backbones are averaged within a split first, so a bar is the macro mean over
    backbones and its error bar the spread over the 10 splits -- the convention
    of Table 2. Pooling all backbone x split values instead would treat the five
    backbones on one split as independent samples. MAE is doubled because one
    normalized unit is two log P_app units.
    """
    st = {"s_means": [], "s_sems": [], "p_means": [], "p_sems": [], "p_values": [],
          "pooled_gains": [], "pooled_sems": [],
          "bb_gain_matrix": {short_b: [] for short_b, _, _, _, _, _ in _BACKBONE_INFO}}

    for src_k, _, _, _ in _SOURCES:
        sub = df[df["source"] == src_k]
        by_split = sub.groupby("split")[["mae_single", "mae_pair"]].mean() * 2.0
        diffs = by_split["mae_single"] - by_split["mae_pair"]

        st["s_means"].append(by_split["mae_single"].mean())
        st["s_sems"].append(by_split["mae_single"].std() / np.sqrt(len(by_split)))
        st["p_means"].append(by_split["mae_pair"].mean())
        st["p_sems"].append(by_split["mae_pair"].std() / np.sqrt(len(by_split)))
        # Signed-rank is invariant to the factor of 2, so the scaled diffs give
        # the same p-value as the normalized ones.
        st["p_values"].append(stats.wilcoxon(diffs)[1])

        # Gain panels average the other way round: each backbone's gain is meaned
        # over its splits first, then the bar and the error bar come from those
        # five values. The design is balanced, so this bar equals the
        # backbone-averaged one the MAE panels use; only the error bar differs.
        per_backbone = []
        for short_b, _, _, _, _, _ in _BACKBONE_INFO:
            b_sub = sub[sub["backbone"] == short_b]
            per_backbone.append(((b_sub["mae_single"] - b_sub["mae_pair"]) * 2.0).mean())
            st["bb_gain_matrix"][short_b].append(per_backbone[-1])
        st["pooled_gains"].append(float(np.mean(per_backbone)))
        st["pooled_sems"].append(np.std(per_backbone, ddof=1) / np.sqrt(len(per_backbone)))

    # Extremes the shared axes must accommodate.
    st["mae_ceiling"] = max(m + s for m, s in zip(st["s_means"], st["s_sems"]))
    drawn = [g for vals in st["bb_gain_matrix"].values() for g in vals]
    drawn += [g + s for g, s in zip(st["pooled_gains"], st["pooled_sems"])]
    drawn += [g - s for g, s in zip(st["pooled_gains"], st["pooled_sems"])]
    st["gain_floor"] = min(drawn)
    st["gain_ceiling"] = max(drawn)
    return st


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


def _style_axis(ax, letter: str, x, show_xticklabels: bool):
    """Shared frame, grid, panel letter, and x ticks drawn only on the last panel."""
    ax.set_xticks(x)
    if show_xticklabels:
        ax.set_xticklabels([lbl for _, lbl, _, _ in _SOURCES], fontsize=9.0,
                           fontweight="bold", linespacing=1.15)
    else:
        ax.set_xticklabels([])
    ax.set_xlim(-0.6, len(_SOURCES) - 0.4)
    ax.text(-0.065, 1.08, letter, transform=ax.transAxes, fontsize=13.0,
            fontweight="bold", va="top")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, color="#888888", lw=0.5)
    ax.set_axisbelow(True)
    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(direction="out", length=3.0, width=0.8, color="#333333")


def _significance_stars(p_val: float):
    """Star string for a p-value, or None when the test is not significant."""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return None


def _round_up(value: float, step: float) -> float:
    """Smallest multiple of ``step`` at or above ``value``."""
    return float(np.ceil(value / step) * step)


if __name__ == "__main__":
    # Both directories, as plot_fig5.py does: main.tex includes
    # manuscript/figures/, so writing only to figs/ leaves the compiled
    # manuscript showing a stale figure with no visible error.
    OUT_DIRS = [_REPO_ROOT / "figs", _REPO_ROOT / "manuscript" / "figures"]
    STEM = "fig3_r2_r3_by_source"
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        build_merged_figure(
            out_png=out_dir / f"{STEM}.png",
            out_pdf=out_dir / f"{STEM}.pdf",
        )
