"""Figure 3: pair-mode gain by literature source, on pairs and on peptides.

Three stacked panels sharing one x-axis of the 7 sources, smallest to largest:
- Panel a: $R_2^{test}$ pair-mode gain (single minus pair), one marker per
  backbone with its error over the 10 splits.
- Panel b: $R_3^{test}$ pair-mode gain, as panel a.
- Panel c: the same on test peptides, where pair mode reaches a peptide by
  averaging over its training anchors.

Each backbone is drawn on its own. There is no backbone-mean bar: the claim is
that the comparison holds across architectures, which a reader checks by seeing
five markers agree, not by reading an average that hides a disagreement.

A star marks a two-sided paired Wilcoxon signed-rank test over the 10 splits at
p < 0.05, for that backbone and source alone.

Panel c also carries a sample size box: above each source, its train/val/test
peptide counts. Both modes train on the same peptide split, so there is no
separate row of pair counts.

Saves manuscript/figures/fig3_gain_by_source.{png,pdf} and the same under figs/.
"""

import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.data_paths import SPLIT_CSV  # noqa: E402

_ALPHA = 0.05
_N_SPLITS = 10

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
_BACKBONE_INFO = [
    # Runs on the 5,674-peptide table, all five backbones at max LR 3e-4. PNA's
    # validation did not separate 3e-4 from the 1e-3 default (two-mode average
    # 0.251 against 0.257 log Papp, 7 of 10 splits, p = 0.28), so it reports at
    # 3e-4 like the other four. See BACKBONES in
    # scripts/analysis/build_single_vs_pair_tables.py for why each one is where it
    # is -- the two lists must name the same runs or figures and tables disagree.
    ("Chemprop",    "Chemprop (D-MPNN)", "#0072B2", "o", "pair_chemprop2d_lr3e4_7sources_5674_h1024_cos1000", "single_chemprop2d_lr3e4_7sources_5674_h1024_cos1000"),
    ("GIN-VN",      "GIN-VN",            "#E69F00", "^", "pair_gin_vn_lr3e4_7sources_5674_h1024_cos1000",     "single_gin_vn_lr3e4_7sources_5674_h1024_cos1000"),
    ("AttentiveFP", "AttentiveFP",       "#D55E00", "D", "pair_attentivefp_lr3e4_7sources_5674_h1024_cos1000", "single_attentivefp_lr3e4_7sources_5674_h1024_cos1000"),
    ("GraphGPS",    "GraphGPS",          "#009E73", "s", "pair_graphgps_lr3e4_7sources_5674_h1024_cos1000",   "single_graphgps_lr3e4_7sources_5674_h1024_cos1000"),
    ("PNA",         "PNA",               "#CC79A7", "v", "pair_pna_lr3e4_7sources_5674_h1024_cos1000",        "single_pna_lr3e4_7sources_5674_h1024_cos1000"),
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


def build_merged_figure(out_png: pathlib.Path, out_pdf: pathlib.Path, sample_sizes: dict):
    """Draw the three stacked gain panels and write the PNG and PDF."""
    r2 = source_stats(load_data("R2_test"))
    r3 = source_stats(load_data("R3_test"))
    yt = source_stats(load_ytest())

    # Each panel spans only its own data; the tick step adapts to the span so
    # neither grid ends up crowded. Panel a carries the five-entry legend and c
    # the sample size box, so both take extra top room; b needs only enough to
    # clear its highest star.
    limits = {k: (-_round_up(-st["gain_floor"] * 1.10, 0.05),
                  _round_up(st["gain_ceiling"] * head, 0.05))
              for k, st, head in (("r2", r2, 1.70), ("r3", r3, 1.22), ("yt", yt, 1.60))}

    fig, axes = plt.subplots(
        3, 1, figsize=(8.2, 9.4), dpi=300,
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.0], "hspace": 0.16,
                     "left": 0.085, "right": 0.980, "top": 0.965, "bottom": 0.072},
    )

    pair_gain_by_source_panel(axes[0], r2, "a", r"$R_2$", *limits["r2"],
                              show_legend=True)
    pair_gain_by_source_panel(axes[1], r3, "b", r"$R_3$", *limits["r3"],
                              show_legend=False)
    pair_gain_by_source_panel(axes[2], yt, "c", r"$y_{\text{test}}$", *limits["yt"],
                              show_legend=False, show_xticklabels=True)
    sample_size_box(axes[2], sample_sizes)

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Generated Figure 3 (R2 a; R3 b; test peptides c) ->\n  PNG: {out_png}\n  PDF: {out_pdf}")


def pair_gain_by_source_panel(ax, st, letter: str, regime_label: str, y_bottom: float,
                              y_top: float, show_legend: bool = False,
                              show_xticklabels: bool = False):
    """One marker per backbone per source, with its error over the 10 splits."""
    x = np.arange(len(_SOURCES))
    ax.axhline(0.0, color="#222222", linestyle="--", lw=0.9, zorder=2)

    # Spread the per-backbone points evenly about the source tick, derived from
    # the backbone count so adding one cannot run off the end of a fixed list.
    # The span stays under half the 1.0 source spacing, so the gap between two
    # sources reads wider than the spread within one and the eye groups them.
    span, n = 0.44, len(_BACKBONE_INFO)
    offsets = [-span / 2 + span * i / (n - 1) for i in range(n)] if n > 1 else [0.0]
    # The asterisk glyph sits high in its text box, so va="bottom" would float
    # it well clear of the bar; centring it just above the cap reads as attached.
    star_pad = (y_top - y_bottom) * 0.022
    for offset, (short_b, full_b, col, mark, _, _) in zip(offsets, _BACKBONE_INFO):
        gains = np.asarray(st["bb_gain_matrix"][short_b])
        sems = np.asarray(st["bb_sem_matrix"][short_b])
        ax.errorbar(x + offset, gains, yerr=sems, color=col, marker=mark,
                    markersize=6.0, linestyle="none", markeredgecolor="#111111",
                    markeredgewidth=0.7, capsize=0.0, elinewidth=1.1, zorder=5,
                    label=full_b)
        for xi, gain, sem, p_val in zip(x + offset, gains, sems,
                                        st["bb_p_matrix"][short_b]):
            if p_val < _ALPHA:
                ax.text(xi, gain + sem + star_pad, "*", ha="center", va="center",
                        fontsize=11.0, fontweight="bold", color=col, zorder=6)

    # One line, same string as Figure 4: it measures 167 pt against a 182 pt
    # panel. A longer label overruns the panel and hits the panel letter above.
    ax.set_ylabel(r"MAE$_{\mathrm{single}}$ $-$ MAE$_{\mathrm{pair}}$  ($\log P_{\mathrm{app}}$)",
                  fontsize=11.0, labelpad=1)
    ax.set_title(rf"{regime_label} pair mode advantage across publications",
                 fontsize=10.5, loc="center", pad=9)
    ax.set_ylim(y_bottom, y_top)
    # Step chosen to keep roughly eight labels whatever the panel spans. A
    # common 0.05 across both would put sixteen on the wider R3 panel, where
    # Wang's five-split error bars set the range.
    step = 0.05 if (y_top - y_bottom) <= 0.50 else 0.10
    ticks = np.round(np.arange(y_bottom, y_top, step), 2)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:+.2f}".replace("+0.00", "0.00") for t in ticks], fontsize=8.5)
    if show_legend:
        ax.legend(loc="upper right", ncol=3, frameon=True, facecolor="white",
                  edgecolor="#cccccc", fontsize=8.5, handletextpad=0.4,
                  columnspacing=1.0, labelspacing=0.5, borderpad=0.6, numpoints=1)
    _style_axis(ax, letter, x, show_xticklabels)


def sample_size_box(ax, sample_sizes: dict):
    """Per-source train/val/test peptide counts in a strip along the panel top.

    Each count is centred over its source tick. The frame and font size match
    panel a's legend.
    """
    box_bottom, box_top = 0.845, 0.985
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.008, box_bottom), 0.984, box_top - box_bottom, transform=ax.transAxes,
        boxstyle="round,pad=0.0,rounding_size=0.006", facecolor="white",
        edgecolor="#cccccc", linewidth=0.8, zorder=7))
    ax.text(0.5, 0.948, "Number of peptides in train/val/test",
            transform=ax.transAxes, ha="center", va="center", fontsize=8.5,
            color="#222222", zorder=8)
    source_x = ax.get_xaxis_transform()  # x in data units, y in axes fraction
    for xi, (src_k, _, _, _) in enumerate(_SOURCES):
        sizes = sample_sizes[src_k]
        ax.text(xi, 0.884, "/".join(compact_count(sizes[role])
                                    for role in ("train", "val", "test")),
                transform=source_x, ha="center", va="center", fontsize=8.5,
                color="#222222", zorder=8)


def compact_count(count: float) -> str:
    """Counts up to three digits in full, larger ones as x.xk / x.xM.

    The decimal drops from 10 units up (2.5k, 68k).
    """
    if count < 999.5:
        return f"{count:.0f}"
    unit_size, unit = (1e6, "M") if count >= 999_500 else (1e3, "k")
    scaled = count / unit_size
    return f"{scaled:.0f}{unit}" if scaled >= 9.95 else f"{scaled:.1f}{unit}"


def split_sample_sizes() -> dict:
    """Per-source mean train/val/test peptide count over the splits.

    Returns {source: {role: mean count}}.
    """
    peptides = pd.read_csv(SPLIT_CSV)
    peptide_source = peptides["Source"].map(_source_key)
    counts = {src_k: {role: [] for role in ("train", "val", "test")}
              for src_k, _, _, _ in _SOURCES}
    for split_k in range(_N_SPLITS):
        roles = peptides[f"strat_split_{split_k}"]
        for src_k, by_role in counts.items():
            for role in by_role:
                by_role[role].append(int(((peptide_source == src_k) & (roles == role)).sum()))
    return {src_k: {role: float(np.mean(values)) for role, values in by_role.items()}
            for src_k, by_role in counts.items()}


def _source_key(csv_source: str) -> str:
    """Peptide table ``Source`` value (e.g. ``2020_Townsend``) -> ``_SOURCES`` key."""
    matches = [src_k for src_k, _, _, _ in _SOURCES if src_k in csv_source.lower()]
    if len(matches) != 1:
        raise ValueError(f"Source {csv_source!r} matches {matches}, expected exactly one")
    return matches[0]


def source_stats(df):
    """Per-source, per-backbone gain, its error over splits, and its p-value.

    A backbone's gain on a source is the mean over the 10 splits of single minus
    pair MAE; the error bar is the standard error of those 10 values and the
    p-value a two-sided paired Wilcoxon signed-rank test on them. The split is
    the independent unit, as in Table 2. MAE is doubled because one normalized
    unit is two log P_app units, and the signed-rank test is invariant to that
    factor.
    """
    keys = [short_b for short_b, _, _, _, _, _ in _BACKBONE_INFO]
    st = {name: {k: [] for k in keys}
          for name in ("bb_gain_matrix", "bb_sem_matrix", "bb_p_matrix")}

    for src_k, _, _, _ in _SOURCES:
        sub = df[df["source"] == src_k]
        for short_b in keys:
            b_sub = sub[sub["backbone"] == short_b].sort_values("split")
            diffs = (b_sub["mae_single"] - b_sub["mae_pair"]).to_numpy() * 2.0
            st["bb_gain_matrix"][short_b].append(float(diffs.mean()))
            st["bb_sem_matrix"][short_b].append(
                float(diffs.std(ddof=1) / np.sqrt(len(diffs))))
            st["bb_p_matrix"][short_b].append(
                float(stats.wilcoxon(diffs)[1]) if np.any(diffs) else 1.0)

    # Extremes the axis must accommodate: the markers and their error bars.
    drawn = [g + s for k in keys
             for g, s in zip(st["bb_gain_matrix"][k], st["bb_sem_matrix"][k])]
    drawn += [g - s for k in keys
              for g, s in zip(st["bb_gain_matrix"][k], st["bb_sem_matrix"][k])]
    st["gain_floor"] = min(drawn)
    st["gain_ceiling"] = max(drawn)
    return st


def load_data(regime: str):
    return _merged()[lambda d: (d["level"] == "delta") & (d["regime"] == regime)
                     & (d["subset"] == "all") & (d["bucket"] == "in_range")]


def _merged():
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
    return pd.concat(records, ignore_index=True)


def load_ytest():
    """Per-peptide rows: single mode's own prediction against the anchor mean.

    The y level carries both test and val rows; without the group filter the two
    are averaged together and every number is wrong.
    """
    return _merged()[lambda d: (d["level"] == "y") & (d["group"] == "test")
                     & (d["subset"] == "all") & (d["bucket"] == "in_range")]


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
    ax.tick_params(direction="in", length=3.0, width=0.8, color="#333333")


def _round_up(value: float, step: float) -> float:
    """Smallest multiple of ``step`` at or above ``value``."""
    return float(np.ceil(value / step) * step)


if __name__ == "__main__":
    # Both directories, as plot_fig5.py does: main.tex includes
    # manuscript/figures/, so writing only to figs/ leaves the compiled
    # manuscript showing a stale figure with no visible error.
    OUT_DIRS = [_REPO_ROOT / "figs", _REPO_ROOT / "manuscript" / "figures"]
    STEM = "fig3_gain_by_source"
    SAMPLE_SIZES = split_sample_sizes()
    print(f"Sample sizes (mean over {_N_SPLITS} splits): {SAMPLE_SIZES}")
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        build_merged_figure(
            out_png=out_dir / f"{STEM}.png",
            out_pdf=out_dir / f"{STEM}.pdf",
            sample_sizes=SAMPLE_SIZES,
        )
