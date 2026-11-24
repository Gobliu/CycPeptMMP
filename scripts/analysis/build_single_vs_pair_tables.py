"""Single versus pair mode tables for the manuscript and the SI.

Writes six LaTeX tabular bodies into ``manuscript/tables/``; the captions and
labels stay in ``main.tex`` and ``SI.tex``, which ``\\input`` these files.

  table2_r2_by_source.tex      main text: every source for R2 test pairs.
  si_r3_by_source.tex          SI: every source for R3 test pairs.
  si_ytest_by_source.tex       SI: every source for test peptides.
  si_spearman_r2_by_source.tex    SI: R2 test pairs, by Spearman rank
  si_spearman_r3_by_source.tex    correlation instead of MAE. A correlation is
  si_spearman_ytest_by_source.tex undefined on a cell of fewer than three
                               pairs, so such splits are dropped and a cell
                               left with fewer than three prints a dash.

Every cell is the in-range MAE in log P_app units (PAMPA_norm error times two),
mean over the 10 splits on the first line and standard deviation on the second.
The better mode is bold where a two-sided paired Wilcoxon signed-rank test
over the splits gives p < 0.05. The three ``si_spearman_*`` files are the
exception: their cells are Spearman rank correlations, which are unitless and
for which a higher value is the better one.

Summary rows, as defined in the Methods:
  Small / Large sources   source-averaged MAE: the mean of the per-source MAEs
                          in the group, so every source counts once, computed
                          split by split. A source with no in-range pair in a
                          split (Wang in R3, 5 of 10 splits) drops out of that
                          split's mean.
  All test pairs /        MAE over every test pair or peptide, so sources with
  All test peptides       more data contribute more: the ``source == "all"``
                          row of ``perf_metrics.csv``.
"""

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

# Every run is on the 5,674-peptide table. Within a backbone both modes share
# one learning rate, so a cell compares modes and not recipes.
#
# All five backbones run at the reduced learning rate (max 3e-4 against the
# 1e-3 default).
#
# They are not all selected the same way, so the reason is recorded per
# backbone:
#   AttentiveFP  the default fails outright, converging early to a worse optimum
#                and losing to lr3e4 on 9 of 10 splits by 0.024 R2_val/MAE.
#   GraphGPS     set the same way as AttentiveFP.
#   Chemprop     validation splits by mode -- pair prefers 3e-4 on 8 of 10
#                splits (p = 0.037), single prefers 1e-3 on 9 of 10 (p = 0.064)
#                -- and the two-mode average is a tie, 0.2995 against 0.2990.
#   GIN-VN       reported at 3e-4 by author's choice. Its validation prefers the
#                default in both modes: single 0 of 10 splits (p = 0.002), pair
#                2 of 10 (p = 0.193). This is the one case where the reported
#                recipe is not the validation-selected one.
#   PNA          validation does not separate the two rates: pair prefers 3e-4
#                on 7 of 10 splits (p = 0.232), single on 5 of 10 (p = 0.846),
#                two-mode average 0.2508 against 0.2573. Reported at 3e-4 so
#                every backbone shares one rate. Its 3e-4 arm ran under an
#                8000-epoch cap instead of 5000 (every run stopped on patience,
#                the longest at epoch 5175).
#
# All 1e-3 arms are kept on disk as sensitivity checks. Switching Chemprop back
# moves three cells of this table (Taechalertpaisarn, Furukawa, Kelly) plus the
# small-source macro row; switching GIN-VN back removes its two pair cells
# (Taechalertpaisarn, Furukawa).
BACKBONES = [
    ("Chemprop",    "chemprop2d_lr3e4_7sources_5674_h1024_cos1000"),
    ("GIN-VN",      "gin_vn_lr3e4_7sources_5674_h1024_cos1000"),
    ("AttentiveFP", "attentivefp_lr3e4_7sources_5674_h1024_cos1000"),
    ("GraphGPS",    "graphgps_lr3e4_7sources_5674_h1024_cos1000"),
    ("PNA",         "pna_lr3e4_7sources_5674_h1024_cos1000"),
]
SMALL = [("taechalertpaisarn", "Taechalert."), ("naylor", "Naylor"), ("wang", "Wang"),
         ("faris", "Faris"), ("furukawa", "Furukawa")]
LARGE = [("kelly", "Kelly"), ("townsend", "Townsend")]

# Two data columns (Single, Pair) per backbone, plus the leading Source column.
N_DATA_COLS = 2 * len(BACKBONES)
LEVELS = {
    "r2":    ("delta", "R2_test"),
    "r3":    ("delta", "R3_test"),
    "ytest": ("y", None),
}
N_SPLITS = 10
NORM_TO_LOGP = 2.0
# Metrics in the target's own units, so they convert from PAMPA_norm to
# log P_app. A rank correlation is unitless and must not be scaled.
UNIT_METRICS = {"mae", "rmse", "censored_mae"}
# Below this many usable splits a cell prints a dash. A Spearman correlation is
# undefined on a cell of fewer than three pairs, which removes most of Wang's
# $R_3$ splits, and a mean over one or two splits is not a measurement.
MIN_SPLITS_TO_REPORT = 3
# A backbone's Single and Pair cells are one contest, so both carry the colour of
# whichever mode won it: the block reads as a unit rather than one tinted cell
# beside a black one. Colour gives direction even where the gap is not
# significant, and bold still marks the cells that cleared the test. Defined in
# the preambles of main.tex and SI.tex as Wong's vermillion and blue, the two
# the figures already use for single and pair mode.
MODE_COLOURS = {"single": "singlemode", "pair": "pairmode"}
# Table 2 names its bottom row in full, as the author set it in the Overleaf
# revision; the SI tables keep the short label. Rebuilding used to revert this.
# The label is stacked over two lines so the row's first column stays as narrow
# as the source names above it, leaving the width for the data columns.
# Needs \usepackage{makecell} in main.tex.
TABLE2_ALL_LABEL = r"\makecell[l]{All pair\\average}"
ALL_LABELS = {
    "r2":    r"\textbf{All}",
    "r3":    r"\textbf{All}",
    "ytest": r"\textbf{All}",
}


def write_all_tables(out_dir: pathlib.Path) -> None:
    """Build every table body and write it next to the manuscript."""
    maes = {level: load_level(level) for level in LEVELS}

    write(out_dir / "table2_r2_by_source.tex",
          by_source_table(maes["r2"], TABLE2_ALL_LABEL))
    for level, name in (("r3", "si_r3_by_source"), ("ytest", "si_ytest_by_source")):
        write(out_dir / f"{name}.tex", by_source_table(maes[level], ALL_LABELS[level]))

    for level, name in (("r2", "si_spearman_r2_by_source"),
                        ("r3", "si_spearman_r3_by_source"),
                        ("ytest", "si_spearman_ytest_by_source")):
        spearman = load_level(level, metric="spearman")
        write(out_dir / f"{name}.tex",
              by_source_table(spearman, ALL_LABELS[level], higher_is_better=True))


def by_source_table(mae: pd.DataFrame, all_label: str,
                    higher_is_better: bool = False) -> str:
    """Each source running smallest to largest, then all test data."""
    lines = table_header() + [r"\midrule"]
    for key, label in SMALL + LARGE:
        lines += row(label, source_vectors(mae, key), higher_is_better)
    lines += [r"\midrule"] + row(all_label, source_vectors(mae, "all"), higher_is_better)
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines) + "\n"


def table_header() -> list:
    """Column heads shared by every table: one Single/Pair pair of columns per backbone.

    Column counts derive from ``BACKBONES`` rather than being written out, so
    adding or removing a backbone cannot silently desynchronise the column
    spec, the \\cmidrule spans and the block-title \\multicolumn.
    """
    heads = " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{name}}}}}" for name, _ in BACKBONES)
    rules = "".join(rf"\cmidrule(lr){{{2 * i + 2}-{2 * i + 3}}}" for i in range(len(BACKBONES)))
    return [
        rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}l{'c' * N_DATA_COLS}@{{}}}}",
        r"\toprule",
        rf"\multirow{{2}}{{*}}{{\textbf{{Source}}}} & {heads}\\",
        rules,
        " & " + " & ".join(["Single & Pair"] * len(BACKBONES)) + r"\\",
    ]


def row(label: str, vectors: dict, higher_is_better: bool = False) -> list:
    """One table row per source, each cell stacking its mean over its deviation.

    The two numbers are stacked inside a single cell rather than split across a
    means row and a deviations row below it, so the eye never has to pair a
    number with the one underneath and the cell stays one column wide. Eleven
    columns do not fit across the text block with the deviation set beside the
    mean, which is why this is \\makecell rather than a \\pm on one line.
    """
    cells = []
    for name, _ in BACKBONES:
        single, pair = vectors[name]
        if len(single) < MIN_SPLITS_TO_REPORT:
            cells += ["--", "--"]
            continue
        better = significant_winner(single, pair, higher_is_better)
        ahead = leading_mode(single, pair, higher_is_better)
        for mode, values in (("single", single), ("pair", pair)):
            mean = f"{np.mean(values):.3f}"
            body = rf"\mathbf{{{mean}}}" if better == mode else mean
            cell = rf"\makecell{{${body}$\\$\pm{np.std(values, ddof=1):.3f}$}}"
            if ahead is not None:
                cell = rf"\textcolor{{{MODE_COLOURS[ahead]}}}{{{cell}}}"
            cells.append(cell)
    return [f"{label} & " + " & ".join(cells) + r"\\"]


def leading_mode(single: np.ndarray, pair: np.ndarray,
                 higher_is_better: bool = False):
    """'single' or 'pair' by mean alone, or None on an exact tie.

    This is direction without significance: it says which mode came out ahead,
    not whether the gap survives a test. The table tints both cells of the
    contest in this mode's colour and bolds the winning cell only when
    ``significant_winner`` also names it.

    ``higher_is_better`` is False for an error and True for a correlation.
    """
    gap = np.mean(pair) - np.mean(single)
    if gap == 0:
        return None
    return "pair" if (gap > 0) == higher_is_better else "single"


def significant_winner(single: np.ndarray, pair: np.ndarray,
                       higher_is_better: bool = False):
    """'single' or 'pair' when the paired Wilcoxon test gives p < 0.05, else None.

    ``higher_is_better`` is False for an error and True for a correlation.
    """
    if wilcoxon(single, pair).pvalue >= 0.05:
        return None
    return leading_mode(single, pair, higher_is_better)


def source_vectors(mae: pd.DataFrame, source: str) -> dict:
    """Per-split (single, pair) MAE vectors for one source, over the splits it appears in."""
    vectors = {}
    for name, _ in BACKBONES:
        cell = mae[(mae["backbone"] == name) & (mae["source"] == source)].sort_values("split")
        vectors[name] = (cell["single"].to_numpy(), cell["pair"].to_numpy())
    return vectors




def load_level(level: str, metric: str = "mae") -> pd.DataFrame:
    """One row per (backbone, split, source) with the single and pair value, in log P_app."""
    frames = []
    for name, run in BACKBONES:
        single = level_rows(f"single_{run}", level, metric).rename(columns={metric: "single"})
        pair = level_rows(f"pair_{run}", level, metric).rename(columns={metric: "pair"})
        merged = pd.merge(single, pair, on=["split", "source"], how="outer", validate="one_to_one")
        if merged[["single", "pair"]].isna().any().any():
            raise ValueError(f"{name} {level}: a source-split cell exists in one mode only")
        frames.append(merged.assign(backbone=name))
    return pd.concat(frames, ignore_index=True)


def level_rows(run_dir: str, level: str, metric: str = "mae") -> pd.DataFrame:
    """In-range value of ``metric`` per split and source for one run at one level."""
    kind, regime = LEVELS[level]
    metrics = pd.read_csv(_REPO_ROOT / "experiments" / run_dir / "perf_metrics.csv")
    keep = ((metrics["level"] == kind) & (metrics["bucket"] == "in_range")
            & (metrics["subset"] == "all"))
    keep &= (metrics["regime"] == regime) if regime else (metrics["group"] == "test")
    table = metrics.loc[keep, ["split", "source", metric]].copy()
    if metric in UNIT_METRICS:
        table[metric] *= NORM_TO_LOGP
    undefined = table[metric].isna()
    if undefined.any():
        counts = table.loc[undefined, "source"].value_counts().to_dict()
        print(f"  {run_dir} {level} {metric}: dropped undefined splits {counts}")
        table = table[~undefined]
    return table


def write(path: pathlib.Path, text: str) -> None:
    path.write_text(text)
    print(f"wrote {path.relative_to(_REPO_ROOT)}")


if __name__ == "__main__":
    OUT_DIR = _REPO_ROOT / "manuscript" / "tables"

    write_all_tables(OUT_DIR)
