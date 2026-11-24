"""Supplementary Table S7: Wang at two pair distance cutoffs, five backbones.

Writes ``manuscript/tables/si_wang_dist7.tex``; the caption and label stay in
``main.tex`` and ``SI.tex``, which ``\\input`` this file.

Wang has the sparsest MMP graph of the seven sources, 2.8 edges per peptide
against 11.1 for the second sparsest, and it is the one small source where pair
mode does not clearly win. Widening its cutoff from d <= 3 to d <= 7 raises that
ratio to 21.3, and this table asks whether the extra edges change the comparison.

Each row is one cutoff, and the two cutoffs are scored on different pair pools:
widening the cutoff adds test pairs as well as training pairs, 18 in-range
R2_test pairs per split at d <= 3 against 104 at d <= 7. So the two rows are not
two measurements of one quantity, and only the single-against-pair comparison
within a row is paired.

Pair mode is retrained at the wider cutoff. Single mode is not: it never sees a
pair, so its per-peptide predictions are reused as they are and only the pool
they are scored over changes, which is why both of its rows come from one
training run.

Cells are in-range MAE in log P_app units (PAMPA_norm error times two), mean over
the 10 splits plus or minus the standard deviation, as in Table 2. Where a
two-sided paired Wilcoxon signed-rank test over the splits gives p < 0.05, both
cells of that Single/Pair comparison carry the winning mode's colour, as in
Table 2; comparisons the test does not separate stay black. No cell in this
table is currently coloured.
"""

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

# PAMPA_norm spans [-1, 1] over log P_app -8 to -4, so an error in norm units is
# half the error in log P_app units.
_NORM_TO_LOGP = 2.0

# Same convention and the same two colours as build_single_vs_pair_tables; the
# names are defined in the preambles of main.tex and SI.tex.
MODE_COLOURS = {"single": "singlemode", "pair": "pairmode"}

# One row per backbone and cutoff: (backbone, cutoff, single-mode run, pair-mode
# run). The backbone is printed once per block, so it is blank on a repeat. The
# d <= 7 single-mode directory holds the d <= 3 run's own per-peptide predictions
# scored against the wider pair pool, so the two single rows share one model.
_ROWS = [
    ("Chemprop", r"$d \le 3$",
     "single_chemprop2d_lr3e4_7sources_5674_h1024_cos1000",
     "pair_chemprop2d_lr3e4_7sources_5674_h1024_cos1000"),
    ("", r"$d \le 7$",
     "single_chemprop2d_lr3e4_7sources_5674_h1024_cos1000_wang_dist7",
     "pair_chemprop2d_lr3e4_7sources_5674_h1024_cos1000_wang_dist7"),
    ("GIN-VN", r"$d \le 3$",
     "single_gin_vn_lr3e4_7sources_5674_h1024_cos1000",
     "pair_gin_vn_lr3e4_7sources_5674_h1024_cos1000"),
    ("", r"$d \le 7$",
     "single_gin_vn_lr3e4_7sources_5674_h1024_cos1000_wang_dist7",
     "pair_gin_vn_lr3e4_7sources_5674_h1024_cos1000_wang_dist7"),
    ("AttentiveFP", r"$d \le 3$",
     "single_attentivefp_lr3e4_7sources_5674_h1024_cos1000",
     "pair_attentivefp_lr3e4_7sources_5674_h1024_cos1000"),
    ("", r"$d \le 7$",
     "single_attentivefp_lr3e4_7sources_5674_h1024_cos1000_wang_dist7",
     "pair_attentivefp_lr3e4_7sources_5674_h1024_cos1000_wang_dist7"),
    ("GraphGPS", r"$d \le 3$",
     "single_graphgps_lr3e4_7sources_5674_h1024_cos1000",
     "pair_graphgps_lr3e4_7sources_5674_h1024_cos1000"),
    ("", r"$d \le 7$",
     "single_graphgps_lr3e4_7sources_5674_h1024_cos1000_wang_dist7",
     "pair_graphgps_lr3e4_7sources_5674_h1024_cos1000_wang_dist7"),
    ("PNA", r"$d \le 3$",
     "single_pna_lr3e4_7sources_5674_h1024_cos1000",
     "pair_pna_lr3e4_7sources_5674_h1024_cos1000"),
    ("", r"$d \le 7$",
     "single_pna_lr3e4_7sources_5674_h1024_cos1000_wang_dist7",
     "pair_pna_lr3e4_7sources_5674_h1024_cos1000_wang_dist7"),
]


def wang_table() -> str:
    """The LaTeX tabular body, one row per cutoff."""
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Backbone}} & \multirow{2}{*}{\textbf{Wang cutoff}} "
        r"& \multicolumn{3}{c}{\textbf{MAE}} & \multicolumn{3}{c}{\textbf{Spearman}}\\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r" & & Single & Pair & $p$ & Single & Pair & $p$\\",
        r"\midrule",
    ]
    for backbone, label, single_run, pair_run in _ROWS:
        lines.append(row(backbone, label, single_run, pair_run))
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def row(backbone: str, label: str, single_run: str, pair_run: str) -> str:
    """One cutoff on one line: mean and deviation in the same cell, then the p-value.

    Six narrow columns leave room for the deviation beside its mean, so this
    table does not need the second line the eleven-column tables use.
    """
    single, pair = wang_cell(single_run), wang_cell(pair_run)
    if not single.index.equals(pair.index) or not single["n"].equals(pair["n"]):
        raise ValueError(
            f"{single_run} and {pair_run} were scored over different Wang pools; "
            "the paired test needs the same pairs in both"
        )
    cells = []
    for metric, lower_is_better in (("mae", True), ("spearman", False)):
        s, q = single[metric], pair[metric]
        pv = wilcoxon(s, q).pvalue
        ahead = (q.mean() < s.mean()) if lower_is_better else (q.mean() > s.mean())
        better = None if pv >= 0.05 else ("pair" if ahead else "single")
        for values in (s, q):
            cell = rf"${values.mean():.3f} \pm {values.std(ddof=1):.3f}$"
            if better is not None:
                cells.append(rf"\textcolor{{{MODE_COLOURS[better]}}}{{{cell}}}")
            else:
                cells.append(cell)
        cells.append(rf"${pv:.3f}$")
    return f"{backbone} & {label} & " + " & ".join(cells) + r"\\"


def wang_cell(run: str) -> pd.DataFrame:
    """Per-split in-range MAE and Spearman on Wang's R2_test pairs.

    MAE converts to log P_app units; a rank correlation is unitless.
    """
    path = _REPO_ROOT / "experiments" / run / "perf_metrics.csv"
    metrics = pd.read_csv(path)
    wang = metrics[(metrics["source"] == "wang") & (metrics["regime"] == "R2_test")
                   & (metrics["subset"] == "all") & (metrics["bucket"] == "in_range")
                   & (metrics["level"] == "delta")]
    cell = wang.set_index("split").sort_index()[["n", "mae", "spearman"]]
    if len(cell) != 10:
        raise ValueError(f"{path} has {len(cell)} Wang R2_test splits, expected 10")
    cell["mae"] *= _NORM_TO_LOGP
    return cell


def write(path: pathlib.Path, text: str) -> None:
    path.write_text(text)
    print(f"wrote {path.relative_to(_REPO_ROOT)}")


if __name__ == "__main__":
    OUT_PATH = _REPO_ROOT / "manuscript" / "tables" / "si_wang_dist7.tex"

    write(OUT_PATH, wang_table())
    for _, cutoff_label, single_dir, pair_dir in _ROWS:
        s, p_ = wang_cell(single_dir)["mae"], wang_cell(pair_dir)["mae"]
        print(f"  {cutoff_label}: pair better on {int((p_ < s).sum())} of 10 splits")
