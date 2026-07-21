"""scripts/compare_single_balanced_censored.py — does balancing the censored sides help?

Four chemprop2d Single runs, all seed 42 / ep3000 / same 10 splits, scored on the
same noclip in-range eval universe (censored peptides excluded, so all four are
measured on the identical uncensored set):

  MSE-clip       sp_chemprop_clip_ep3000                       clip pool, plain MSE, unbalanced
  MSE-noclip     single_chemprop_noclip_ep3000                 noclip pool (censored dropped)
  Censored-clip  single_chemprop_censored_clip_ep3000          clip pool, censored MSE
  Balanced-clip  single_chemprop_balanced_censored_clip_ep3000 clip pool, plain MSE, upper-censored
                                                               peptides duplicated to match lower count

Question: does upsampling the minority (upper) censored side neutralize the
one-sided-skew harm? Paired two-sided t-tests (ttest_rel, df=9) of Balanced-clip
against MSE-clip (did balancing help vs plain clip?) and against MSE-noclip (did it
close the gap to dropping?). Delta = Balanced - baseline; MAE- favors Balanced,
Spearman/PR-AUC+ favors Balanced.

Run:
    python scripts/compare_single_balanced_censored.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

_REPO_ROOT   = pathlib.Path(__file__).resolve().parent.parent
_EXPERIMENTS = _REPO_ROOT / "experiments"
_N_SPLITS    = 10

_RUNS = {
    "MSE-clip":      "sp_chemprop_clip_ep3000",
    "MSE-noclip":    "single_chemprop_noclip_ep3000",
    "Censored-clip": "single_chemprop_censored_clip_ep3000",
    "Balanced-clip": "single_chemprop_balanced_censored_clip_ep3000",
}

_CELLS = (
    ("Delta-level R2_test",
     {"level": "delta", "regime": "R2_test", "source": "all", "subset": "all"}),
    ("Delta-level R3_test",
     {"level": "delta", "regime": "R3_test", "source": "all", "subset": "all"}),
    ("y-level test",
     {"level": "y",     "group":  "test",    "source": "all", "subset": "all"}),
)
_METRICS = ("mae", "spearman", "pr_auc")


def main() -> None:
    cells = {}
    for label, run in _RUNS.items():
        csv = _EXPERIMENTS / run / "perf_metrics.csv"
        if not csv.is_file():
            raise FileNotFoundError(csv)
        df = pd.read_csv(csv)
        cells[label] = {name: _filter_cell(df, where) for name, where in _CELLS}

    print("Single balanced-censored comparison — backbone: chemprop2d")
    for label, run in _RUNS.items():
        print(f"  {label:<14} {run}")
    print(f"n_splits: {_N_SPLITS}, df: {_N_SPLITS - 1}   "
          f"(paired vs Balanced-clip; MAE- favors Balanced, Spearman/PR-AUC+ favors Balanced)")
    print()

    for cell_name, _ in _CELLS:
        _print_cell(cell_name, {k: cells[k][cell_name] for k in _RUNS})
        print()


def _print_cell(name, cell) -> None:
    print(f"{name} (source=all, subset=all)")
    print("┌──────────┬──────────┬──────────┬──────────┬──────────┬───────────────────────┬───────────────────────┐")
    print("│ metric   │ MSE-clip │MSE-noclip│ Cens-clip│ Bal-clip │  Bal - MSEclip        │  Bal - MSEnoclip      │")
    print("│          │          │          │          │          │   Delta    p     sig  │   Delta    p     sig  │")
    print("├──────────┼──────────┼──────────┼──────────┼──────────┼───────────────────────┼───────────────────────┤")
    for metric in _METRICS:
        mc = cell["MSE-clip"][metric].to_numpy(dtype=np.float64)
        mn = cell["MSE-noclip"][metric].to_numpy(dtype=np.float64)
        cs = cell["Censored-clip"][metric].to_numpy(dtype=np.float64)
        bl = cell["Balanced-clip"][metric].to_numpy(dtype=np.float64)
        for arr, who in ((mc, "clip"), (mn, "noclip"), (cs, "cens"), (bl, "bal")):
            if np.isnan(arr).any():
                raise ValueError(f"NaN in {metric} for {who} cell {name!r}")
        d_clip, p_clip = _paired(bl, mc)
        d_ncl,  p_ncl  = _paired(bl, mn)
        label = "PR-AUC" if metric == "pr_auc" else metric.upper()
        print(
            f"│ {label:<8} │ {mc.mean():8.4f} │ {mn.mean():8.4f} │ {cs.mean():8.4f} │ {bl.mean():8.4f} │ "
            f"{d_clip:+8.4f} {p_clip:8.2e} {_sig(p_clip):<4} │ "
            f"{d_ncl:+8.4f} {p_ncl:8.2e} {_sig(p_ncl):<4} │"
        )
    print("└──────────┴──────────┴──────────┴──────────┴──────────┴───────────────────────┴───────────────────────┘")


def _paired(bal: np.ndarray, base: np.ndarray) -> tuple[float, float]:
    t_stat, p_val = ttest_rel(bal, base)
    return float(bal.mean() - base.mean()), float(p_val)


def _filter_cell(df: pd.DataFrame, where: dict) -> pd.DataFrame:
    mask = np.ones(len(df), dtype=bool)
    for col, val in where.items():
        mask &= (df[col].fillna("").astype(str) == val)
    out = df.loc[mask].copy()
    if len(out) != _N_SPLITS:
        raise ValueError(f"expected {_N_SPLITS} rows for {where}, got {len(out)}")
    out = out.sort_values("split").reset_index(drop=True)
    if list(out["split"].astype(int)) != list(range(_N_SPLITS)):
        raise ValueError(f"non-contiguous splits for {where}")
    return out


def _sig(p: float) -> str:
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"


if __name__ == "__main__":
    main()
