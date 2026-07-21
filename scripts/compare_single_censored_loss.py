"""scripts/compare_single_censored_loss.py — does the censored loss help Single?

Three chemprop2d Single runs, all seed 42 / ep3000 / same 10 splits, scored on
the same noclip eval universe (main_perf drops censored peptides, so all three
are measured on the identical uncensored set):

  MSE-clip      experiments/sp_chemprop_clip_ep3000
                clip pool, plain MSE — censored peptides kept but forced to +/-1.
  MSE-noclip    experiments/single_chemprop_noclip_ep3000
                noclip pool, plain MSE — censored peptides dropped (~228/split).
  Censored-clip experiments/single_chemprop_censored_clip_ep3000
                clip pool, censored MSE (src/censored_loss.py) — censored
                peptides kept, their +/-1 targets treated as one-sided bounds.

For each cell (source=all, subset=all) and metric, report the three per-split
means plus two paired two-sided t-tests (scipy.stats.ttest_rel, df=9):
  Cens - MSEclip    does treating the bound as a bound beat plain clip-MSE?
  Cens - MSEnoclip  does keeping+bounding the censored points match/beat
                    dropping them?

Delta sign: (Censored - baseline). MAE: negative favors Censored. Spearman /
PR-AUC: positive favors Censored. Same CV-dependence / n=10 caveats as
scripts/main_single_pair_paired_ttest.py.

Run:
    python scripts/compare_single_censored_loss.py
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


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------
def main() -> None:
    cells = {}
    for label, run in _RUNS.items():
        csv = _EXPERIMENTS / run / "perf_metrics.csv"
        if not csv.is_file():
            raise FileNotFoundError(csv)
        df = pd.read_csv(csv)
        cells[label] = {name: _filter_cell(df, where) for name, where in _CELLS}

    print("Single censored-loss comparison — backbone: chemprop2d")
    for label, run in _RUNS.items():
        print(f"  {label:<14} {run}")
    print(f"n_splits: {_N_SPLITS}, df: {_N_SPLITS - 1}   "
          f"(paired vs Censored-clip; MAE- favors censored, Spearman/PR-AUC+ favors censored)")
    print()

    for cell_name, _ in _CELLS:
        _print_cell(cell_name,
                    cells["MSE-clip"][cell_name],
                    cells["MSE-noclip"][cell_name],
                    cells["Censored-clip"][cell_name])
        print()


# ---------------------------------------------------------------------------
# Per-cell table
# ---------------------------------------------------------------------------
def _print_cell(name, mse_clip, mse_noclip, cens) -> None:
    print(f"{name} (source=all, subset=all)")
    print("┌──────────┬──────────┬──────────┬──────────┬───────────────────────┬───────────────────────┐")
    print("│ metric   │ MSE-clip │MSE-noclip│ Cens-clip│  Cens - MSEclip       │  Cens - MSEnoclip     │")
    print("│          │          │          │          │   Delta    p     sig  │   Delta    p     sig  │")
    print("├──────────┼──────────┼──────────┼──────────┼───────────────────────┼───────────────────────┤")
    for metric in _METRICS:
        c  = cens[metric].to_numpy(dtype=np.float64)
        mc = mse_clip[metric].to_numpy(dtype=np.float64)
        mn = mse_noclip[metric].to_numpy(dtype=np.float64)
        for arr, who in ((c, "Cens"), (mc, "MSEclip"), (mn, "MSEnoclip")):
            if np.isnan(arr).any():
                raise ValueError(f"NaN in {metric} for {who} cell {name!r}")
        d_clip, p_clip = _paired(c, mc)
        d_ncl,  p_ncl  = _paired(c, mn)
        label = "PR-AUC" if metric == "pr_auc" else metric.upper()
        print(
            f"│ {label:<8} │ {mc.mean():8.4f} │ {mn.mean():8.4f} │ {c.mean():8.4f} │ "
            f"{d_clip:+8.4f} {p_clip:8.2e} {_sig(p_clip):<4} │ "
            f"{d_ncl:+8.4f} {p_ncl:8.2e} {_sig(p_ncl):<4} │"
        )
    print("└──────────┴──────────┴──────────┴──────────┴───────────────────────┴───────────────────────┘")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _paired(cens: np.ndarray, base: np.ndarray) -> tuple[float, float]:
    """Return (mean delta = cens - base, two-sided paired p)."""
    t_stat, p_val = ttest_rel(cens, base)
    return float(cens.mean() - base.mean()), float(p_val)


def _filter_cell(df: pd.DataFrame, where: dict) -> pd.DataFrame:
    mask = np.ones(len(df), dtype=bool)
    for col, val in where.items():
        mask &= (df[col].fillna("").astype(str) == val)
    out = df.loc[mask].copy()
    if len(out) != _N_SPLITS:
        raise ValueError(f"expected {_N_SPLITS} rows for {where}, got {len(out)}")
    out = out.sort_values("split").reset_index(drop=True)
    splits = list(out["split"].astype(int))
    if splits != list(range(_N_SPLITS)):
        raise ValueError(f"non-contiguous splits for {where}: {splits}")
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
