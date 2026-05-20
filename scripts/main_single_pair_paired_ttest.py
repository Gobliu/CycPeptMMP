"""scripts/main_single_pair_paired_ttest.py — paired t-test Single vs Pair for one backbone.

For one backbone, pair per-split test-set metrics from
  experiments/single_<backbone>_clip_ep3000/perf_metrics.csv
  experiments/pair_<backbone>_noclip_ep3000/perf_metrics.csv
and report a paired two-sided t-test (scipy.stats.ttest_rel, df=9) per cell.

Cells reported (source=all, subset=all):
  - Delta-level R2_test  (level=delta, regime=R2_test)
  - Delta-level R3_test  (level=delta, regime=R3_test)
  - y-level test         (level=y,     group=test)
Metrics per cell: MAE, Spearman, PR-AUC.

Pairing convention: split-i Single paired with split-i Pair. Sign convention:
Delta = Pair_mean - Single_mean; ttest_rel(pair_vals, single_vals), so t and Delta
carry the same sign. Caveats (CV-fold dependence, n=10, no multiple-
comparisons correction) are documented in
docs/experiment/single-vs-pair-4-backbones.md; reproduces the per-backbone
rows in the R2_test / R3_test / y-level test tables there.

Run:
    python scripts/main_single_pair_paired_ttest.py
Switch backbones by editing BACKBONE under `if __name__ == "__main__":`.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


_REPO_ROOT   = pathlib.Path(__file__).resolve().parent.parent
_EXPERIMENTS = _REPO_ROOT / "experiments"
_N_SPLITS    = 10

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
def main(backbone: str) -> None:
    single_run  = _EXPERIMENTS / f"single_{backbone}_clip_ep3000"
    pair_run = _EXPERIMENTS / f"pair_{backbone}_noclip_ep3000"
    single_csv  = single_run  / "perf_metrics.csv"
    pair_csv = pair_run / "perf_metrics.csv"
    for p in (single_csv, pair_csv):
        if not p.is_file():
            raise FileNotFoundError(p)

    single_df  = pd.read_csv(single_csv)
    pair_df = pd.read_csv(pair_csv)

    print(f"Single vs Pair paired t-test - backbone: {backbone}")
    print(f"Single run: {single_run.name}")
    print(f"Pair run:   {pair_run.name}")
    print(f"n_splits: {_N_SPLITS}, df: {_N_SPLITS - 1}")
    print()

    for cell_name, cell_filter in _CELLS:
        single_cell  = _filter_cell(single_df,  cell_filter)
        pair_cell = _filter_cell(pair_df, cell_filter)
        _print_cell_table(cell_name, single_cell, pair_cell)
        print()


# ---------------------------------------------------------------------------
# Per-cell driver
# ---------------------------------------------------------------------------
def _print_cell_table(name: str, single: pd.DataFrame, pair: pd.DataFrame) -> None:
    rows = []
    for metric in _METRICS:
        single_vals  = single[metric].to_numpy(dtype=np.float64)
        pair_vals = pair[metric].to_numpy(dtype=np.float64)
        if np.isnan(single_vals).any() or np.isnan(pair_vals).any():
            raise ValueError(f"NaN in {metric} for cell {name!r}")
        t_stat, p_val = ttest_rel(pair_vals, single_vals)
        rows.append({
            "metric": "PR-AUC" if metric == "pr_auc" else metric.upper(),
            "single":     float(single_vals.mean()),
            "pair":    float(pair_vals.mean()),
            "delta":  float(pair_vals.mean() - single_vals.mean()),
            "t":      float(t_stat),
            "p":      float(p_val),
            "sig":    _sig_star(float(p_val)),
        })

    print(f"{name} (source=all, subset=all)")
    print("┌──────────┬────────┬────────┬──────────┬─────────┬──────────┬──────┐")
    print("│ metric   │ Single │  Pair  │  Delta   │    t    │     p    │ sig  │")
    print("├──────────┼────────┼────────┼──────────┼─────────┼──────────┼──────┤")
    for r in rows:
        print(
            f"│ {r['metric']:<8} │ {r['single']:6.4f} │ {r['pair']:6.4f} │ "
            f"{r['delta']:+8.4f} │ {r['t']:+7.3f} │ {r['p']:8.2e} │ {r['sig']:<4} │"
        )
    print("└──────────┴────────┴────────┴──────────┴─────────┴──────────┴──────┘")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _filter_cell(df: pd.DataFrame, where: dict) -> pd.DataFrame:
    mask = np.ones(len(df), dtype=bool)
    for col, val in where.items():
        mask &= (df[col].fillna("").astype(str) == val)
    out = df.loc[mask].copy()
    n = len(out)
    if n != _N_SPLITS:
        raise ValueError(f"expected {_N_SPLITS} rows for {where}, got {n}")
    out = out.sort_values("split").reset_index(drop=True)
    splits = list(out["split"].astype(int))
    if splits != list(range(_N_SPLITS)):
        raise ValueError(f"non-contiguous splits for {where}: {splits}")
    return out


def _sig_star(p: float) -> str:
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"


if __name__ == "__main__":
    # One of: chemprop, gin_vn, graphgps, attentivefp, painn3d.
    # painn3d ep3000 has not been swept yet -- the script will fast-fail.
    BACKBONE = "chemprop"
    main(BACKBONE)
