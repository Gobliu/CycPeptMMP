"""scripts/main_sp_mmp_paired_ttest.py — paired t-test SP vs MMP for one backbone.

For one backbone, pair per-split test-set metrics from
  experiments/sp_<backbone>_clip_ep3000/perf_metrics.csv
  experiments/mmp_<backbone>_noclip_ep3000/perf_metrics.csv
and report a paired two-sided t-test (scipy.stats.ttest_rel, df=9) per cell.

Cells reported (source=all, subset=all):
  - Delta-level R2_test  (level=delta, regime=R2_test)
  - Delta-level R3_test  (level=delta, regime=R3_test)
  - y-level test         (level=y,     group=test)
Metrics per cell: MAE, Spearman, PR-AUC.

Pairing convention: split-i SP paired with split-i MMP. Sign convention:
Delta = MMP_mean - SP_mean; ttest_rel(mmp_vals, sp_vals), so t and Delta
carry the same sign. Caveats (CV-fold dependence, n=10, no multiple-
comparisons correction) are documented in
docs/experiment/sp-vs-mmp-4-backbones.md; reproduces the per-backbone
rows in the R2_test / R3_test / y-level test tables there.

Run:
    python scripts/main_sp_mmp_paired_ttest.py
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
    sp_run  = _EXPERIMENTS / f"sp_{backbone}_clip_ep3000"
    mmp_run = _EXPERIMENTS / f"mmp_{backbone}_noclip_ep3000"
    sp_csv  = sp_run  / "perf_metrics.csv"
    mmp_csv = mmp_run / "perf_metrics.csv"
    for p in (sp_csv, mmp_csv):
        if not p.is_file():
            raise FileNotFoundError(p)

    sp_df  = pd.read_csv(sp_csv)
    mmp_df = pd.read_csv(mmp_csv)

    print(f"SP vs MMP paired t-test - backbone: {backbone}")
    print(f"SP run:  {sp_run.name}")
    print(f"MMP run: {mmp_run.name}")
    print(f"n_splits: {_N_SPLITS}, df: {_N_SPLITS - 1}")
    print()

    for cell_name, cell_filter in _CELLS:
        sp_cell  = _filter_cell(sp_df,  cell_filter)
        mmp_cell = _filter_cell(mmp_df, cell_filter)
        _print_cell_table(cell_name, sp_cell, mmp_cell)
        print()


# ---------------------------------------------------------------------------
# Per-cell driver
# ---------------------------------------------------------------------------
def _print_cell_table(name: str, sp: pd.DataFrame, mmp: pd.DataFrame) -> None:
    rows = []
    for metric in _METRICS:
        sp_vals  = sp[metric].to_numpy(dtype=np.float64)
        mmp_vals = mmp[metric].to_numpy(dtype=np.float64)
        if np.isnan(sp_vals).any() or np.isnan(mmp_vals).any():
            raise ValueError(f"NaN in {metric} for cell {name!r}")
        t_stat, p_val = ttest_rel(mmp_vals, sp_vals)
        rows.append({
            "metric": "PR-AUC" if metric == "pr_auc" else metric.upper(),
            "sp":     float(sp_vals.mean()),
            "mmp":    float(mmp_vals.mean()),
            "delta":  float(mmp_vals.mean() - sp_vals.mean()),
            "t":      float(t_stat),
            "p":      float(p_val),
            "sig":    _sig_star(float(p_val)),
        })

    print(f"{name} (source=all, subset=all)")
    print("┌──────────┬────────┬────────┬──────────┬─────────┬──────────┬──────┐")
    print("│ metric   │  SP    │  MMP   │  Delta   │    t    │     p    │ sig  │")
    print("├──────────┼────────┼────────┼──────────┼─────────┼──────────┼──────┤")
    for r in rows:
        print(
            f"│ {r['metric']:<8} │ {r['sp']:6.4f} │ {r['mmp']:6.4f} │ "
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
