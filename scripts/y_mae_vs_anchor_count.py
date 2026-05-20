"""y-level MAE stratified by anchor-edge count per test peptide.

Question
--------
The y-level table in `docs/experiment/single-vs-pair-4-backbones.md` shows Pair
beating Single at the per-peptide level. Is this advantage driven mainly by
*anchor-averaging*?

  - Single predicts y for each peptide directly from the model: one forward
    pass per peptide, no averaging.
  - Pair predicts pair-level Delta_y. The per-peptide y for a held-out
    peptide P is reconstructed via `delta_y_to_y`: for each R2_test edge
    (P, T) where T is a train anchor, one estimate is
        y_pred(P | T) = y_true(T) + signed Delta_pred(P, T).
    The final y_pred(P) is the *mean* over all such anchor estimates.

If Pair's y-level advantage came purely from this averaging, then
peptides with more anchor edges should show a bigger Pair-vs-Single gap. A
test peptide with anchor count = 1 would not get any noise reduction.

Three MAEs are computed, all peptide-uniform (each peptide contributes
one number to the mean):
  - Single_MAE          = mean over P of |y_single(P) - y_true(P)|
  - Pair_1anchor_MAE = mean over P of (mean over T of |y_pred(P|T) - y_true(P)|)
  - Pair_full_MAE    = mean over P of |y_mmp_avg(P) - y_true(P)|

`Pair_1anchor_MAE` strips out the averaging benefit by averaging the
per-anchor errors *within* each peptide before averaging across
peptides. By Jensen's inequality, Pair_full_MAE <= Pair_1anchor_MAE, and
the spread between them measures how much the anchor-averaging step
buys above and beyond the per-pair Delta predictor's quality.

Output
------
For one (Single, Pair) backbone pair, this script collects all 10 splits'
test peptides, computes per-peptide errors for Single, Pair single-anchor,
and Pair averaged, attaches the anchor count = number of R2_test edges
where the peptide is the held-out endpoint, then aggregates MAE per
anchor-count bin.

Run
---
The Pair run's `per_pair_predictions.pkl` files must be readable in the
current Python env (numpy ABI must match the writer env). Use the env
that the inference was run under:

  conda activate chemprop      # for chemprop2d backbone
  conda activate mmp-unified   # for attentivefp / gin_vn / graphgps / painn3d

  python scripts/y_mae_vs_anchor_count.py

Edit constants under `if __name__ == "__main__":` to switch backbones.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# Data paths (fixed for this project)
# ---------------------------------------------------------------------------
DATA_DIR = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
SPLIT_CSV = DATA_DIR / "CycPeptMPDB-4D_postWuXi.csv"
SOURCE_NAMES = ("kelly", "townsend", "furukawa", "naylor", "wang")
NOCLIP_SOURCES = {
    name: {
        "graph_pkl": str(DATA_DIR / f"{name}_noclip_pair_graph.pkl"),
        "pair_dist_cutoff": 3,
    }
    for name in SOURCE_NAMES
}

# Wong colorblind-friendly palette
COLOR_Single    = "#0072B2"   # blue
COLOR_Pair   = "#D55E00"   # vermillion
COLOR_DELTA = "#000000"


# ---------------------------------------------------------------------------
# Top-level: per-(split, peptide) table -> bin summary -> plot
# ---------------------------------------------------------------------------
def collect_per_peptide_table(
    single_dir: pathlib.Path,
    pair_dir: pathlib.Path,
    n_splits: int,
) -> pd.DataFrame:
    """One row per (split, held-out test peptide) with Single, Pair-full, Pair-1anchor.

    Columns:
        split, pid, n_anchors, y_true, y_single, y_pair,
        abs_err_single, abs_err_mmp_full, abs_err_mmp_1anchor, delta_err
    where:
        abs_err_single          = |y_single - y_true|
        abs_err_mmp_full    = |y_mmp_avg - y_true|       (averaging benefit included)
        abs_err_mmp_1anchor = mean_T |y_pred(P|T) - y_true(P)|  (no averaging)
        delta_err           = abs_err_mmp_full - abs_err_single  (negative -> Pair wins)
    Test peptides with zero R2_test anchors are excluded.
    """
    peptides = pd.read_csv(SPLIT_CSV)
    pampa_true = dict(zip(
        peptides["CycPeptMPDB_ID"].astype(int),
        peptides["PAMPA_norm"].astype(float),
    ))

    pieces = []
    for split_k in range(n_splits):
        single_csv  = single_dir  / f"split{split_k}" / "run_0" / "per_peptide_predictions.csv"
        pair_pkl = pair_dir / f"split{split_k}" / "run_0" / "per_pair_predictions.pkl"
        if not single_csv.exists():
            raise FileNotFoundError(f"split {split_k}: missing {single_csv}")
        if not pair_pkl.exists():
            raise FileNotFoundError(f"split {split_k}: missing {pair_pkl}")

        train_pids, test_pids = _split_roles(peptides, split_k)
        single_pred = _load_sp_predictions(single_csv)
        pair_recon = _reconstruct_mmp_y_test_with_per_anchor(
            pair_pkl=pair_pkl, pampa_true=pampa_true,
            train_pids=train_pids, test_pids=test_pids, split_k=split_k,
        )

        for _, row in pair_recon.iterrows():
            pid = int(row["pid"])
            n_anchors = int(row["n_neighbors"])
            if n_anchors == 0:
                continue
            if pid not in single_pred:
                continue
            y_true = pampa_true[pid]
            y_single   = single_pred[pid]
            y_pair  = float(row["y_pred"])
            abs_err_single = abs(y_single - y_true)
            abs_err_mmp_full = abs(y_pair - y_true)
            abs_err_mmp_1anchor = float(row["mean_abs_err_per_anchor"])
            pieces.append({
                "split":                split_k,
                "pid":                  pid,
                "n_anchors":            n_anchors,
                "y_true":               y_true,
                "y_single":                 y_single,
                "y_pair":                y_pair,
                "abs_err_single":           abs_err_single,
                "abs_err_mmp_full":     abs_err_mmp_full,
                "abs_err_mmp_1anchor":  abs_err_mmp_1anchor,
                "delta_err":            abs_err_mmp_full - abs_err_single,
            })

    return pd.DataFrame(pieces)


def bin_and_summarize(
    df: pd.DataFrame,
    bin_edges: list[int],
) -> pd.DataFrame:
    """Aggregate per-peptide errors into bins by anchor count.

    Columns:
        bin_label, lo, hi, n_peptides, median_anchors,
        mae_single, mae_mmp_1anchor, mae_mmp_full,
        delta_mae_full        = mae_mmp_full - mae_single        (Pair full vs Single)
        delta_mae_1anchor     = mae_mmp_1anchor - mae_single     (Pair single vs Single)
        averaging_benefit     = mae_mmp_full - mae_mmp_1anchor  (<=0, by Jensen)
        frac_mmp_wins         = fraction of peptides where Pair full < Single
    """
    rows = []
    for i, lo in enumerate(bin_edges):
        hi = bin_edges[i + 1] if i + 1 < len(bin_edges) else None
        if hi is None:
            mask = df["n_anchors"] >= lo
            label = f">={lo}"
        elif hi - 1 == lo:
            mask = df["n_anchors"] == lo
            label = f"{lo}"
        else:
            mask = (df["n_anchors"] >= lo) & (df["n_anchors"] < hi)
            label = f"{lo}-{hi - 1}"

        sub = df.loc[mask]
        if len(sub) == 0:
            continue
        mae_single = float(sub["abs_err_single"].mean())
        mae_mmp_full = float(sub["abs_err_mmp_full"].mean())
        mae_mmp_1anchor = float(sub["abs_err_mmp_1anchor"].mean())
        rows.append({
            "bin_label":         label,
            "lo":                lo,
            "hi":                hi if hi is not None else int(df["n_anchors"].max()) + 1,
            "n_peptides":        int(len(sub)),
            "median_anchors":    int(sub["n_anchors"].median()),
            "mae_single":            mae_single,
            "mae_mmp_1anchor":   mae_mmp_1anchor,
            "mae_mmp_full":      mae_mmp_full,
            "delta_mae_full":    mae_mmp_full - mae_single,
            "delta_mae_1anchor": mae_mmp_1anchor - mae_single,
            "averaging_benefit": mae_mmp_full - mae_mmp_1anchor,
            "frac_mmp_wins":     float((sub["delta_err"] < 0).mean()),
        })
    return pd.DataFrame(rows)


def plot_mae_vs_anchor_count(
    summary: pd.DataFrame,
    out_path: pathlib.Path,
    title_prefix: str,
) -> None:
    """Two-panel plot:
      left  — Single, Pair_1anchor, Pair_full MAE bars per anchor-count bin
      right — Delta MAE (full vs Single) and Delta MAE (1anchor vs Single) bars

    A flat `delta_mae_full` across bins argues against the pure
    anchor-averaging hypothesis; `mae_mmp_1anchor <= mae_single` would say
    per-pair Delta is intrinsically better than Single's direct prediction.
    """
    fig, (ax_mae, ax_d) = plt.subplots(1, 2, figsize=(16, 6))

    x = np.arange(len(summary))
    width = 0.27
    ax_mae.bar(x - width, summary["mae_single"],           width, color=COLOR_Single,        label="Single")
    ax_mae.bar(x,         summary["mae_mmp_1anchor"], width, color="#56B4E9",       label="Pair 1-anchor")
    ax_mae.bar(x + width, summary["mae_mmp_full"],    width, color=COLOR_Pair,       label="Pair full (averaged)")
    ax_mae.set_xticks(x)
    ax_mae.set_xticklabels(summary["bin_label"], fontsize=13)
    ax_mae.set_xlabel("# anchor edges per test peptide (R2_test)", fontsize=16)
    ax_mae.set_ylabel("mean |y_pred - y_true|", fontsize=16)
    ax_mae.set_title(f"{title_prefix}: per-peptide MAE by anchor count", fontsize=18)
    ax_mae.legend(fontsize=13, loc="upper right")
    ax_mae.tick_params(axis="y", labelsize=13)

    ax_n = ax_mae.twinx()
    ax_n.plot(x, summary["n_peptides"], color="gray", marker="o",
              markersize=8, linestyle=":", linewidth=2)
    ax_n.set_ylabel("# peptides in bin (gray dotted)", fontsize=16, color="gray")
    ax_n.tick_params(axis="y", labelsize=13, colors="gray")

    width_d = 0.4
    ax_d.bar(x - width_d / 2, summary["delta_mae_1anchor"], width_d,
             color="#56B4E9", label="Pair 1-anchor - Single")
    ax_d.bar(x + width_d / 2, summary["delta_mae_full"], width_d,
             color=COLOR_Pair, label="Pair full - Single")
    ax_d.axhline(0, color="gray", linewidth=0.8)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(summary["bin_label"], fontsize=13)
    ax_d.set_xlabel("# anchor edges per test peptide (R2_test)", fontsize=16)
    ax_d.set_ylabel("Delta MAE (negative -> Pair wins)", fontsize=16)
    ax_d.set_title(f"{title_prefix}: Pair gain over Single by anchor count", fontsize=18)
    ax_d.legend(fontsize=13, loc="upper right")
    ax_d.tick_params(axis="y", labelsize=13)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Helpers (per-split loaders)
# ---------------------------------------------------------------------------
def _split_roles(
    peptides: pd.DataFrame,
    split_k: int,
) -> tuple[set[int], set[int]]:
    """Return (train_pids, test_pids) for the given split index."""
    role_col = f"strat_split_{split_k}"
    if role_col not in peptides.columns:
        raise KeyError(f"split CSV missing column {role_col!r}")
    roles = dict(zip(
        peptides["CycPeptMPDB_ID"].astype(int),
        peptides[role_col],
    ))
    train_pids = {pid for pid, r in roles.items() if r == "train"}
    test_pids  = {pid for pid, r in roles.items() if r == "test"}
    return train_pids, test_pids


def _load_sp_predictions(single_csv: pathlib.Path) -> dict[int, float]:
    single = pd.read_csv(single_csv)
    return dict(zip(
        single["CycPeptMPDB_ID"].astype(int),
        single["pred"].astype(float),
    ))


def _reconstruct_mmp_y_test_with_per_anchor(
    *,
    pair_pkl: pathlib.Path,
    pampa_true: dict[int, float],
    train_pids: set[int],
    test_pids: set[int],
    split_k: int,
) -> pd.DataFrame:
    """Reconstruct Pair y_pred per test peptide AND keep per-anchor errors.

    Inlines the same averaging logic as `delta_y_to_y` but also computes
    `mean_abs_err_per_anchor` per peptide (mean over T of single-anchor
    |y_pred(P|T) - y_true(P)|) — this is the no-averaging baseline.

    Returns DataFrame with: pid, y_pred (mean reconstruction),
    n_neighbors, mean_abs_err_per_anchor.
    """
    pkl = pd.read_pickle(pair_pkl)
    r2_test = pkl[pkl["regime"] == "R2_test"]
    if len(r2_test) == 0:
        raise ValueError(
            f"split {split_k}: no R2_test rows in {pair_pkl}"
        )

    estimates: dict[int, list[float]] = {}
    per_anchor_abs_err: dict[int, list[float]] = {}
    for i, j, delta in zip(
        r2_test["id_i"].astype(int),
        r2_test["id_j"].astype(int),
        r2_test["delta_y_pred"].astype(float),
    ):
        if i in test_pids and j in train_pids:
            est = pampa_true[j] + delta
            err = abs(est - pampa_true[i])
            estimates.setdefault(i, []).append(est)
            per_anchor_abs_err.setdefault(i, []).append(err)
        elif j in test_pids and i in train_pids:
            est = pampa_true[i] - delta
            err = abs(est - pampa_true[j])
            estimates.setdefault(j, []).append(est)
            per_anchor_abs_err.setdefault(j, []).append(err)

    rows = []
    for pid in sorted(test_pids):
        vals = estimates.get(pid, [])
        errs = per_anchor_abs_err.get(pid, [])
        rows.append({
            "pid":                     pid,
            "y_pred":                  float(np.mean(vals)) if vals else float("nan"),
            "n_neighbors":             len(vals),
            "mean_abs_err_per_anchor": float(np.mean(errs)) if errs else float("nan"),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # ---- Configuration: edit these to switch backbones ----
    PAIRINGS = [
        ("chemprop",    "single_chemprop_clip_ep3000",    "pair_chemprop_noclip_ep3000"),
        ("gin_vn",      "single_gin_vn_clip_ep3000",      "pair_gin_vn_noclip_ep3000"),
        ("graphgps",    "single_graphgps_clip_ep3000",    "pair_graphgps_noclip_ep3000"),
        ("attentivefp", "single_attentivefp_clip_ep3000", "pair_attentivefp_noclip_ep3000"),
    ]
    N_SPLITS  = 10
    BIN_EDGES = [1, 2, 3, 5, 10, 20, 50]   # half-open lower edges; last is open-ended

    out_dir = _REPO_ROOT / "docs" / "experiment" / "figures"

    for backbone, single_run, pair_run in PAIRINGS:
        single_dir   = _REPO_ROOT / "experiments" / single_run
        pair_dir  = _REPO_ROOT / "experiments" / pair_run
        fig_path = out_dir / f"y_mae_vs_anchor_count_{backbone}.png"

        print("\n" + "=" * 80)
        print(f"backbone={backbone}  Single={single_run}  Pair={pair_run}")
        print("=" * 80)

        df = collect_per_peptide_table(single_dir, pair_dir, N_SPLITS)
        print(
            f"collected {len(df)} (split, pid) rows across {N_SPLITS} splits"
            f"; anchor count: min={df['n_anchors'].min()},"
            f" median={int(df['n_anchors'].median())},"
            f" max={df['n_anchors'].max()}"
        )

        single_mae      = float(df["abs_err_single"].mean())
        pair_1anchor = float(df["abs_err_mmp_1anchor"].mean())
        pair_full    = float(df["abs_err_mmp_full"].mean())
        total_gap   = pair_full - single_mae
        avg_benefit = pair_full - pair_1anchor
        intrinsic   = pair_1anchor - single_mae
        share_avg   = (avg_benefit / total_gap * 100) if total_gap != 0 else float("nan")
        share_int   = (intrinsic   / total_gap * 100) if total_gap != 0 else float("nan")

        print("--- Headline (peptide-uniform) ---")
        print(f"  Single_MAE           = {single_mae:.4f}")
        print(f"  Pair_1anchor_MAE  = {pair_1anchor:.4f}    (no averaging)")
        print(f"  Pair_full_MAE     = {pair_full:.4f}    (anchor-averaged)")
        print(f"  Delta vs Single, 1anchor  = {intrinsic:+.4f}    ({share_int:5.1f}% of total)")
        print(f"  Delta vs Single, full     = {total_gap:+.4f}")
        print(f"  Averaging benefit     = {avg_benefit:+.4f}    ({share_avg:5.1f}% of total)")

        print(f"--- Binned summary (BIN_EDGES={BIN_EDGES}) ---")
        summary = bin_and_summarize(df, BIN_EDGES)
        print(summary.to_string(index=False))

        plot_mae_vs_anchor_count(summary, fig_path, title_prefix=backbone)
        print(f"figure saved -> {fig_path}")
