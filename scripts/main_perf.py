"""scripts/main_perf.py — dump every metric slice for one training run.

For one trained run (mode = single or pair), compute Delta-level and y-level
metrics on the noclip eval universe and write one tidy CSV per run.

Output CSV columns:
    split, level, regime, group, source, subset, n, n_pos,
    mae, spearman, pr_auc

  level == "delta"
    regime in {R2_val, R2_test, R3_val, R3_test}
    group  is ""
    subset in {all, dist=1, dist=1,<axis>}   # axis = stereo/methyl/residue/...

  level == "y"
    regime is ""
    group  in {val, test}
    subset == "all"

  source in {all, kelly, townsend, furukawa, naylor, wang}

Rows with n == 0 are skipped (no edges / peptides in that cell).

Eval universe is always the noclip pair graphs over the 5 sources,
independent of how the model was trained (clip or noclip). For Single, we
restrict edges to those where both endpoints have a prediction; for
Pair, we look up Delta_pred from per_pair_predictions.pkl by
(id_i, id_j, regime). The edge identity and source label come from
``load_edge_pools`` either way so the two CSVs share the same row
vocabulary and can be paired by joining on
(split, level, regime, group, source, subset).

Run:
    conda activate ensemformer
    python scripts/main_perf.py --mode single  --baseline-dir experiments/single_chemprop_clip
    python scripts/main_perf.py --mode pair --baseline-dir experiments/pair_<run>
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.pair_edge_sampler import load_edge_pools                # noqa: E402
from src.performance_metrics import (                            # noqa: E402
    compute_mae,
    compute_pr_auc,
    compute_spearman,
    delta_y_to_y,
    y_to_delta_y,
)


# ---------------------------------------------------------------------------
# Eval universe: noclip pair graphs over the 5 sources.
# ---------------------------------------------------------------------------
DATA_DIR  = pathlib.Path("/home/liuw/GitHub/Data/CycPeptMPDB_4D")
SPLIT_CSV = DATA_DIR / "CycPeptMPDB-4D_postWuXi.csv"
SOURCE_NAMES = ("kelly", "townsend", "furukawa", "naylor", "wang")
NOCLIP_SOURCES = {
    name: {"graph_pkl": str(DATA_DIR / f"{name}_noclip_pair_graph.pkl"),
           "pair_dist_cutoff": 3}
    for name in SOURCE_NAMES
}

DELTA_REGIMES = ("R2_val", "R2_test", "R3_val", "R3_test")
Y_GROUPS      = ("val", "test")

TAU      = 0.21   # PR-AUC cutoff for pair-Delta on SCALED pampa_diff: 90% noise-floor
                 # threshold (= 0.43 RAW). Was 0.43 (raw value on scaled Δ) = ~2x too strict.
                 # See docs/design/noise-floor-derivation.md.
Y_CUTOFF = 0.0    # PR-AUC cutoff for per-peptide y (PAMPA_norm midpoint)

CSV_COLUMNS = (
    "split", "level", "regime", "group", "source", "subset",
    "n", "n_pos", "mae", "spearman", "pr_auc",
)


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("--mode", choices=("single", "pair"), required=True)
    parser.add_argument(
        "--baseline-dir", type=pathlib.Path, required=True,
        help="dir containing split<k>/run_<v>/ with prediction artifacts",
    )
    parser.add_argument("--run-version", type=int, default=0)
    parser.add_argument(
        "--out", type=pathlib.Path, default=None,
        help="CSV path (default: <baseline-dir>/perf_metrics.csv)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    out_path = args.out or args.baseline_dir / "perf_metrics.csv"

    peptides = pd.read_csv(SPLIT_CSV)
    pampa_true_all = dict(zip(
        peptides["CycPeptMPDB_ID"].astype(int),
        peptides["PAMPA_norm"].astype(float),
    ))

    rows: list[dict] = []
    for split_k in range(10):
        run_dir = args.baseline_dir / f"split{split_k}" / f"run_{args.run_version}"
        if not run_dir.is_dir():
            logging.info("split %d: %s missing — skipping", split_k, run_dir)
            continue

        rows.extend(_collect_one_split(
            mode=args.mode, run_dir=run_dir, split_k=split_k,
            peptides=peptides, pampa_true=pampa_true_all,
        ))

    df = pd.DataFrame(rows, columns=list(CSV_COLUMNS))
    df.to_csv(out_path, index=False)
    logging.info("wrote %s (%d rows)", out_path, len(df))


# ---------------------------------------------------------------------------
# Per-split driver
# ---------------------------------------------------------------------------
def _collect_one_split(
    *,
    mode: str,
    run_dir: pathlib.Path,
    split_k: int,
    peptides: pd.DataFrame,
    pampa_true: dict[int, float],
) -> list[dict]:
    role_col = f"strat_split_{split_k}"
    if role_col not in peptides.columns:
        raise KeyError(f"split CSV missing {role_col!r}")
    roles = dict(zip(peptides["CycPeptMPDB_ID"].astype(int), peptides[role_col]))
    train_pids = {pid for pid, r in roles.items() if r == "train"}
    val_pids   = {pid for pid, r in roles.items() if r == "val"}
    test_pids  = {pid for pid, r in roles.items() if r == "test"}

    edge_pools, peptide_source = load_edge_pools(
        SPLIT_CSV, NOCLIP_SOURCES, split_k=split_k,
    )

    delta_table = _build_delta_table(
        mode=mode, run_dir=run_dir, edge_pools=edge_pools,
        pampa_true=pampa_true, train_pids=train_pids,
    )
    y_table = _build_y_table(
        mode=mode, run_dir=run_dir,
        delta_table=delta_table, pampa_true=pampa_true,
        train_pids=train_pids, val_pids=val_pids, test_pids=test_pids,
        peptide_source=peptide_source,
    )

    rows: list[dict] = []
    rows.extend(_metric_rows_delta(split_k, delta_table))
    rows.extend(_metric_rows_y(split_k, y_table))
    logging.info(
        "split %d: %d delta edges, %d y peptides -> %d metric rows",
        split_k, len(delta_table), len(y_table), len(rows),
    )
    return rows


# ---------------------------------------------------------------------------
# Flat-table builders (mode-specific) -> mode-agnostic slicing below
# ---------------------------------------------------------------------------
def _build_delta_table(
    *,
    mode: str,
    run_dir: pathlib.Path,
    edge_pools: dict[str, pd.DataFrame],
    pampa_true: dict[int, float],
    train_pids: set[int],
) -> pd.DataFrame:
    """Flat edge-level predictions for the 4 eval regimes.

    Columns: regime, source, dis, type, id_i, id_j, delta_y_pred, delta_y_true
    """
    if mode == "pair":
        pkl_df = pd.read_pickle(run_dir / "per_pair_predictions.pkl")
        # (id_i, id_j, regime) -> Delta_pred. Ignore the pkl's own source/type
        # columns; we re-derive source from load_edge_pools and type from
        # the edges' 'events' field so Single and Pair rows share the same
        # vocabulary.
        pred_map = {
            (int(r["id_i"]), int(r["id_j"]), str(r["regime"])): float(r["delta_y_pred"])
            for _, r in pkl_df.iterrows()
        }
        y_pred = None
    else:                                  # mode == "single"
        single = pd.read_csv(run_dir / "per_peptide_predictions.csv")
        y_pred = dict(zip(
            single["CycPeptMPDB_ID"].astype(int),
            single["pred"].astype(float),
        ))
        pred_map = None

    pieces = []
    for regime in DELTA_REGIMES:
        edges = edge_pools[regime]
        if len(edges) == 0:
            continue

        if mode == "single":
            # Restrict to edges where both endpoints have a Single prediction.
            mask = (edges["id_i"].astype(int).isin(y_pred)
                    & edges["id_j"].astype(int).isin(y_pred))
            edges = edges[mask].reset_index(drop=True)
            if len(edges) == 0:
                continue
            delta_pred = y_to_delta_y(
                y_pred, edges, regime, pampa_true, train_pids,
            )
        else:                              # pair
            delta_pred = np.array(
                [pred_map.get((int(i), int(j), regime), np.nan)
                 for i, j in zip(edges["id_i"], edges["id_j"])],
                dtype=np.float64,
            )
            keep = ~np.isnan(delta_pred)
            if not keep.all():
                logging.warning(
                    "regime %s: %d edges missing from Pair pkl — dropping",
                    regime, int((~keep).sum()),
                )
                edges = edges.loc[keep].reset_index(drop=True)
                delta_pred = delta_pred[keep]
            if len(edges) == 0:
                continue

        pieces.append(pd.DataFrame({
            "regime":       regime,
            "source":       edges["source"].to_numpy(),
            "dis":          edges["dis"].astype(int).to_numpy(),
            "type":         [_extract_type(ev) for ev in edges["events"]],
            "id_i":         edges["id_i"].astype(int).to_numpy(),
            "id_j":         edges["id_j"].astype(int).to_numpy(),
            "delta_y_pred": delta_pred,
            "delta_y_true": edges["pampa_diff"].astype(float).to_numpy(),
        }))

    if not pieces:
        return pd.DataFrame(columns=[
            "regime", "source", "dis", "type",
            "id_i", "id_j", "delta_y_pred", "delta_y_true",
        ])
    return pd.concat(pieces, ignore_index=True)


def _build_y_table(
    *,
    mode: str,
    run_dir: pathlib.Path,
    delta_table: pd.DataFrame,
    pampa_true: dict[int, float],
    train_pids: set[int],
    val_pids: set[int],
    test_pids: set[int],
    peptide_source: dict[int, str],
) -> pd.DataFrame:
    """Per-peptide y predictions.

    Columns: pid, role, source, y_true, y_pred
    """
    if mode == "single":
        single = pd.read_csv(run_dir / "per_peptide_predictions.csv")
        single = single.rename(columns={
            "CycPeptMPDB_ID": "pid", "pred": "y_pred", "true": "y_true",
        })
        single["pid"] = single["pid"].astype(int)
        single = single[single["role"].isin(Y_GROUPS)].reset_index(drop=True)
        single["source"] = single["pid"].map(peptide_source)
        # Drop peptides absent from the noclip pair-graph universe so Single
        # and Pair report on the same peptide set per source.
        single = single.dropna(subset=["source"]).reset_index(drop=True)
        return single[["pid", "role", "source", "y_true", "y_pred"]]

    # mode == "pair": reconstruct y via R2 edges.
    pieces = []
    for group, pids in (("val", val_pids), ("test", test_pids)):
        regime = f"R2_{group}"
        edges = delta_table[delta_table["regime"] == regime]
        if edges.empty:
            continue
        recon = delta_y_to_y(
            predictions=edges, pampa_true=pampa_true,
            train_pids=train_pids, query_pids=pids,
        )
        recon["role"] = group
        pieces.append(recon)
    if not pieces:
        return pd.DataFrame(columns=["pid", "role", "source", "y_true", "y_pred"])
    recon = pd.concat(pieces, ignore_index=True)
    recon = recon.dropna(subset=["y_pred"]).reset_index(drop=True)
    recon["pid"] = recon["pid"].astype(int)
    recon["source"] = recon["pid"].map(peptide_source)
    recon = recon.dropna(subset=["source"]).reset_index(drop=True)
    recon["y_true"] = recon["pid"].map(pampa_true)
    return recon[["pid", "role", "source", "y_true", "y_pred"]]


# ---------------------------------------------------------------------------
# Metric slicing
# ---------------------------------------------------------------------------
def _metric_rows_delta(split_k: int, delta_table: pd.DataFrame) -> list[dict]:
    """One row per (regime x source x subset) cell."""
    if delta_table.empty:
        return []
    out: list[dict] = []
    for regime in DELTA_REGIMES:
        df_r = delta_table[delta_table["regime"] == regime]
        if df_r.empty:
            continue
        for source in ("all", *SOURCE_NAMES):
            df_s = df_r if source == "all" else df_r[df_r["source"] == source]
            if df_s.empty:
                continue
            out.append(_score_delta(split_k, regime, source, "all", df_s))
            df_d1 = df_s[df_s["dis"] == 1]
            if df_d1.empty:
                continue
            out.append(_score_delta(split_k, regime, source, "dist=1", df_d1))
            for axis in sorted(df_d1["type"].unique()):
                df_t = df_d1[df_d1["type"] == axis]
                if df_t.empty:
                    continue
                out.append(_score_delta(
                    split_k, regime, source, f"dist=1,{axis}", df_t,
                ))
    return out


def _metric_rows_y(split_k: int, y_table: pd.DataFrame) -> list[dict]:
    """One row per (group x source) cell."""
    if y_table.empty:
        return []
    out: list[dict] = []
    for group in Y_GROUPS:
        df_g = y_table[y_table["role"] == group]
        if df_g.empty:
            continue
        for source in ("all", *SOURCE_NAMES):
            df_s = df_g if source == "all" else df_g[df_g["source"] == source]
            if df_s.empty:
                continue
            pred = df_s["y_pred"].to_numpy(dtype=np.float64)
            true = df_s["y_true"].to_numpy(dtype=np.float64)
            ap, n_pos = compute_pr_auc(
                pred, true, cutoff=Y_CUTOFF, reorient=False,
            )
            out.append({
                "split":    split_k,
                "level":    "y",
                "regime":   "",
                "group":    group,
                "source":   source,
                "subset":   "all",
                "n":        len(pred),
                "n_pos":    n_pos,
                "mae":      compute_mae(pred, true),
                "spearman": compute_spearman(pred, true),
                "pr_auc":   ap,
            })
    return out


def _score_delta(
    split_k: int, regime: str, source: str, subset: str, df: pd.DataFrame,
) -> dict:
    pred = df["delta_y_pred"].to_numpy(dtype=np.float64)
    true = df["delta_y_true"].to_numpy(dtype=np.float64)
    ap, n_pos = compute_pr_auc(pred, true, cutoff=TAU, reorient=True)
    return {
        "split":    split_k,
        "level":    "delta",
        "regime":   regime,
        "group":    "",
        "source":   source,
        "subset":   subset,
        "n":        len(pred),
        "n_pos":    n_pos,
        "mae":      compute_mae(pred, true),
        "spearman": compute_spearman(pred, true),
        "pr_auc":   ap,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _extract_type(events) -> str:
    """For dist=1 single-axis edges return the axis name; otherwise 'multi'.

    Mirror of ``scripts.main_infer_pair._extract_type`` so this script does
    not import a sibling script (and so the inference pipeline can change
    without breaking analysis).
    """
    if len(events) == 1 and len(events[0]["axes"]) == 1:
        return events[0]["axes"][0]
    return "multi"


if __name__ == "__main__":
    main()
