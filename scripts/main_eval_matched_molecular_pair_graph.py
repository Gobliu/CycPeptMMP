"""Pair-level evaluation of the matched-molecular-pair-graph siamese-F model.

Backbone-agnostic: dispatches via the `_BACKEND` registry from
scripts.main_train_matched_molecular_pair_graph (same registry the train
script uses). The per-run config.yaml dictates which backbone is loaded.

For each split whose checkpoint is available at
`experiments/mmp_graph/split<k>/run_<v>/best_epoch_ckpt.pth`:

  1. Load the saved config + best-checkpoint state dict.
  2. Build the loader (chemprop2d -> PeptidePairGraphLoader; painn3d ->
     PeptidePairGraph3DLoader) and the matching collate via the registry.
  3. For every edge in pools[regime] (R1, R2_val, R2_test, R3_val,
     R3_test), batch through the model's backbone + head and return
     symmetrized predictions  delta_y_pred = 0.5 * (model(A,B) − model(B,A)).
  4. Compute the SAME metrics as the baseline eval (HARD vs
     DIRECTIONAL MAE, 2x2 confusion matrix on |Δy|>0.43, accuracy /
     precision / recall / F1, per-modification-type MAE).

Output schema is identical to scripts/main_eval_chemprop_baseline_pair.py
so the two pickles can be merged on (split, regime, id_i, id_j) for
row-by-row pair-vs-baseline diffing. Per-peptide columns
`pampa_pred_i` / `pampa_pred_j` are NaN for the pair model (it
predicts Δy directly; no per-peptide PAMPA exists).

Run env depends on backbone.kind in the per-run config.yaml:
    chemprop2d -> conda activate chemprop
    painn3d    -> conda activate ensemformer

Usage:
    python scripts/main_eval_matched_molecular_pair_graph.py [--splits 0] \\
        [--run-version 1]
"""

import argparse
import logging
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.matched_molecular_pair_graph_3d_loader import REGIMES                # noqa: E402
from src.matched_molecular_pair_graph_model import (                          # noqa: E402
    MatchedMolecularPairGraphModel,
)
from scripts.main_train_matched_molecular_pair_graph import _BACKEND          # noqa: E402


_DEFAULTS = {
    "runs_dir":    _REPO_ROOT / "experiments" / "mmp_graph",
    "output_dir":  _REPO_ROOT / "experiments" / "mmp_graph" / "pair_eval",
    "run_version": 0,
}
_TAU = 0.43


# ---------------------------------------------------------------------------
# Metrics  (kept identical to scripts/main_eval_chemprop_baseline_pair.py
# so the two outputs share schema; will refactor into src/pair_metrics.py
# later if needed)
# ---------------------------------------------------------------------------
def compute_classification_metrics(prob_pos, delta_true, zones, types, regime_name):
    """Classification head returned P(POS|A,B). Compute 3-class metrics by
    thresholding at 0.1/0.9 (matches the σ_Δ=0.336 calibration where
    Δ_meas = ±τ → P = 0.9 / 0.1).
    """
    if len(prob_pos) == 0:
        return {f"{regime_name}/n": 0}
    prob_pos   = np.asarray(prob_pos,   dtype=np.float64)
    delta_true = np.asarray(delta_true, dtype=np.float64)
    zones_arr  = np.array(zones)

    # Hard 3-class predicted label.
    pred_class = np.where(prob_pos > 0.9, "POS",
                  np.where(prob_pos < 0.1, "NEG", "HARD"))
    metrics = {
        f"{regime_name}/n":                int(len(prob_pos)),
        f"{regime_name}/accuracy_3class":  float((pred_class == zones_arr).mean()),
        f"{regime_name}/BCE":              float(_bce_from_prob(prob_pos, delta_true)),
    }

    # F1 directional (positive class = NEG ∪ POS, i.e. true |Δ| > τ).
    true_dir = (zones_arr != "HARD")
    pred_dir = (pred_class != "HARD")
    tn = int(((~true_dir) & (~pred_dir)).sum())
    fp = int(((~true_dir) &  pred_dir ).sum())
    fn = int(( true_dir   & (~pred_dir)).sum())
    tp = int(( true_dir   &  pred_dir ).sum())
    metrics[f"{regime_name}/cm/HARD_HARD"]                 = tn
    metrics[f"{regime_name}/cm/HARD_DIRECTIONAL"]          = fp
    metrics[f"{regime_name}/cm/DIRECTIONAL_HARD"]          = fn
    metrics[f"{regime_name}/cm/DIRECTIONAL_DIRECTIONAL"]   = tp
    if tp + fp:
        metrics[f"{regime_name}/precision_directional"] = tp / (tp + fp)
    if tp + fn:
        metrics[f"{regime_name}/recall_directional"]    = tp / (tp + fn)
    p = metrics.get(f"{regime_name}/precision_directional", 0.0)
    r = metrics.get(f"{regime_name}/recall_directional",    0.0)
    if p + r:
        metrics[f"{regime_name}/f1_directional"] = 2 * p * r / (p + r)

    # Per-modification-type 3-class accuracy.
    types_arr = np.array(types)
    for typ in np.unique(types_arr):
        mask = types_arr == typ
        n_t = int(mask.sum())
        if n_t:
            metrics[f"{regime_name}/type/{typ}/accuracy_3class"] = float(
                (pred_class[mask] == zones_arr[mask]).mean()
            )
            metrics[f"{regime_name}/type/{typ}/n"] = n_t
    return metrics


def _bce_from_prob(prob_pos: np.ndarray, delta_true: np.ndarray, sigma_delta: float = 0.336) -> float:
    """BCE between predicted P(POS) and target Φ(Δ_meas / σ_Δ). Per-pair, mean."""
    sqrt2 = math.sqrt(2.0)
    target = 0.5 * (1.0 + np.array([math.erf(d / (sigma_delta * sqrt2)) for d in delta_true]))
    eps = 1e-7
    p = np.clip(prob_pos, eps, 1 - eps)
    return float(-(target * np.log(p) + (1 - target) * np.log(1 - p)).mean())


def compute_pair_metrics(delta_pred, delta_true, zones, types, regime_name):
    if len(delta_pred) == 0:
        return {f"{regime_name}/n": 0}
    delta_pred = np.asarray(delta_pred, dtype=np.float64)
    delta_true = np.asarray(delta_true, dtype=np.float64)
    abs_err = np.abs(delta_pred - delta_true)
    sq_err  = (delta_pred - delta_true) ** 2
    metrics = {
        f"{regime_name}/MAE":  float(abs_err.mean()),
        f"{regime_name}/RMSE": float(np.sqrt(sq_err.mean())),
        f"{regime_name}/n":    int(len(abs_err)),
    }
    zones_arr = np.array(zones)
    hard_mask = (zones_arr == "HARD")
    dir_mask  = ~hard_mask
    for label, mask in [("HARD", hard_mask), ("DIRECTIONAL", dir_mask)]:
        n_z = int(mask.sum())
        if n_z:
            metrics[f"{regime_name}/{label}/MAE"] = float(abs_err[mask].mean())
            metrics[f"{regime_name}/{label}/n"]   = n_z
    true_dir = np.abs(delta_true) > _TAU
    pred_dir = np.abs(delta_pred) > _TAU
    tn = int(((~true_dir) & (~pred_dir)).sum())
    fp = int(((~true_dir) &  pred_dir ).sum())
    fn = int(( true_dir   & (~pred_dir)).sum())
    tp = int(( true_dir   &  pred_dir ).sum())
    metrics[f"{regime_name}/cm/HARD_HARD"]               = tn
    metrics[f"{regime_name}/cm/HARD_DIRECTIONAL"]        = fp
    metrics[f"{regime_name}/cm/DIRECTIONAL_HARD"]        = fn
    metrics[f"{regime_name}/cm/DIRECTIONAL_DIRECTIONAL"] = tp
    total = tn + fp + fn + tp
    if total:
        metrics[f"{regime_name}/accuracy"] = (tn + tp) / total
    if tp + fp:
        metrics[f"{regime_name}/precision_directional"] = tp / (tp + fp)
    if tp + fn:
        metrics[f"{regime_name}/recall_directional"]    = tp / (tp + fn)
    p = metrics.get(f"{regime_name}/precision_directional", 0.0)
    r = metrics.get(f"{regime_name}/recall_directional", 0.0)
    if p + r:
        metrics[f"{regime_name}/f1_directional"] = 2 * p * r / (p + r)
    types_arr = np.array(types)
    for typ in np.unique(types_arr):
        mask = types_arr == typ
        n_t = int(mask.sum())
        if n_t:
            metrics[f"{regime_name}/type/{typ}/MAE"] = float(abs_err[mask].mean())
            metrics[f"{regime_name}/type/{typ}/n"]   = n_t
    return metrics


def extract_type(events):
    if len(events) == 1 and len(events[0]["axes"]) == 1:
        return events[0]["axes"][0]
    return "multi"


# ---------------------------------------------------------------------------
# Inference: predict Δy for every edge in `edges` via symmetrized forward
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_edges(model, edges, loader, backend, device, batch_size=256):
    """Returns (delta_pred (n,), delta_pred_std (n,)) aligned with edges row order.
    Single-frame eval (rep-frame mode for painn3d, no-op for chemprop2d). std=0.
    """
    model.eval()
    edges = edges.reset_index(drop=True)
    means, stds = [], []
    for start in range(0, len(edges), batch_size):
        rows = edges.iloc[start:start + batch_size]
        batch_combined, idx_A, idx_B = backend["collate_eval"](loader, rows)
        batch_combined = backend["to_device"](batch_combined, device)
        idx_A = idx_A.to(device)
        idx_B = idx_B.to(device)
        features = model.backbone(batch_combined)                     # (2n, hidden)
        f_A = features[idx_A]
        f_B = features[idx_B]
        pred      = model.head(f_A, f_B).squeeze(-1)
        pred_swap = model.head(f_B, f_A).squeeze(-1)
        delta_y   = 0.5 * (pred - pred_swap)                          # symmetrize
        means.append(delta_y.cpu().numpy())
        stds.append(np.zeros(len(rows), dtype=np.float64))
    return (
        np.concatenate(means) if means else np.zeros(0, dtype=np.float64),
        np.concatenate(stds)  if stds  else np.zeros(0, dtype=np.float64),
    )


@torch.no_grad()
def predict_edges_multiframe(
    model, edges, loader, n_frames, device, batch_size=8, avg_mode="cartesian",
):
    """Multi-frame eval (painn3d only). Two averaging modes:

    avg_mode='cartesian' — average over predictions across N x N (A_i, B_j)
        frame pairings (N^2 head passes per pair). Lower-variance estimator;
        per-pair stddev across the N^2 samples is also returned.

    avg_mode='embeddings' — average per-peptide embeddings across N frames
        first, then evaluate the head ONCE per pair. Cheaper (1 head pass)
        but a different statistical object: marginalizes in feature space
        rather than prediction space; not equivalent to 'cartesian' for a
        non-linear head. Per-pair stddev returned is the cross-frame stddev
        of the per-peptide embeddings reduced to a scalar via the head's
        post-pool norm (rough proxy for representation noise — NOT the
        prediction stddev, which is 0 by construction).

    Both modes: 2 * batch_size * n_frames peptide-instances per backbone call.
    With batch_size=8, n_frames=10: 160 instances/batch -- fits with headroom.
    """
    from src.matched_molecular_pair_graph_3d_loader import collate_peptides_3d

    if avg_mode not in ("cartesian", "embeddings"):
        raise ValueError(f"avg_mode must be 'cartesian' or 'embeddings'; got {avg_mode!r}")

    model.eval()
    sampler = loader.peptide_3d_lookup
    sampler.set_mode("random")  # critical: each __getitem__ samples a fresh frame

    edges = edges.reset_index(drop=True)
    means, stds = [], []
    for start in range(0, len(edges), batch_size):
        rows = edges.iloc[start:start + batch_size]
        n_pairs = len(rows)
        # Build a 2 * n_pairs * n_frames pid list. Layout:
        #   frame 0:  A_pair0..A_pairP-1 then B_pair0..B_pairP-1
        #   frame 1:  A_pair0..A_pairP-1 then B_pair0..B_pairP-1
        #   ...
        # The sampler returns a different frame for each pid call (random mode).
        ids_i = [int(p) for p in rows["id_i"]]
        ids_j = [int(p) for p in rows["id_j"]]
        all_pids = []
        for _ in range(n_frames):
            all_pids.extend(ids_i)
            all_pids.extend(ids_j)

        batch = collate_peptides_3d(sampler, all_pids)
        batch = {
            "h":               batch["h"].to(device),
            "x":               batch["x"].to(device),
            "edges":           [e.to(device) for e in batch["edges"]],
            "atom_to_peptide": batch["atom_to_peptide"].to(device),
            "n_peptides":      batch["n_peptides"],
        }
        features = model.backbone(batch)            # (2 * n_pairs * n_frames, hidden)

        # Reshape: (n_frames, 2_sides, n_pairs, hidden)
        h = features.size(-1)
        feat = features.view(n_frames, 2, n_pairs, h)
        emb_A = feat[:, 0]                          # (n_frames, n_pairs, hidden)
        emb_B = feat[:, 1]                          # (n_frames, n_pairs, hidden)

        if avg_mode == "cartesian":
            # Cartesian outer product on the frame dim:
            #   emb_A_cart[i, j, p] = emb_A[i, p]   (broadcast over j)
            #   emb_B_cart[i, j, p] = emb_B[j, p]   (broadcast over i)
            emb_A_cart = emb_A.unsqueeze(1).expand(n_frames, n_frames, n_pairs, h)
            emb_B_cart = emb_B.unsqueeze(0).expand(n_frames, n_frames, n_pairs, h)
            flat = n_frames * n_frames * n_pairs
            a_flat = emb_A_cart.reshape(flat, h)
            b_flat = emb_B_cart.reshape(flat, h)

            pred_AB = model.head(a_flat, b_flat).squeeze(-1)                 # (flat,)
            pred_BA = model.head(b_flat, a_flat).squeeze(-1)                 # (flat,)
            delta = 0.5 * (pred_AB - pred_BA)                                # symmetrize
            delta = delta.view(n_frames, n_frames, n_pairs)                  # (N,N,P)
            means.append(delta.mean(dim=(0, 1)).cpu().numpy())               # (P,)
            stds.append(delta.std(dim=(0, 1), unbiased=False).cpu().numpy()) # (P,)

        else:  # embeddings
            emb_A_avg = emb_A.mean(dim=0)                                    # (n_pairs, hidden)
            emb_B_avg = emb_B.mean(dim=0)                                    # (n_pairs, hidden)
            pred_AB = model.head(emb_A_avg, emb_B_avg).squeeze(-1)
            pred_BA = model.head(emb_B_avg, emb_A_avg).squeeze(-1)
            delta = 0.5 * (pred_AB - pred_BA)                                # (n_pairs,)
            # Cross-frame embedding-noise proxy (averaged over hidden dims):
            emb_std = (emb_A.std(dim=0).mean(dim=-1)
                       + emb_B.std(dim=0).mean(dim=-1)) / 2                  # (n_pairs,)
            means.append(delta.cpu().numpy())
            stds.append(emb_std.cpu().numpy())
    return (
        np.concatenate(means) if means else np.zeros(0, dtype=np.float64),
        np.concatenate(stds)  if stds  else np.zeros(0, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Per-split eval
# ---------------------------------------------------------------------------
def eval_one_split(split_k, runs_dir, run_version, n_frames, avg_mode, device):
    """Eval one split's saved best-checkpoint. Backbone selected by config.yaml.

    n_frames=1 (default): single-frame eval. painn3d uses rep frame
    deterministically; chemprop2d has no frames so the flag is a no-op.

    n_frames>1 (painn3d only): Cartesian multi-frame eval. For each pair
    (A, B) sample N frames per peptide, run head on all N x N pairings,
    return mean prediction + per-pair stddev across the N^2 estimator
    samples.

    Loader paths come from the saved config.yaml (not the CLI), so the eval
    reads exactly the splits the train run saw — no drift risk if the data
    paths change between train and eval.
    """
    split_dir = runs_dir / f"split{split_k}" / f"run_{run_version}"
    cfg_path  = split_dir / "config.yaml"
    ckpt_path = split_dir / "best_epoch_ckpt.pth"
    if not ckpt_path.exists():
        return None, None  # skipped
    cfg = yaml.safe_load(open(cfg_path))

    kind = cfg["backbone"]["kind"]
    backend = _BACKEND[kind]

    if n_frames > 1 and kind != "painn3d":
        raise ValueError(
            f"n_frames={n_frames} only meaningful for painn3d; got kind={kind!r}"
        )

    model = MatchedMolecularPairGraphModel(
        backbone_cfg=cfg["backbone"], head_cfg=cfg["head"],
    ).to(device)
    state = torch.load(ckpt_path, weights_only=False, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    logging.info(
        "split %d (%s, n_frames=%d): loaded ckpt from epoch %d (R2_val/MAE=%.4f)",
        split_k, kind, n_frames, state["epoch"],
        state["metrics"].get("R2_val/MAE", float("nan")),
    )

    loader = backend["build_loader"](cfg, _REPO_ROOT)
    if n_frames == 1:
        backend["set_eval_mode"](loader)   # painn3d: rep-frame; chemprop2d: noop

    task_type   = cfg["head"].get("task_type", "regression")
    sigma_delta = float(cfg["head"]["sigma_delta"]) if task_type == "classification" else 1.0

    split_metrics = {
        "split": split_k, "kind": kind, "task_type": task_type, "epoch": state["epoch"],
        "n_frames": n_frames, "avg_mode": avg_mode if n_frames > 1 else "n/a",
    }
    pair_records = []
    for regime in REGIMES:
        edges = loader.edge_pools[regime]
        if len(edges) == 0:
            continue
        if n_frames == 1:
            scalar_pred, scalar_pred_std = predict_edges(model, edges, loader, backend, device)
        else:
            scalar_pred, scalar_pred_std = predict_edges_multiframe(
                model, edges, loader, n_frames=n_frames, device=device,
                avg_mode=avg_mode,
            )
        delta_true = edges["pampa_diff"].to_numpy(dtype=np.float64)
        zones = edges["zone"].tolist()
        types = [extract_type(ev) for ev in edges["events"]]

        # scalar_pred is the symmetrized head output — Δ for regression, logit for classification.
        if task_type == "classification":
            prob_pos = 1.0 / (1.0 + np.exp(-scalar_pred))   # sigmoid
            split_metrics.update(
                compute_classification_metrics(prob_pos, delta_true, zones, types, regime)
            )
        else:
            split_metrics.update(
                compute_pair_metrics(scalar_pred, delta_true, zones, types, regime)
            )

        # Per-pair stddev summary added at the regime level (mean / 95th pct).
        if n_frames > 1:
            split_metrics[f"{regime}/pred_std/mean"] = float(scalar_pred_std.mean())
            split_metrics[f"{regime}/pred_std/p95"] = float(np.percentile(scalar_pred_std, 95))

        for k, (i, j) in enumerate(zip(edges["id_i"], edges["id_j"])):
            rec = {
                "split":            split_k,
                "regime":           regime,
                "id_i":             int(i),
                "id_j":             int(j),
                "pampa_pred_i":     float("nan"),    # pair model predicts pair-level output, not per-peptide
                "pampa_pred_j":     float("nan"),
                "delta_y_true":     float(delta_true[k]),
                "zone":             zones[k],
                "type":             types[k],
                "task_type":        task_type,
            }
            if task_type == "classification":
                rec["logit_pred"]    = float(scalar_pred[k])
                rec["prob_pos"]      = float(1.0 / (1.0 + math.exp(-scalar_pred[k])))
                rec["logit_pred_std"] = float(scalar_pred_std[k])
            else:
                rec["delta_y_pred"]     = float(scalar_pred[k])
                rec["delta_y_pred_std"] = float(scalar_pred_std[k])
                rec["abs_err"]          = float(abs(scalar_pred[k] - delta_true[k]))
            pair_records.append(rec)
    return split_metrics, pair_records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("--runs-dir",    type=pathlib.Path, default=_DEFAULTS["runs_dir"])
    parser.add_argument("--output-dir",  type=pathlib.Path, default=_DEFAULTS["output_dir"])
    parser.add_argument("--run-version", type=int,          default=_DEFAULTS["run_version"],
                        help="which run_<v> dir under split{k}/ to load (default 0)")
    parser.add_argument("--splits", type=int, nargs="+", default=list(range(10)),
                        help="which split indices to eval (defaults to 0..9)")
    parser.add_argument("--n-frames", type=int, default=1,
                        help="painn3d only: N>1 enables multi-frame eval "
                             "(N samples per peptide; aggregation controlled by --avg-mode)")
    parser.add_argument("--avg-mode", type=str, default="cartesian",
                        choices=["cartesian", "embeddings"],
                        help="multi-frame aggregation: 'cartesian' (avg N^2 predictions per pair, "
                             "default) or 'embeddings' (avg N embeddings per peptide first, then 1 head pass)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(args.output_dir / "eval.log", mode="w")],
    )
    logging.info("CLI: %s", " ".join(sys.argv))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_metrics_rows: list[dict] = []
    pair_records_all: list[dict]  = []
    for k in args.splits:
        split_metrics, pair_records = eval_one_split(
            k, args.runs_dir, args.run_version, args.n_frames, args.avg_mode, device
        )
        if split_metrics is None:
            logging.warning("split %d: no checkpoint at %s/split%d/run_%d/ — skipping",
                            k, args.runs_dir, k, args.run_version)
            continue
        split_metrics_rows.append(split_metrics)
        pair_records_all.extend(pair_records)
        log_line = {
            r: f"{split_metrics.get(f'{r}/MAE', float('nan')):.4f} "
               f"(n={split_metrics.get(f'{r}/n', 0)})"
            for r in REGIMES
        }
        logging.info("split %d MAE per regime: %s", k, log_line)

    if not split_metrics_rows:
        logging.error("No splits evaluated — no checkpoints found at %s", args.runs_dir)
        sys.exit(1)

    # ---- Save outputs (same schema as the baseline eval) ----
    pd.DataFrame(pair_records_all).to_pickle(
        args.output_dir / "per_pair_predictions.pkl"
    )
    split_summary = pd.DataFrame(split_metrics_rows)
    split_summary.to_csv(args.output_dir / "per_split_metrics.csv", index=False)
    # Aggregate only over numeric metric columns; identifier columns
    # (split, kind) and the epoch tag are not meaningful to mean/std.
    skip_cols = {"split", "kind", "task_type", "epoch", "n_frames", "avg_mode"}
    metric_cols = [
        c for c in split_summary.columns
        if c not in skip_cols and pd.api.types.is_numeric_dtype(split_summary[c])
    ]
    aggr = pd.DataFrame({
        "metric": metric_cols,
        "mean":   [split_summary[c].mean() for c in metric_cols],
        "std":    [split_summary[c].std()  for c in metric_cols],
    })
    aggr.to_csv(args.output_dir / "aggregated_metrics.csv", index=False)

    # ---- Headline + confusion matrices ----
    # Pick headline metric set from the task_type of the first split (assumed homogeneous).
    first_task_type = split_metrics_rows[0].get("task_type", "regression")
    if first_task_type == "classification":
        headline_keys = [f"{r}/{m}" for r in REGIMES
                         for m in ("BCE", "f1_directional", "accuracy_3class")]
        print(f"\nHeadline pair-model metrics across {len(split_metrics_rows)} split(s) "
              f"(classification: BCE / F1_dir / 3-class accuracy):")
    else:
        headline_keys = [f"{r}/MAE" for r in REGIMES]
        print(f"\nHeadline pair-model metrics across {len(split_metrics_rows)} split(s) (MAE):")
    headline = aggr[aggr.metric.isin(headline_keys)].copy()
    headline["mean"] = headline["mean"].round(4)
    headline["std"]  = headline["std"].round(4)
    print(headline.to_string(index=False))

    print("\nConfusion matrix on directionality (|Δy| > 0.43), totalled across splits:")
    print("                  pred HARD  pred DIRECTIONAL")
    for r in REGIMES:
        tn = split_summary.get(f"{r}/cm/HARD_HARD",               pd.Series([0])).sum()
        fp = split_summary.get(f"{r}/cm/HARD_DIRECTIONAL",        pd.Series([0])).sum()
        fn = split_summary.get(f"{r}/cm/DIRECTIONAL_HARD",        pd.Series([0])).sum()
        tp = split_summary.get(f"{r}/cm/DIRECTIONAL_DIRECTIONAL", pd.Series([0])).sum()
        if tn + fp + fn + tp == 0:
            continue
        acc = aggr.loc[aggr.metric == f"{r}/accuracy", "mean"].iloc[0] if f"{r}/accuracy" in metric_cols else float("nan")
        f1  = aggr.loc[aggr.metric == f"{r}/f1_directional", "mean"].iloc[0] if f"{r}/f1_directional" in metric_cols else float("nan")
        print(f"  [{r:>7}]  acc={acc:.3f}  F1_dir={f1:.3f}")
        print(f"     true HARD          {int(tn):>6}     {int(fp):>6}")
        print(f"     true DIRECTIONAL   {int(fn):>6}     {int(tp):>6}")

    logging.info("Done. Outputs in %s", args.output_dir)


if __name__ == "__main__":
    main()
