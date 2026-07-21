"""Run a trained Pair model on its pair-graph edges -> per_pair_predictions.pkl.

Pure inference, no metrics: for each ``split<k>/run_<v>`` under
``--baseline-dir``, load the config + best checkpoint, build the
loader, run the model over every edge in ``loader.edge_pools[regime]``,
and write ``per_pair_predictions.pkl`` into the same run dir.

The output schema depends on the run's ``loss.kind`` (read from config.yaml):

  mse (default) — regression head. Prediction = symmetrized Delta_y
    ``0.5 * (head(A,B) - head(B,A))``. Per-row schema:
        regime, source, dis, id_i, id_j, delta_y_pred, delta_y_true, zone, type
        [delta_y_pred_std if n_frames > 1, painn3d only]

  significance_bce — logit head. Prediction = order-symmetrized directional
    confidence ``s = 0.5 * (sigmoid(z_fwd) + (1 - sigmoid(z_swp)))`` =
    P(i more permeable than j). Per-row schema:
        regime, source, dis, id_i, id_j, confidence, delta_y_true,
        pampa_i, pampa_j, zone, type
    (``pampa_i`` / ``pampa_j`` let the downstream eval bucket edges into
    in-range vs clamp-vs-interior. Multi-frame eval is not supported here.)

No metric / aggregate / confusion-matrix logic — that's the downstream
performance-analysis step.

For painn3d, ``--n-frames > 1`` enables Cartesian multi-frame eval:
for each pair (A, B), sample N frames per peptide, run the head on all
``N x N`` (A_i, B_j) pairings, return the mean prediction + per-pair
stddev across those ``N^2`` samples.

Run:
    conda activate chemprop     # chemprop2d backbone
    conda activate ensemformer  # painn3d / attentivefp / gin_vn / graphgps
    python scripts/main_infer_pair.py --baseline-dir experiments/pair_<exp>
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.pair_edge_sampler import REGIMES                # noqa: E402
from src.pair_model import PairModel                       # noqa: E402
from src.pair_significance_loss import combined_confidence  # noqa: E402
from scripts.main_train_pair import _BACKEND              # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument(
        "--baseline-dir", type=pathlib.Path, required=True,
        help="dir containing split<k>/run_<v>/{config.yaml, best_epoch_ckpt.pth}",
    )
    parser.add_argument(
        "--run-version", type=int, default=0,
        help="which run_<v> subdir inside each split<k> to run inference on",
    )
    parser.add_argument(
        "--n-frames", type=int, default=1,
        help="painn3d multi-frame eval: predict each pair as the mean over "
             "N×N frame pairings (N=n_frames). 1 = single frame (rep frame).",
    )
    parser.add_argument(
        "--avg-mode", type=str, default="cartesian",
        choices=("cartesian", "embeddings"),
        help="painn3d multi-frame averaging mode (only used when n-frames > 1)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="inference batch size (single-frame mode)",
    )
    parser.add_argument(
        "--multiframe-batch-size", type=int, default=8,
        help="inference batch size for painn3d multi-frame mode "
             "(2 * batch_size * n_frames peptide instances per backbone call)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.info("CLI: %s", " ".join(sys.argv))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_written = 0

    split_dirs = sorted(
        args.baseline_dir.glob("split*"),
        key=lambda p: int(p.name[len("split"):]),
    )
    if not split_dirs:
        raise FileNotFoundError(
            f"no split*/ subdirs under {args.baseline_dir}"
        )
    for split_dir in split_dirs:
        run_dir = split_dir / f"run_{args.run_version}"
        cfg_path  = run_dir / "config.yaml"
        ckpt_path = run_dir / "best_epoch_ckpt.pth"
        if not cfg_path.exists() or not ckpt_path.exists():
            logging.warning(
                "%s: %s or %s missing — skipping",
                split_dir.name, cfg_path.name, ckpt_path.name,
            )
            continue
        _infer_one_run(
            run_dir, cfg_path, ckpt_path,
            n_frames=args.n_frames,
            avg_mode=args.avg_mode,
            batch_size=args.batch_size,
            multiframe_batch_size=args.multiframe_batch_size,
            device=device,
        )
        n_written += 1

    logging.info("inference complete: wrote predictions to %d splits", n_written)


# ---------------------------------------------------------------------------
# Per-run inference
# ---------------------------------------------------------------------------
def _infer_one_run(
    run_dir: pathlib.Path,
    cfg_path: pathlib.Path,
    ckpt_path: pathlib.Path,
    *,
    n_frames: int,
    avg_mode: str,
    batch_size: int,
    multiframe_batch_size: int,
    device: torch.device,
) -> None:
    cfg = yaml.safe_load(cfg_path.read_text())
    kind = cfg["backbone"]["kind"]
    if n_frames > 1 and kind != "painn3d":
        raise ValueError(
            f"n_frames={n_frames} only meaningful for painn3d; got kind={kind!r}"
        )

    is_sig = cfg.get("loss", {}).get("kind", "mse") == "significance_bce"
    if is_sig and n_frames > 1:
        raise ValueError(
            "significance_bce inference does not support multi-frame eval "
            f"(n_frames={n_frames}); rerun with n_frames=1."
        )

    backend = _BACKEND[kind]
    model = PairModel(backbone_cfg=cfg["backbone"], head_cfg=cfg["head"]).to(device)
    state = torch.load(ckpt_path, weights_only=False, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    val_metric_key = "R2_val/BCE" if is_sig else "R2_val/MAE"
    logging.info(
        "split run %s (%s, loss=%s, n_frames=%d): loaded ckpt from epoch %d (%s=%.4f)",
        run_dir.name, kind, "significance_bce" if is_sig else "mse", n_frames,
        state["epoch"], val_metric_key, state["metrics"][val_metric_key],
    )

    loader = backend["build_loader"](cfg, _REPO_ROOT)
    if n_frames == 1:
        backend["set_eval_mode"](loader)   # painn3d: rep frame; others: noop

    records: list[dict] = []
    has_std = n_frames > 1
    for regime in REGIMES:
        edges = loader.edge_pools[regime]
        if len(edges) == 0:
            continue
        delta_true = edges["pampa_diff"].to_numpy(dtype=np.float64)
        zones   = edges["zone"].tolist()
        types   = [_extract_type(ev) for ev in edges["events"]]
        sources = edges["library_i"].tolist()
        dists   = edges["dis"].astype(int).tolist()

        if is_sig:
            confidence = _predict_edges_significance(
                model, edges, loader, backend, device, batch_size=batch_size,
            )
            pampa_i = edges["pampa_i"].to_numpy(dtype=np.float64)
            pampa_j = edges["pampa_j"].to_numpy(dtype=np.float64)
            for k in range(len(edges)):
                records.append({
                    "regime":       regime,
                    "source":       sources[k],
                    "dis":          dists[k],
                    "id_i":         int(edges.iloc[k]["id_i"]),
                    "id_j":         int(edges.iloc[k]["id_j"]),
                    "confidence":   float(confidence[k]),
                    "delta_y_true": float(delta_true[k]),
                    "pampa_i":      float(pampa_i[k]),
                    "pampa_j":      float(pampa_j[k]),
                    "zone":         zones[k],
                    "type":         types[k],
                })
            continue

        if n_frames == 1:
            delta_pred, delta_pred_std = _predict_edges(
                model, edges, loader, backend, device, batch_size=batch_size,
            )
        else:
            delta_pred, delta_pred_std = _predict_edges_multiframe(
                model, edges, loader, backend,
                n_frames=n_frames, avg_mode=avg_mode, device=device,
                batch_size=multiframe_batch_size,
            )
        for k in range(len(edges)):
            rec = {
                "regime":       regime,
                "source":       sources[k],
                "dis":          dists[k],
                "id_i":         int(edges.iloc[k]["id_i"]),
                "id_j":         int(edges.iloc[k]["id_j"]),
                "delta_y_pred": float(delta_pred[k]),
                "delta_y_true": float(delta_true[k]),
                "zone":         zones[k],
                "type":         types[k],
            }
            if has_std:
                rec["delta_y_pred_std"] = float(delta_pred_std[k])
            records.append(rec)

    out_path = run_dir / "per_pair_predictions.pkl"
    pd.DataFrame(records).to_pickle(out_path)
    logging.info("  wrote %s (%d rows)", out_path, len(records))


# ---------------------------------------------------------------------------
# Edge prediction helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def _predict_edges(model, edges, loader, backend, device, batch_size=256):
    """Single-frame symmetrized prediction: Delta_y = 0.5 * (head(A,B) - head(B,A)).

    painn3d uses rep-frame mode (set by caller); chemprop2d / PyG have no
    frames so the flag is a no-op. Returns (delta_pred (n,), zeros (n,)).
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
def _predict_edges_significance(model, edges, loader, backend, device, batch_size=256):
    """Order-symmetrized directional confidence P(i more permeable than j).

    The significance head emits a logit; s = sigmoid(z). To cancel the
    concat-head's input-order bias we symmetrize over the two orderings
    (same formula the training loss uses at eval, ``combined_confidence``):

        s = 0.5 * (sigmoid(head(f_i, f_j)) + (1 - sigmoid(head(f_j, f_i)))).

    Returns confidence (n,) as a float64 numpy array in [0, 1].
    """
    model.eval()
    edges = edges.reset_index(drop=True)
    confs = []
    for start in range(0, len(edges), batch_size):
        rows = edges.iloc[start:start + batch_size]
        batch_combined, idx_A, idx_B = backend["collate_eval"](loader, rows)
        batch_combined = backend["to_device"](batch_combined, device)
        idx_A = idx_A.to(device)
        idx_B = idx_B.to(device)
        features = model.backbone(batch_combined)                     # (2n, hidden)
        f_A = features[idx_A]
        f_B = features[idx_B]
        z_fwd = model.head(f_A, f_B).squeeze(-1)
        z_swp = model.head(f_B, f_A).squeeze(-1)
        s = combined_confidence(z_fwd, z_swp)
        confs.append(s.cpu().numpy().astype(np.float64))
    return np.concatenate(confs) if confs else np.zeros(0, dtype=np.float64)


@torch.no_grad()
def _predict_edges_multiframe(
    model, edges, loader, backend,
    *, n_frames, avg_mode, device, batch_size=8,
):
    """Multi-frame Cartesian / embeddings-averaged eval for painn3d.

    For each pair (A, B), sample N frames per peptide, run the head on
    all NxN (A_i, B_j) pairings, return the mean prediction + per-pair
    stddev across those N^2 samples (cartesian mode).

    With embeddings mode: average per-peptide embeddings across N frames
    first, run head once. Different statistical object — stddev is the
    cross-frame embedding-noise proxy, not prediction stddev.
    """
    from src.three_d_loader import collate_peptides_3d

    if avg_mode not in ("cartesian", "embeddings"):
        raise ValueError(f"avg_mode must be 'cartesian' or 'embeddings'; got {avg_mode!r}")

    model.eval()
    sampler = loader.peptide_3d_lookup
    sampler.set_mode("random")    # critical: each __getitem__ samples a fresh frame

    edges = edges.reset_index(drop=True)
    means, stds = [], []
    for start in range(0, len(edges), batch_size):
        rows = edges.iloc[start:start + batch_size]
        n_pairs = len(rows)
        ids_i = [int(p) for p in rows["id_i"]]
        ids_j = [int(p) for p in rows["id_j"]]
        all_pids: list[int] = []
        for _ in range(n_frames):
            all_pids.extend(ids_i)
            all_pids.extend(ids_j)

        batch = collate_peptides_3d(sampler, all_pids)
        batch = backend["to_device"](batch, device)
        features = model.backbone(batch)
        h = features.size(-1)
        feat = features.view(n_frames, 2, n_pairs, h)
        emb_A = feat[:, 0]
        emb_B = feat[:, 1]

        if avg_mode == "cartesian":
            emb_A_cart = emb_A.unsqueeze(1).expand(n_frames, n_frames, n_pairs, h)
            emb_B_cart = emb_B.unsqueeze(0).expand(n_frames, n_frames, n_pairs, h)
            flat = n_frames * n_frames * n_pairs
            a_flat = emb_A_cart.reshape(flat, h)
            b_flat = emb_B_cart.reshape(flat, h)
            pred_AB = model.head(a_flat, b_flat).squeeze(-1)
            pred_BA = model.head(b_flat, a_flat).squeeze(-1)
            delta = 0.5 * (pred_AB - pred_BA)
            delta = delta.view(n_frames, n_frames, n_pairs)
            means.append(delta.mean(dim=(0, 1)).cpu().numpy())
            stds.append(delta.std(dim=(0, 1), unbiased=False).cpu().numpy())
        else:
            emb_A_avg = emb_A.mean(dim=0)
            emb_B_avg = emb_B.mean(dim=0)
            pred_AB = model.head(emb_A_avg, emb_B_avg).squeeze(-1)
            pred_BA = model.head(emb_B_avg, emb_A_avg).squeeze(-1)
            delta = 0.5 * (pred_AB - pred_BA)
            emb_std = (
                emb_A.std(dim=0).mean(dim=-1) + emb_B.std(dim=0).mean(dim=-1)
            ) / 2
            means.append(delta.cpu().numpy())
            stds.append(emb_std.cpu().numpy())
    return (
        np.concatenate(means) if means else np.zeros(0, dtype=np.float64),
        np.concatenate(stds)  if stds  else np.zeros(0, dtype=np.float64),
    )


def _extract_type(events) -> str:
    """For dist=1 single-axis edges return the axis name; otherwise 'multi'."""
    if len(events) == 1 and len(events[0]["axes"]) == 1:
        return events[0]["axes"][0]
    return "multi"


if __name__ == "__main__":
    main()
