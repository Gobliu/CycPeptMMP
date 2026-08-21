"""Run a trained Pair model on its pair-graph edges -> per_pair_predictions.pkl.

Pure inference, no metrics: for each ``split<k>/run_<v>`` under
``--baseline-dir``, load the config + best checkpoint, build the
loader, run the model over every edge in ``loader.edge_pools[regime]``,
and write ``per_pair_predictions.pkl`` into the same run dir.

The output schema depends on the run's ``loss.kind`` (read from config.yaml):

  - ``censored_mse`` (default) — the model's antisymmetric score read as Delta_y:
        regime, source, dis, id_i, id_j, delta_y_pred, delta_y_true, zone, type
        [delta_y_pred_std if n_frames > 1, painn3d only]

  - ``significance_bce`` — the score is read as a direction logit (confidence s = sigmoid(z)):
        regime, source, dis, id_i, id_j, confidence, delta_y_true, pampa_i, pampa_j, zone, type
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

from src.loader_factory import build_pair_loader            # noqa: E402
from src.pair_edge_sampler import REGIMES                   # noqa: E402
from src.pair_inference import (                            # noqa: E402
    predict_edges,
    predict_edges_significance,
    predict_edges_multiframe,
)
from src.pair_model import PairModel                        # noqa: E402
from src.training.checkpoint import load_checkpoint          # noqa: E402


def main() -> None:
    # -------------------------------------------------------------------------
    # 1. CLI Arguments & Inference Settings
    # -------------------------------------------------------------------------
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

    # -------------------------------------------------------------------------
    # 2. Iterate Across Split Directories
    # -------------------------------------------------------------------------
    split_dirs = sorted(
        args.baseline_dir.glob("split*"),
        key=lambda p: int(p.name[len("split"):]),
    )
    if not split_dirs:
        raise FileNotFoundError(f"no split*/ subdirs under {args.baseline_dir}")

    for split_dir in split_dirs:
        run_dir = split_dir / f"run_{args.run_version}"
        cfg_path = run_dir / "config.yaml"
        ckpt_path = run_dir / "best_epoch_ckpt.pth"
        if not ckpt_path.exists():
            ckpt_path = run_dir / "best_ckpt.pth"

        if not cfg_path.exists() or not ckpt_path.exists():
            logging.warning(
                "%s: %s or checkpoint missing — skipping",
                split_dir.name, cfg_path.name,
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
    """Reconstruct loader + model from a saved run dir; score all edge pools."""
    # -------------------------------------------------------------------------
    # A. Configuration & Mode Verification
    # -------------------------------------------------------------------------
    cfg = yaml.safe_load(cfg_path.read_text())
    kind = cfg["backbone"]["kind"]
    if n_frames > 1 and kind != "painn3d":
        raise ValueError(f"n_frames={n_frames} only meaningful for painn3d; got kind={kind!r}")

    is_sig = cfg["loss"]["kind"] == "significance_bce"
    if is_sig and n_frames > 1:
        raise ValueError("significance_bce inference does not support multi-frame eval")

    # -------------------------------------------------------------------------
    # B. Model Reconstitution & Weights Loading
    # -------------------------------------------------------------------------
    model = PairModel(backbone_cfg=cfg["backbone"], head_cfg=cfg["head"]).to(device)
    state = load_checkpoint(ckpt_path, device=device)
    model.load_state_dict(state["model_state_dict"])
    val_metric_key = "R2_val/BCE" if is_sig else "R2_val/MAE"
    metric_val = state.get("metrics", {}).get(val_metric_key, float("nan"))
    logging.info(
        "split run %s (%s, loss=%s, n_frames=%d): loaded ckpt from epoch %s (%s=%.4f)",
        run_dir.name, kind, cfg["loss"]["kind"], n_frames,
        state.get("epoch", "?"), val_metric_key, metric_val,
    )

    # -------------------------------------------------------------------------
    # C. Data Loader & Conformer Mode Setup
    # -------------------------------------------------------------------------
    loader = build_pair_loader(cfg, _REPO_ROOT)
    if n_frames == 1:
        # Deterministic representative conformer for evaluation
        loader.set_eval_mode()

    # -------------------------------------------------------------------------
    # D. Predict Edge Pools (R1, R2_val, R2_test, R3_val, R3_test)
    # -------------------------------------------------------------------------
    records: list[dict] = []
    has_std = n_frames > 1

    for regime in REGIMES:
        edges = loader.edge_pools.get(regime)
        if edges is None or len(edges) == 0:
            continue

        delta_true = edges["pampa_diff"].to_numpy(dtype=np.float64)
        zones = edges["zone"].tolist()
        types = [_extract_type(ev) for ev in edges["events"]]
        sources = edges["library_i"].tolist()
        dists = edges["dis"].astype(int).tolist()

        if is_sig:
            # Predict directional confidence P(A > B) = sigmoid(logit)
            confidence = predict_edges_significance(
                model, edges, loader, device, batch_size=batch_size,
            )
            pampa_i = edges["pampa_i"].to_numpy(dtype=np.float64)
            pampa_j = edges["pampa_j"].to_numpy(dtype=np.float64)
            for k in range(len(edges)):
                records.append({
                    "regime": regime,
                    "source": sources[k],
                    "dis": dists[k],
                    "id_i": int(edges.iloc[k]["id_i"]),
                    "id_j": int(edges.iloc[k]["id_j"]),
                    "confidence": float(confidence[k]),
                    "delta_y_true": float(delta_true[k]),
                    "pampa_i": float(pampa_i[k]),
                    "pampa_j": float(pampa_j[k]),
                    "zone": zones[k],
                    "type": types[k],
                })
            continue

        if n_frames == 1:
            # Single-frame deterministic prediction
            delta_pred, delta_pred_std = predict_edges(
                model, edges, loader, device, batch_size=batch_size,
            )
        else:
            # Multi-frame conformer ensemble averaging (Cartesian NxN pairing)
            delta_pred, delta_pred_std = predict_edges_multiframe(
                model, edges, loader,
                n_frames=n_frames, avg_mode=avg_mode, device=device,
                batch_size=multiframe_batch_size,
            )

        for k in range(len(edges)):
            rec = {
                "regime": regime,
                "source": sources[k],
                "dis": dists[k],
                "id_i": int(edges.iloc[k]["id_i"]),
                "id_j": int(edges.iloc[k]["id_j"]),
                "delta_y_pred": float(delta_pred[k]),
                "delta_y_true": float(delta_true[k]),
                "zone": zones[k],
                "type": types[k],
            }
            if has_std:
                rec["delta_y_pred_std"] = float(delta_pred_std[k])
            records.append(rec)

    # -------------------------------------------------------------------------
    # E. Save Pickle Artifact
    # -------------------------------------------------------------------------
    out_path = run_dir / "per_pair_predictions.pkl"
    pd.DataFrame(records).to_pickle(out_path)
    logging.info("  wrote %s (%d rows)", out_path, len(records))


def _extract_type(events) -> str:
    """For dist=1 single-axis edges return the axis name; otherwise 'multi'."""
    if len(events) == 1 and len(events[0]["axes"]) == 1:
        return events[0]["axes"][0]
    return "multi"


if __name__ == "__main__":
    main()
