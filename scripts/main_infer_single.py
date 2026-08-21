"""Run a trained Single model on all peptides -> per_peptide_predictions.csv.

Pure inference, no metrics: load the best checkpoint for each
``split<k>/run_<v>`` under ``--baseline-dir``, reconstruct the loader
from the saved config.yaml, run the model over ``loader.all_pids``,
and write ``per_peptide_predictions.csv`` into the same run dir.

Output schema (one row per peptide):
    CycPeptMPDB_ID, SMILES, role, true, pred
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

from src.config_validation import validate_config
from src.loader_factory import build_single_loader
from src.pair_edge_sampler import load_pair_graph_pids
from src.single_model import SingleModel
from src.training.checkpoint import load_checkpoint
from src.utils import seed_everything


def main() -> None:
    # -------------------------------------------------------------------------
    # 1. CLI Arguments & Logging Configuration
    # -------------------------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument(
        "--baseline-dir", type=pathlib.Path, required=True,
        help="dir containing split<k>/run_<v>/{config.yaml, best_epoch_ckpt.pth} for k=0..9",
    )
    parser.add_argument(
        "--run-version", type=int, default=0,
        help="which run_<v> subdir inside each split<k> to run inference on",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="inference batch size (independent of training batch size)",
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
    # 2. Iterate Across All Available Split Directories
    # -------------------------------------------------------------------------
    for split_k in range(10):
        run_dir = args.baseline_dir / f"split{split_k}" / f"run_{args.run_version}"
        config_path = run_dir / "config.yaml"
        # Support standard checkpoint filename
        ckpt_path = run_dir / "best_epoch_ckpt.pth"
        if not ckpt_path.exists():
            ckpt_path = run_dir / "best_ckpt.pth"

        if not config_path.exists() or not ckpt_path.exists():
            logging.warning(
                "split %d: %s or checkpoint missing — skipping",
                split_k, config_path.name,
            )
            continue

        # Run inference for this single split run
        _infer_one_run(run_dir, config_path, ckpt_path, args.batch_size, device)
        n_written += 1

    logging.info("inference complete: wrote predictions to %d splits", n_written)


def _infer_one_run(
    run_dir: pathlib.Path,
    config_path: pathlib.Path,
    ckpt_path: pathlib.Path,
    batch_size: int,
    device: torch.device,
) -> None:
    """Reconstruct loader + model from a saved run dir; write predictions."""
    # -------------------------------------------------------------------------
    # A. Reconstruct Configuration, Loader, and Model
    # -------------------------------------------------------------------------
    cfg = yaml.safe_load(config_path.read_text())
    validate_config(cfg)
    kind = cfg["backbone"]["kind"]

    seed_everything(cfg["training"]["seed"])
    allowed_pids = load_pair_graph_pids(cfg["data"]["sources"], _REPO_ROOT)
    loader = build_single_loader(cfg, allowed_pids, _REPO_ROOT)
    model = SingleModel(cfg["backbone"], cfg["head"]).to(device)

    # -------------------------------------------------------------------------
    # B. Load Model Weights from Checkpoint
    # -------------------------------------------------------------------------
    state = load_checkpoint(ckpt_path, device=device)
    model.load_state_dict(state["model_state_dict"])
    logging.info(
        "split run %s: loaded %s (kind=%s, epoch=%s, val_mae=%.4f)",
        run_dir.name, ckpt_path.name, kind,
        state.get("epoch", "?"), state.get("val_mae", float("nan")),
    )

    # -------------------------------------------------------------------------
    # C. Evaluate and Write CSV Artifact
    # -------------------------------------------------------------------------
    out_csv = run_dir / "per_peptide_predictions.csv"
    _write_predictions(model, loader, batch_size, device, out_csv)
    logging.info("  wrote %s (%d peptides)", out_csv, len(loader.all_pids))


@torch.no_grad()
def _write_predictions(
    model: torch.nn.Module,
    loader,
    batch_size: int,
    device: torch.device,
    out_csv: pathlib.Path,
) -> None:
    """Run model on every peptide in ``loader.all_pids``; write CSV.

    Output schema: CycPeptMPDB_ID, SMILES, role, true, pred.
    """
    model.eval()
    loader.set_eval_mode()
    preds: list[np.ndarray] = []

    # Iterate over all peptides deterministically
    for batch_in, _ in loader.iter_peptide_batches(
        loader.all_pids, batch_size=batch_size, shuffle=False, seed=0,
    ):
        batch_in = loader.to_device(batch_in, device)
        preds.append(model(batch_in).cpu().numpy())
    preds_arr = np.concatenate(preds, axis=0)

    # Build predictions dataframe matching the metadata table
    df = pd.DataFrame(loader.meta).rename(columns={"y": "true"})
    df["pred"] = preds_arr
    df.to_csv(out_csv, index=False)


if __name__ == "__main__":
    main()
