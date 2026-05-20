"""Run a trained Single model on all peptides -> per_peptide_predictions.csv.

Pure inference, no metrics: load the best checkpoint for each
``split<k>/run_<v>`` under ``--baseline-dir``, reconstruct the loader
from the saved config.yaml, run the model over ``loader.all_pids``,
and write ``per_peptide_predictions.csv`` into the same run dir.

Output schema (one row per peptide):
    CycPeptMPDB_ID, SMILES, role, true, pred

``true`` is ``PAMPA_norm`` (the regression target). ``pred`` is the
model's per-peptide y prediction. No Delta_y here — that's computed by
the downstream performance-analysis script.

Run:
    conda activate mmp-unified
    python scripts/main_infer_single.py --baseline-dir experiments/single_<exp>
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

from src.config_validation import validate_config            # noqa: E402
from src.single_model import SingleModel                             # noqa: E402
from src.utils import seed_everything                        # noqa: E402
from scripts.main_train_single import _SINGLE_BACKEND                # noqa: E402


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument(
        "--baseline-dir", type=pathlib.Path, required=True,
        help="dir containing split<k>/run_<v>/{config.yaml, best_ckpt.pth} for k=0..9",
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

    for split_k in range(10):
        run_dir = args.baseline_dir / f"split{split_k}" / f"run_{args.run_version}"
        config_path = run_dir / "config.yaml"
        ckpt_path   = run_dir / "best_ckpt.pth"
        if not config_path.exists() or not ckpt_path.exists():
            logging.warning(
                "split %d: %s or %s missing — skipping",
                split_k, config_path.name, ckpt_path.name,
            )
            continue
        _infer_one_run(run_dir, config_path, ckpt_path, args.batch_size, device)
        n_written += 1

    logging.info("inference complete: wrote predictions to %d splits", n_written)


# ---------------------------------------------------------------------------
# Per-run inference
# ---------------------------------------------------------------------------
def _infer_one_run(
    run_dir: pathlib.Path,
    config_path: pathlib.Path,
    ckpt_path: pathlib.Path,
    batch_size: int,
    device: torch.device,
) -> None:
    """Reconstruct loader + model from a saved run dir; write predictions."""
    cfg = yaml.safe_load(config_path.read_text())
    validate_config(cfg)
    kind = cfg["backbone"]["kind"]
    hooks = _SINGLE_BACKEND[kind]

    seed_everything(cfg["training"]["seed"])
    from src.pair_edge_sampler import load_pair_graph_pids
    allowed_pids = load_pair_graph_pids(cfg["data"]["sources"], _REPO_ROOT)
    loader = hooks["build_loader"](cfg, allowed_pids)
    model = SingleModel(cfg["backbone"], cfg["head"]).to(device)

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model" in state:                     # main_train_single.py format
        model.load_state_dict(state["model"])
    elif "model_state_dict" in state:        # alternative key
        model.load_state_dict(state["model_state_dict"])
    else:
        raise KeyError(
            f"{ckpt_path}: expected 'model' or 'model_state_dict' key; "
            f"got {list(state.keys())}"
        )
    logging.info(
        "split run %s: loaded %s (kind=%s, epoch=%s, val_mae=%.4f)",
        run_dir.name, ckpt_path.name, kind,
        state.get("epoch", "?"), state.get("val_mae", float("nan")),
    )

    out_csv = run_dir / "per_peptide_predictions.csv"
    _write_predictions(model, loader, hooks, batch_size, device, out_csv)
    logging.info("  wrote %s (%d peptides)", out_csv, len(loader.all_pids))


@torch.no_grad()
def _write_predictions(
    model: torch.nn.Module,
    loader,
    hooks: dict,
    batch_size: int,
    device: torch.device,
    out_csv: pathlib.Path,
) -> None:
    """Run model on every peptide in ``loader.all_pids``; write CSV.

    Output schema: CycPeptMPDB_ID, SMILES, role, true, pred.
    """
    model.eval()
    hooks["set_eval_mode"](loader)
    preds: list[np.ndarray] = []
    for batch_in, _ in loader.iter_peptide_batches(
        loader.all_pids, batch_size=batch_size, shuffle=False, seed=0,
    ):
        batch_in = hooks["to_device"](batch_in, device)
        preds.append(model(batch_in).cpu().numpy())
    preds_arr = np.concatenate(preds, axis=0)

    df = pd.DataFrame(loader.meta).rename(columns={"y": "true"})
    df["pred"] = preds_arr
    df.to_csv(out_csv, index=False)


if __name__ == "__main__":
    main()
