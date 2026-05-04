"""Train matched-molecular-pair graph siamese-F model.

Predicts ΔPAMPA between two peptides via:

    f_A = mpnn.fingerprint(bmg_A)         # shared chemprop DMPNN encoder
    f_B = mpnn.fingerprint(bmg_B)
    delta_y = head(concat([f_A, f_B]))    # 2*hidden -> hidden -> 1

Loss: MSE on `delta_y`, swap-augmented (each pair contributes (A, B, +Δ)
and (B, A, -Δ) — the swap forward is computed inside `train_one_epoch`,
not in the sampler).

Eval regimes (kelly_data_split.csv per-component splits + the
kelly_pair_graph.pkl edge list; see
docs/design/mmp-architecture-and-sampling-design.md §6 for the regime
definitions and split rules):

    R1   both train             -> training pool, sampled for SGD (not reported)
    R2   one train + one held-out  -> headline lead-opt metric
    R3   both held-out          -> hardest-stress metric
    dropped (val/test cross)    -> unused

Run with the `chemprop` conda env (chemprop 2.2.3 + torch).

Usage:
    python scripts/main_train_matched_molecular_pair_graph.py \\
        --config config/matched_molecular_pair_graph.yaml
"""

import argparse
import logging
import pathlib
import sys

import numpy as np
import torch
import yaml
from torch import nn

# Anchor the repo root via __file__ — imports work from any cwd.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from chemprop.data import BatchMolGraph

from src.matched_molecular_pair_graph_loader import (
    PeptidePairGraphLoader,
    EdgeBatchSampler,
)
from src.matched_molecular_pair_graph_model import MatchedMolecularPairGraphModel
from src.config_validation import validate_matched_molecular_pair_graph_config
from src.callbacks import EarlyStoppingCallback
from src.loggers import LoggerCollection, CSVLogger, TensorBoardLogger
from src.utils import seed_everything, get_next_version, print_parameters_count


# ---------------------------------------------------------------------------
# Config + run dir
# ---------------------------------------------------------------------------
def load_config(config_path: pathlib.Path) -> dict:
    """Load YAML and validate against the matched-molecular-pair-graph schema."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    validate_matched_molecular_pair_graph_config(cfg)
    return cfg


def make_run_dir(cfg: dict) -> pathlib.Path:
    """Create run_<version>/, refuse to clobber, save resolved config copy."""
    log_base = _REPO_ROOT / cfg["paths"]["experiments_dir"]
    version = cfg["training"].get("version") or get_next_version(log_base)
    run_dir = log_base / f"run_{version}"
    resuming = cfg["paths"].get("load_checkpoint") is not None
    if not resuming and run_dir.exists() and any(run_dir.glob("*.pth")):
        raise FileExistsError(
            f"Run directory already contains checkpoints: {run_dir}\n"
            "Set training.version to a fresh value or remove the old run."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    return run_dir


def setup_logging(run_dir: pathlib.Path, cfg: dict) -> None:
    """Stream + file logger; echo CLI command and resolved config to the log."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run_dir / "train.log"),
        ],
    )
    logging.info("CLI command: %s", " ".join(sys.argv))
    logging.info(
        "Resolved config:\n%s",
        yaml.dump(cfg, default_flow_style=False, sort_keys=False),
    )


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: MatchedMolecularPairGraphModel,
    sampler: EdgeBatchSampler,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_swap_aug: bool,
) -> dict[str, float]:
    """One pass over R1 training-pool edges via `sampler`.

    `sampler` yields `(bmg_combined, idx_A, idx_B, delta_y)` per batch.
    The backbone runs ONCE on the 2*B-peptide combined BMG; the head
    runs once with `(f_A, f_B)` against `+delta_y` and (if
    ``use_swap_aug=True``) again with `(f_B, f_A)` against
    `-delta_y` — no extra backbone pass for the swap view.
    """
    model.train()
    sum_loss, sum_abs_err, n_total = 0.0, 0.0, 0
    for bmg_combined, idx_A, idx_B, delta_y in sampler:
        bmg_combined.to(device)         # in-place
        idx_A   = idx_A.to(device)
        idx_B   = idx_B.to(device)
        delta_y = delta_y.to(device)

        optimizer.zero_grad()
        features = model.backbone(bmg_combined)        # (2*B, hidden)
        f_A      = features[idx_A]                     # (B, hidden)
        f_B      = features[idx_B]                     # (B, hidden)
        pred     = model.head(f_A, f_B).squeeze(-1)    # (B,)
        loss_fwd = criterion(pred, delta_y)
        if use_swap_aug:
            pred_swap = model.head(f_B, f_A).squeeze(-1)   # head only — no extra backbone pass
            loss = 0.5 * (loss_fwd + criterion(pred_swap, -delta_y))
        else:
            loss = loss_fwd
        loss.backward()
        optimizer.step()

        bs = delta_y.size(0)
        sum_loss += loss.item() * bs
        sum_abs_err += (pred.detach() - delta_y).abs().sum().item()
        n_total += bs

    return {
        "train/loss": sum_loss / n_total,
        "train/MAE":  sum_abs_err / n_total,
        "train/n":    n_total,
    }


# ---------------------------------------------------------------------------
# Eval step (one pool at a time)
# ---------------------------------------------------------------------------
def evaluate_pool(
    model: MatchedMolecularPairGraphModel,
    edges,                              # pd.DataFrame with id_i, id_j, pampa_diff, zone, events
    molgraph_lookup: dict,              # {pid: chemprop MolGraph} from PeptidePairGraphLoader
    device: torch.device,
    symmetrize: bool,
    regime_name: str,
    batch_size: int = 256,
) -> dict[str, float]:
    """Predict Δy for every edge in `edges`. Returns MAE / RMSE overall, per
    zone (NEG / HARD / POS), and per single-axis modification type for dist=1
    edges. Multi-axis or multi-position edges are bucketed as ``"multi"``.
    All returned keys are prefixed with ``regime_name + "/"``.

    If ``symmetrize=True``, predictions are antisymmetrized:
    ``0.5 * (model(A, B) - model(B, A))``.
    """
    model.eval()
    edges = edges.reset_index(drop=True)
    preds_chunks, truths_chunks, zones_all, types_all = [], [], [], []

    with torch.no_grad():
        for start in range(0, len(edges), batch_size):
            batch = edges.iloc[start:start + batch_size]
            mol_graphs = (
                [molgraph_lookup[int(pid)] for pid in batch["id_i"]]
                + [molgraph_lookup[int(pid)] for pid in batch["id_j"]]
            )
            n = len(batch)
            bmg_combined = BatchMolGraph(mol_graphs)
            bmg_combined.to(device)
            delta_y = torch.tensor(
                batch["pampa_diff"].values, dtype=torch.float32, device=device
            )

            features = model.backbone(bmg_combined)         # (2n, hidden)
            f_A = features[:n]                               # (n, hidden)
            f_B = features[n:]                               # (n, hidden)
            pred = model.head(f_A, f_B).squeeze(-1)
            if symmetrize:
                pred_swap = model.head(f_B, f_A).squeeze(-1)
                pred = 0.5 * (pred - pred_swap)

            preds_chunks.append(pred.cpu())
            truths_chunks.append(delta_y.cpu())
            zones_all.extend(batch["zone"].tolist())
            for events in batch["events"]:
                if len(events) == 1 and len(events[0]["axes"]) == 1:
                    types_all.append(events[0]["axes"][0])
                else:
                    types_all.append("multi")

    preds = torch.cat(preds_chunks)
    truths = torch.cat(truths_chunks)
    abs_err = (preds - truths).abs()
    sq_err = (preds - truths) ** 2

    metrics = {
        f"{regime_name}/MAE":  abs_err.mean().item(),
        f"{regime_name}/RMSE": sq_err.mean().sqrt().item(),
        f"{regime_name}/n":    int(len(preds)),
    }

    zones_arr = np.array(zones_all)
    for zone in ("NEG", "HARD", "POS"):
        mask = zones_arr == zone
        n_zone = int(mask.sum())
        if n_zone:
            metrics[f"{regime_name}/{zone}/MAE"] = float(abs_err[mask].mean())
            metrics[f"{regime_name}/{zone}/n"] = n_zone

    types_arr = np.array(types_all)
    for typ in np.unique(types_arr):
        mask = types_arr == typ
        n_typ = int(mask.sum())
        if n_typ:
            metrics[f"{regime_name}/type/{typ}/MAE"] = float(abs_err[mask].mean())
            metrics[f"{regime_name}/type/{typ}/n"] = n_typ

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(config_path: pathlib.Path) -> None:
    torch.set_float32_matmul_precision("high")          # TF32 on RTX 5090 (Ada)

    cfg = load_config(config_path)
    run_dir = make_run_dir(cfg)
    setup_logging(run_dir, cfg)
    seed_everything(cfg["training"]["seed"])

    # 1. Data — peptide table + edge graph; bucket edges per regime for fold_k.
    loader = PeptidePairGraphLoader(
        split_csv=_REPO_ROOT / cfg["paths"]["split_csv"],
        graph_pkl=_REPO_ROOT / cfg["paths"]["graph_pkl"],
        fold_k=cfg["data"]["fold_k"],
    )
    pools = loader.edge_pools
    molgraph_lookup = loader.molgraph_lookup
    logging.info(
        "Edge pools (fold %d): %s",
        cfg["data"]["fold_k"],
        {k: len(v) for k, v in pools.items()},
    )

    # 2. Sampler — R1 only, optionally zone-balanced. Swap-aug is applied in
    #    train_one_epoch (post-batch), not in the sampler.
    train_sampler = EdgeBatchSampler(
        edges=pools["R1"],
        molgraph_lookup=molgraph_lookup,
        batch_size=cfg["training"]["batch_size"],
        balance_by_zone=cfg["training"]["balance_by_zone"],
        seed=cfg["training"]["seed"],
    )

    # 3. Model — chemprop MPNN encoder (no predictor) + concat-MLP head.
    device = torch.device("cuda")
    model = MatchedMolecularPairGraphModel(
        encoder_cfg=cfg["encoder"],
        head_cfg=cfg["head"],
    ).to(device)
    print_parameters_count(model)

    # 4. Optim + loss + scheduler.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["max_epochs"],
    )

    # 5. Logger + early stopping. Checkpointing is inline below.
    logger = LoggerCollection([
        CSVLogger(run_dir / "logs" / "csv"),
        TensorBoardLogger(run_dir / "logs" / "tsb"),
    ])
    logger.log_hyperparams(cfg)
    early_stop = EarlyStoppingCallback(
        patience=cfg["training"]["patience"],
        delta=cfg["training"]["delta"],
        direction="min",
    )

    best_val_mae = float("inf")
    best_ckpt_path = run_dir / "best_epoch_ckpt.pth"
    use_swap_aug = cfg["training"]["swap_aug"]

    # 6. Train + per-epoch val. Headline metric for early-stopping and
    #    checkpoint selection is R2_val/MAE.
    last_epoch = 0
    for epoch in range(cfg["training"]["max_epochs"]):
        train_m = train_one_epoch(
            model, train_sampler, optimizer, criterion, device,
            use_swap_aug=use_swap_aug,
        )
        R2_val_m = evaluate_pool(
            model, pools["R2_val"], molgraph_lookup, device,
            symmetrize=True, regime_name="R2_val",
        )
        R3_val_m = evaluate_pool(
            model, pools["R3_val"], molgraph_lookup, device,
            symmetrize=True, regime_name="R3_val",
        )
        metrics = {**train_m, **R2_val_m, **R3_val_m, "epoch": epoch}
        logger.log_metrics(metrics, step=epoch)
        logging.info(
            "epoch %d  train/loss=%.4f  R2_val/MAE=%.4f  R3_val/MAE=%.4f",
            epoch, train_m["train/loss"],
            R2_val_m["R2_val/MAE"], R3_val_m["R3_val/MAE"],
        )

        val_mae = R2_val_m["R2_val/MAE"]
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "metrics": metrics,
                },
                best_ckpt_path,
            )
            logging.info("New best R2_val/MAE %.4f — checkpoint saved.", val_mae)

        scheduler.step()
        early_stop.on_validation_end(epoch_idx=epoch, metric=val_mae)
        last_epoch = epoch
        if early_stop.early_stop:
            logging.info("Early stopping at epoch %d.", epoch)
            break

    # 7. Final test on best checkpoint.
    state = torch.load(best_ckpt_path, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    logging.info(
        "Loaded best checkpoint from epoch %d (R2_val/MAE = %.4f).",
        state["epoch"], best_val_mae,
    )

    R2_test_m = evaluate_pool(
        model, pools["R2_test"], molgraph_lookup, device,
        symmetrize=True, regime_name="R2_test",
    )
    R3_test_m = evaluate_pool(
        model, pools["R3_test"], molgraph_lookup, device,
        symmetrize=True, regime_name="R3_test",
    )
    final_metrics = {**R2_test_m, **R3_test_m}
    logger.log_metrics(final_metrics, step=last_epoch + 1)
    logging.info("Final test metrics: %s", final_metrics)
    logging.info("Done. Best R2_val/MAE: %.4f", best_val_mae)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Matched-molecular-pair graph siamese-F training",
    )
    parser.add_argument("--config", type=pathlib.Path, required=True)
    args = parser.parse_args()
    main(args.config)
