"""Train matched-molecular-pair graph siamese-F model (any registered backbone).

Predicts ΔPAMPA between two peptides via:

    f_A = backbone(batch_A)               # shared per-peptide encoder
    f_B = backbone(batch_B)
    delta_y = head(concat([f_A, f_B]))    # 2*hidden -> hidden -> 1

Backbone is selected by ``backbone.kind`` in the YAML and dispatched
through ``_BACKEND`` (see registry block below). Adding a new backbone =
write the model class + register an entry here. The shared train loop,
swap-aug logic, eval-by-regime, EarlyStopping, checkpointing are
backbone-agnostic.

Loss: MSE on ``delta_y``, swap-augmented (each pair contributes (A, B, +Δ)
and (B, A, -Δ) — the swap forward is computed inside ``train_one_epoch``,
not in the sampler).

Eval regimes (kelly_data_split.csv per-component splits + the
kelly_pair_graph.pkl edge list; see
docs/design/mmp-architecture-and-sampling-design.md §6 for the regime
definitions and split rules):

    R1   both train             -> training pool, sampled for SGD (not reported)
    R2   one train + one held-out  -> headline lead-opt metric
    R3   both held-out          -> hardest-stress metric
    dropped (val/test cross)    -> unused

Run env: depends on ``backbone.kind``:
    chemprop2d -> conda activate chemprop  (chemprop 2.x + torch)
    painn3d    -> conda activate ensemformer  (no chemprop dependency)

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

from src.matched_molecular_pair_graph_3d_loader import (
    PeptidePairGraph3DLoader,
    EdgeBatchSampler3D,
    collate_peptides_3d,
)
# matched_molecular_pair_graph_loader imports chemprop at module level —
# import it lazily inside the chemprop2d backend helpers so the painn3d
# path can run under the chemprop-free `ensemformer` env.
from src.matched_molecular_pair_graph_model import MatchedMolecularPairGraphModel
from src.config_validation import validate_matched_molecular_pair_graph_config
from src.callbacks import EarlyStoppingCallback
from src.loggers import LoggerCollection, CSVLogger, TensorBoardLogger
from src.utils import seed_everything, get_next_version, print_parameters_count


# ===========================================================================
# Backend registry
# ---------------------------------------------------------------------------
# Each entry adapts one backbone family to the otherwise-shared train/eval
# loop via four callables:
#   build_loader(cfg, repo_root)        -> loader (exposes .edge_pools and
#                                          a per-peptide feature lookup attr)
#   build_train_sampler(loader,
#                       edges_R1,
#                       training_cfg)   -> sampler that yields
#                                          (batch_combined, idx_A, idx_B, delta_y)
#   collate_eval(loader, rows)          -> (batch_combined, idx_A, idx_B)
#                                          for a slice of edges (eval-side)
#   to_device(batch, device)            -> batch moved to device (chemprop's
#                                          BMG mutates in place; the 3D dict
#                                          returns a new dict)
#
# Adding a new backbone (e.g. egnn3d, se3t3d): add the four helpers and a
# registry entry. No other changes to this file.
# ===========================================================================


def _build_loader_chemprop2d(cfg: dict, repo_root: pathlib.Path):
    from src.matched_molecular_pair_graph_loader import PeptidePairGraphLoader
    return PeptidePairGraphLoader(
        split_csv=repo_root / cfg["paths"]["split_csv"],
        graph_pkl=repo_root / cfg["paths"]["graph_pkl"],
        split_k=cfg["data"]["split_k"],
    )


def _build_loader_painn3d(cfg: dict, repo_root: pathlib.Path):
    return PeptidePairGraph3DLoader(
        split_csv=repo_root / cfg["paths"]["split_csv"],
        graph_pkl=repo_root / cfg["paths"]["graph_pkl"],
        cache_pt=repo_root  / cfg["paths"]["cache_pt"],
        frame_envs=cfg["data"]["frame_envs"],
        cutoff=cfg["data"]["cutoff"],
        split_k=cfg["data"]["split_k"],
        frame_seed=cfg["training"]["seed"],
    )


def _build_train_sampler_chemprop2d(loader, edges_R1, training_cfg: dict):
    from src.matched_molecular_pair_graph_loader import EdgeBatchSampler
    return EdgeBatchSampler(
        edges=edges_R1,
        molgraph_lookup=loader.molgraph_lookup,
        batch_size=training_cfg["batch_size"],
        balance_by_zone=training_cfg["balance_by_zone"],
        seed=training_cfg["seed"],
    )


def _build_train_sampler_painn3d(loader, edges_R1, training_cfg: dict):
    return EdgeBatchSampler3D(
        edges=edges_R1,
        peptide_3d_lookup=loader.peptide_3d_lookup,
        batch_size=training_cfg["batch_size"],
        balance_by_zone=training_cfg["balance_by_zone"],
        seed=training_cfg["seed"],
    )


def _collate_eval_chemprop2d(loader, rows):
    """rows: DataFrame slice with id_i, id_j. Returns (bmg, idx_A, idx_B).

    Pack A peptides at [0, n) then B peptides at [n, 2n) so the backbone
    runs once over 2n peptides; the head picks A vs B via idx_A / idx_B.
    """
    from chemprop.data import BatchMolGraph
    pids = (
        [int(p) for p in rows["id_i"]]
        + [int(p) for p in rows["id_j"]]
    )
    bmg = BatchMolGraph([loader.molgraph_lookup[p] for p in pids])
    n = len(rows)
    return bmg, torch.arange(0, n), torch.arange(n, 2 * n)


def _collate_eval_painn3d(loader, rows):
    pids = (
        [int(p) for p in rows["id_i"]]
        + [int(p) for p in rows["id_j"]]
    )
    batch = collate_peptides_3d(loader.peptide_3d_lookup, pids)
    n = len(rows)
    return batch, torch.arange(0, n), torch.arange(n, 2 * n)


def _to_device_chemprop2d(batch, device):
    batch.to(device)  # chemprop BMG: in-place
    return batch


def _to_device_painn3d(batch: dict, device) -> dict:
    return {
        "h":               batch["h"].to(device),
        "x":               batch["x"].to(device),
        "edges":           [e.to(device) for e in batch["edges"]],
        "atom_to_peptide": batch["atom_to_peptide"].to(device),
        "n_peptides":      batch["n_peptides"],
    }


def _set_train_mode_noop(loader):
    pass


def _set_eval_mode_noop(loader):
    pass


def _set_train_mode_painn3d(loader):
    """Switch the per-epoch frame sampler back to random-sampling mode."""
    loader.peptide_3d_lookup.set_mode("random")


def _set_eval_mode_painn3d(loader):
    """Switch the per-epoch frame sampler to deterministic rep-frame mode."""
    loader.peptide_3d_lookup.set_mode("rep")


_BACKEND = {
    "chemprop2d": {
        "build_loader":        _build_loader_chemprop2d,
        "build_train_sampler": _build_train_sampler_chemprop2d,
        "collate_eval":        _collate_eval_chemprop2d,
        "to_device":           _to_device_chemprop2d,
        "set_train_mode":      _set_train_mode_noop,
        "set_eval_mode":       _set_eval_mode_noop,
    },
    "painn3d": {
        "build_loader":        _build_loader_painn3d,
        "build_train_sampler": _build_train_sampler_painn3d,
        "collate_eval":        _collate_eval_painn3d,
        "to_device":           _to_device_painn3d,
        "set_train_mode":      _set_train_mode_painn3d,
        "set_eval_mode":       _set_eval_mode_painn3d,
    },
}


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
# Training step (backbone-agnostic; only `to_device` is backend-specific)
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: MatchedMolecularPairGraphModel,
    sampler,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_swap_aug: bool,
    to_device,
) -> dict[str, float]:
    """One pass over R1 training-pool edges via ``sampler``.

    ``sampler`` yields ``(batch_combined, idx_A, idx_B, delta_y)`` per batch.
    The backbone runs ONCE on the 2*B-peptide combined batch; the head
    runs once with ``(f_A, f_B)`` against ``+delta_y`` and (if
    ``use_swap_aug=True``) again with ``(f_B, f_A)`` against ``-delta_y``
    — no extra backbone pass for the swap view.
    """
    model.train()
    sum_loss, sum_abs_err, n_total = 0.0, 0.0, 0
    for batch_combined, idx_A, idx_B, delta_y in sampler:
        batch_combined = to_device(batch_combined, device)
        idx_A   = idx_A.to(device)
        idx_B   = idx_B.to(device)
        delta_y = delta_y.to(device)

        optimizer.zero_grad()
        features = model.backbone(batch_combined)      # (2*B, hidden)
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
# Eval step (one pool at a time; backbone-agnostic via collate_eval/to_device)
# ---------------------------------------------------------------------------
def evaluate_pool(
    model: MatchedMolecularPairGraphModel,
    edges,                              # pd.DataFrame with id_i, id_j, pampa_diff, zone, events
    *,
    loader,
    collate_eval,
    to_device,
    device: torch.device,
    symmetrize: bool,
    regime_name: str,
    batch_size: int = 256,
) -> dict[str, float]:
    """Predict Δy for every edge in ``edges``. Returns MAE / RMSE overall, per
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
            rows = edges.iloc[start:start + batch_size]
            batch_combined, idx_A, idx_B = collate_eval(loader, rows)
            batch_combined = to_device(batch_combined, device)
            idx_A = idx_A.to(device)
            idx_B = idx_B.to(device)
            delta_y = torch.tensor(
                rows["pampa_diff"].values, dtype=torch.float32, device=device
            )

            features = model.backbone(batch_combined)        # (2n, hidden)
            f_A = features[idx_A]
            f_B = features[idx_B]
            pred = model.head(f_A, f_B).squeeze(-1)
            if symmetrize:
                pred_swap = model.head(f_B, f_A).squeeze(-1)
                pred = 0.5 * (pred - pred_swap)

            preds_chunks.append(pred.cpu())
            truths_chunks.append(delta_y.cpu())
            zones_all.extend(rows["zone"].tolist())
            for events in rows["events"]:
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

    # 0. Backend dispatch — single source of truth for backbone-specific code.
    kind = cfg["backbone"]["kind"]
    backend = _BACKEND[kind]
    logging.info("Backend kind: %s", kind)

    # 1. Data — peptide table + edge graph; bucket edges per regime for split_k.
    loader = backend["build_loader"](cfg, _REPO_ROOT)
    pools = loader.edge_pools
    logging.info(
        "Edge pools (split %d): %s",
        cfg["data"]["split_k"],
        {k: len(v) for k, v in pools.items()},
    )

    # 2. Sampler — R1 only, optionally zone-balanced. Swap-aug is applied in
    #    train_one_epoch (post-batch), not in the sampler.
    train_sampler = backend["build_train_sampler"](loader, pools["R1"], cfg["training"])

    # 3. Model — backbone (registry-dispatched) + concat-MLP head.
    device = torch.device("cuda")
    model = MatchedMolecularPairGraphModel(
        backbone_cfg=cfg["backbone"],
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

    # Eval helpers bound once for brevity.
    eval_kwargs = {
        "loader":       loader,
        "collate_eval": backend["collate_eval"],
        "to_device":    backend["to_device"],
        "device":       device,
        "symmetrize":   True,
    }

    # 6. Train + per-epoch val. Headline metric for early-stopping and
    #    checkpoint selection is R2_val/MAE.
    last_epoch = 0
    for epoch in range(cfg["training"]["max_epochs"]):
        backend["set_train_mode"](loader)
        train_m = train_one_epoch(
            model, train_sampler, optimizer, criterion, device,
            use_swap_aug=use_swap_aug,
            to_device=backend["to_device"],
        )
        backend["set_eval_mode"](loader)
        R2_val_m = evaluate_pool(
            model, pools["R2_val"], regime_name="R2_val", **eval_kwargs,
        )
        R3_val_m = evaluate_pool(
            model, pools["R3_val"], regime_name="R3_val", **eval_kwargs,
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

    # Test eval is NOT done here. Run scripts/main_eval_matched_molecular_pair_graph.py
    # against this run's saved best checkpoint to produce per-regime / per-zone /
    # confusion-matrix reports — same convention as the chemprop baseline pipeline.
    logging.info("Done. Best R2_val/MAE: %.4f", best_val_mae)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Matched-molecular-pair graph siamese-F training",
    )
    parser.add_argument("--config", type=pathlib.Path, required=True)
    args = parser.parse_args()
    main(args.config)
