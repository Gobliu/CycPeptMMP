"""MMP training using chemprop's MPNN as the model.

Bypasses our homemade DMPNN entirely; uses chemprop 2.x's correct atom +
bond featurization (chirality, stereo, conjugation, ring-membership all
included) wired into a vanilla PyTorch loop with our custom toggle B
sampler and ``mmp_train_loss``.

**Run from the chemprop conda env, not ensemformer.** Both this script's
own code and chemprop's nn modules need to import — only chemprop's env
has chemprop installed. Our MMPLoader / mmp_loss / mol_dataset import
fine under chemprop's env (verified).

Usage::

    source ~/miniforge3/etc/profile.d/conda.sh && conda activate chemprop
    python scripts/main_train_mmp_chemprop.py --config config/mmp_chemprop.yaml
"""

import argparse
import copy
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.mmp_loader import (
    MMPLoader,
    SOURCE_NAMES,
    LARGE_SOURCES,
    SMALL_SOURCES,
    ToggleBatchSampler,
)
from src.mmp_loss import (
    PairConfidenceBCE,
    mae_train_loss,
    mmp_eval_loss,
    mmp_train_loss,
)

# Chemprop ---------------------------------------------------------------
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MPNN
from chemprop.nn import BondMessagePassing, NormAggregation, RegressionFFN


# -----------------------------------------------------------------------------
# Entrypoint
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    split_val = cfg["data"]["split"]
    if isinstance(split_val, list):
        base_version = str(cfg["training"]["version"])
        rows: list[dict] = []
        for s in split_val:
            per_cfg = copy.deepcopy(cfg)
            per_cfg["data"]["split"] = s
            per_cfg["training"]["version"] = f"{base_version}_split{s}"
            logging.info(f"===== Running split {s} ====")
            row, _ = run_one_split(per_cfg)
            rows.append({"split": s, **row})
        out_root = _resolve(cfg["paths"]["log_dir"])
        pd.DataFrame(rows).to_csv(out_root / f"{base_version}_splits_summary.csv", index=False)
    else:
        run_one_split(cfg)


# -----------------------------------------------------------------------------
# Per-split run
# -----------------------------------------------------------------------------

def run_one_split(cfg: dict) -> tuple[dict, pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg["data"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_dir = _resolve(cfg["paths"]["log_dir"]) / f"run_{cfg['training']['version']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_logging(out_dir)
    logging.info(f"CLI: {' '.join(sys.argv)}")
    with (out_dir / "config.yaml").open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # ---- MMPLoader (toggle B + prevalence weights) ----------------------
    dc = cfg["data"]
    loader = MMPLoader(
        csv_path=_resolve(cfg["paths"]["csv_path"]),
        cache_file=_resolve(cfg["paths"]["cache_file"]),
        env=dc["env"] if isinstance(dc["env"], list) else [dc["env"]],
        total_conformers=int(dc["total_conformers"]),
        conformers_per_env=int(dc["conformers_per_env"]),
        split=int(dc["split"]),
        train_sources=list(dc["train_sources"]),
        eval_sources=list(dc["eval_sources"]),
        k_large=int(dc["k_large"]),
        k_small=int(dc["k_small"]),
        num_train_batches_per_epoch=int(dc["num_train_batches_per_epoch"]),
        num_workers=int(dc["num_workers"]),
        seed=seed,
    )

    # ---- Build chemprop MolGraph cache (one-time) -----------------------
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    all_items = (
        loader.ds_train.data_list
        + loader.ds_val.data_list
        + loader.ds_test.data_list
    )
    smiles_to_molgraph = _build_smiles_to_molgraph(all_items, featurizer)
    d_atom = next(iter(smiles_to_molgraph.values())).V.shape[1]
    d_bond = next(iter(smiles_to_molgraph.values())).E.shape[1]
    logging.info(
        f"Built chemprop MolGraphs for {len(smiles_to_molgraph)} unique SMILES; "
        f"d_atom={d_atom}, d_bond={d_bond}"
    )

    # ---- Datasets + dataloaders -----------------------------------------
    train_ds = _MolGraphDataset(loader.ds_train.data_list, smiles_to_molgraph)
    val_ds   = _MolGraphDataset(loader.ds_val.data_list,   smiles_to_molgraph)
    test_ds  = _MolGraphDataset(loader.ds_test.data_list,  smiles_to_molgraph)

    train_sources = list(dc["train_sources"])
    train_src_to_indices = {s: [] for s in train_sources}
    for i, m in enumerate(loader.ds_train.data_list):
        if m.source in train_src_to_indices:
            train_src_to_indices[m.source].append(i)
    always_on = [s for s in ("Townsend", "Kelly", "Furukawa") if s in train_sources]
    toggle    = [s for s in ("Wang", "Naylor")              if s in train_sources]
    train_sampler = ToggleBatchSampler(
        src_to_indices=train_src_to_indices,
        always_on_sources=always_on,
        toggle_sources=toggle,
        k_large=int(dc["k_large"]),
        k_small=int(dc["k_small"]),
        num_batches=int(dc["num_train_batches_per_epoch"]),
        seed=seed,
    )
    train_dl = DataLoader(
        train_ds, batch_sampler=train_sampler, collate_fn=_chemprop_mmp_collate,
        num_workers=int(dc["num_workers"]), pin_memory=True,
        persistent_workers=int(dc["num_workers"]) > 0,
    )
    eval_bs = 3 * int(dc["k_large"]) + int(dc["k_small"])
    val_dl = DataLoader(
        val_ds, batch_size=eval_bs, shuffle=False, collate_fn=_chemprop_mmp_collate,
        num_workers=int(dc["num_workers"]), pin_memory=True,
    )
    test_dl = DataLoader(
        test_ds, batch_size=eval_bs, shuffle=False, collate_fn=_chemprop_mmp_collate,
        num_workers=int(dc["num_workers"]), pin_memory=True,
    )
    logging.info(
        f"Splits — train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}"
    )

    # ---- Chemprop MPNN model -------------------------------------------
    mc = cfg["model"]
    d_h = int(mc["d_hidden"])
    mp = BondMessagePassing(
        d_v=d_atom, d_e=d_bond, d_h=d_h,
        depth=int(mc["depth"]), dropout=float(mc["dropout"]), activation="relu",
    )
    agg = NormAggregation(norm=float(mc["aggregation_norm"]))
    ffn = RegressionFFN(
        input_dim=d_h,
        hidden_dim=int(cfg["head"]["d_hidden"]),
        n_layers=int(cfg["head"].get("n_layers", 1)),
        dropout=float(cfg["head"]["dropout"]),
        n_tasks=1,
    )
    model = MPNN(
        message_passing=mp, agg=agg, predictor=ffn,
        batch_norm=False,
        # init_lr / max_lr / final_lr / warmup_epochs are for chemprop's own
        # configure_optimizers — ignored when we run a vanilla loop, but
        # constructor requires them.
        init_lr=float(cfg["training"]["scheduler"]["init_lr"]),
        max_lr=float(cfg["training"]["scheduler"]["max_lr"]),
        final_lr=float(cfg["training"]["scheduler"]["final_lr"]),
    ).to(device)
    logging.info(f"Chemprop MPNN params: {sum(p.numel() for p in model.parameters()):,}")

    # ---- Optimizer + scheduler (Noam, mirrors chemprop's default) ------
    tc = cfg["training"]
    optimizer = torch.optim.Adam(model.parameters(), lr=float(tc["scheduler"]["init_lr"]))
    epochs = int(tc["epochs"])
    batches_per_epoch = len(train_dl)
    scheduler = _build_noam(optimizer, tc["scheduler"], epochs * batches_per_epoch, batches_per_epoch)

    # ---- Loss + eval setup ---------------------------------------------
    loss_type = tc["loss"]
    lambda_pep_mse = float(tc.get("lambda_pep_mse", 0.05))
    bce_fn = PairConfidenceBCE(sigma=float(tc.get("confidence_sigma", 0.13)))
    if loss_type not in ("mmp", "mae"):
        raise ValueError(f"training.loss must be 'mmp' or 'mae', got {loss_type!r}.")
    logging.info(f"Loss: {loss_type}  λ_pep_mse={lambda_pep_mse}")

    # ---- Training loop --------------------------------------------------
    patience = int(tc.get("patience", 0))
    delta = float(tc.get("delta", 0.0))
    best_val = float("inf")
    best_epoch = 0
    ckpt_path = out_dir / "best_epoch_ckpt.pth"
    stale = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        train_loss_avg = _run_train_epoch(
            model, train_dl, device, loss_type, lambda_pep_mse, optimizer, scheduler,
        )
        val_metrics = _run_eval(model, val_dl, device, bce_fn, loader.n_s_val)
        val_combined = val_metrics["l_pair_agg"] + lambda_pep_mse * val_metrics["l_pep_mse_agg"]

        if val_combined < best_val - delta:
            best_val = val_combined
            best_epoch = epoch
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_combined": val_combined,
                "val_metrics": val_metrics,
            }, ckpt_path)
            stale = 0
        else:
            stale += 1

        logging.info(
            f"Epoch {epoch:>4d}/{epochs}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"train={train_loss_avg:.4f}  "
            f"val_pair={val_metrics['l_pair_agg']:.4f}  "
            f"val_pep_mse={val_metrics['l_pep_mse_agg']:.4f}  "
            f"val_bce={val_metrics['bce_agg']:.4f}  "
            f"val_combined={val_combined:.4f}  "
            f"best={best_val:.4f}@{best_epoch}  stale={stale}  "
            f"elapsed={time.time() - t0:.1f}s"
        )

        if patience > 0 and stale >= patience:
            logging.info(f"Early stop at epoch {epoch}.")
            break

    # ---- Test eval ------------------------------------------------------
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    test_metrics = _run_eval(model, test_dl, device, bce_fn, loader.n_s_test)
    pred_data = _collect_predictions(model, test_dl, device)
    preds_df = pd.DataFrame(pred_data)
    preds_df.to_csv(out_dir / "test_predictions.csv", index=False)

    logging.info(
        f"TEST (best @ epoch {ck['epoch']}): "
        f"l_pair_agg={test_metrics['l_pair_agg']:.4f}  "
        f"l_pep_mse_agg={test_metrics['l_pep_mse_agg']:.4f}  "
        f"bce_agg={test_metrics['bce_agg']:.4f}"
    )
    for s in SOURCE_NAMES:
        logging.info(
            f"  TEST per-source [{s:<9s}]: "
            f"l_pair={test_metrics['l_pair_per_src'][s]:.4f}  "
            f"l_pep_mse={test_metrics['l_pep_mse_per_src'][s]:.4f}  "
            f"bce={test_metrics['bce_per_src'][s]:.4f}"
        )

    row = {
        "best_epoch": int(ck["epoch"]),
        "l_pair_agg": test_metrics["l_pair_agg"],
        "l_pep_mse_agg":  test_metrics["l_pep_mse_agg"],
        "bce_agg":    test_metrics["bce_agg"],
        **{f"l_pair_{s}": test_metrics["l_pair_per_src"][s] for s in SOURCE_NAMES},
        **{f"l_pep_mse_{s}":  test_metrics["l_pep_mse_per_src"][s]  for s in SOURCE_NAMES},
        **{f"bce_{s}":    test_metrics["bce_per_src"][s]    for s in SOURCE_NAMES},
    }
    return row, preds_df


# -----------------------------------------------------------------------------
# Train / eval
# -----------------------------------------------------------------------------

def _run_train_epoch(
    model, loader, device, loss_type: str, lambda_pep_mse: float,
    optimizer, scheduler,
) -> float:
    model.train()
    n_batches = len(loader)
    total = 0.0
    for batch in loader:
        # BatchMolGraph.to(device) is in-place and returns None; don't assign.
        bmg = batch["bmg"]
        bmg.to(device)
        target = batch["target"].to(device)
        loss_w = batch["loss_weight"].to(device)
        pred = model(bmg)
        if loss_type == "mmp":
            losses = mmp_train_loss(
                pred=pred, target=target, source=batch["source"],
                loss_weight=loss_w, lambda_pep_mse=lambda_pep_mse,
            )
        else:
            losses = mae_train_loss(pred=pred, target=target)
        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        optimizer.step()
        scheduler.step()
        total += losses["loss"].item() / n_batches
    return total


def _run_eval(model, loader, device, bce_fn, n_s_split: dict) -> dict:
    model.eval()
    preds, targets, sources = [], [], []
    with torch.inference_mode():
        for batch in loader:
            # BatchMolGraph.to(device) is in-place and returns None; don't assign.
            bmg = batch["bmg"]
            bmg.to(device)
            preds.append(model(bmg).flatten().detach().cpu())
            targets.append(batch["target"].flatten())
            sources.extend(batch["source"])
    return mmp_eval_loss(
        torch.cat(preds), torch.cat(targets), sources, n_s_split, bce_fn,
    )


def _collect_predictions(model, loader, device) -> dict:
    model.eval()
    ids, srcs, ts, ps = [], [], [], []
    with torch.inference_mode():
        for batch in loader:
            # BatchMolGraph.to(device) is in-place and returns None; don't assign.
            bmg = batch["bmg"]
            bmg.to(device)
            p = model(bmg).flatten().detach().cpu().numpy()
            ps.append(p)
            ts.append(batch["target"].flatten().numpy())
            ids.extend(batch["CycPeptMPDB_ID"])
            srcs.extend(batch["source"])
    return {"CycPeptMPDB_ID": ids, "source": srcs,
            "target": np.concatenate(ts), "pred": np.concatenate(ps)}


# -----------------------------------------------------------------------------
# Data plumbing
# -----------------------------------------------------------------------------

class _MolGraphDataset(Dataset):
    """Wraps a list of MolItems, exposes (molgraph + label + meta) per index."""

    def __init__(self, mol_items, smiles_to_molgraph):
        self.items = mol_items
        self.s2g = smiles_to_molgraph

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        m = self.items[i]
        return {
            "molgraph":    self.s2g[m.SMILES],
            "y":           m.y,
            "source":      m.source,
            "loss_weight": m.loss_weight,
            "id":          m.CycPeptMPDB_ID,
        }


def _chemprop_mmp_collate(batch: list[dict]) -> dict:
    bmg = BatchMolGraph([b["molgraph"] for b in batch])
    target = torch.tensor([b["y"] for b in batch], dtype=torch.float32).unsqueeze(-1)
    loss_w = torch.tensor([b["loss_weight"] for b in batch], dtype=torch.float32)
    return {
        "bmg": bmg,
        "target": target,
        "source": [b["source"] for b in batch],
        "loss_weight": loss_w,
        "CycPeptMPDB_ID": [b["id"] for b in batch],
    }


def _build_smiles_to_molgraph(items, featurizer) -> dict:
    """One-time SMILES → chemprop MolGraph map. Dedupes by SMILES string."""
    out: dict = {}
    n_done = 0
    t0 = time.time()
    for m in items:
        if m.SMILES not in out:
            mol = Chem.MolFromSmiles(m.SMILES)
            if mol is None:
                raise ValueError(f"RDKit failed to parse SMILES for {m.CycPeptMPDB_ID}: {m.SMILES!r}")
            out[m.SMILES] = featurizer(mol)
        n_done += 1
    logging.info(f"  {n_done} items, {len(out)} unique SMILES, took {time.time() - t0:.1f} s")
    return out


# -----------------------------------------------------------------------------
# Plumbing
# -----------------------------------------------------------------------------

def _build_noam(optimizer, sched_cfg: dict, total_steps: int, batches_per_epoch: int):
    init_lr_v  = float(sched_cfg["init_lr"])
    max_lr_v   = float(sched_cfg["max_lr"])
    final_lr_v = float(sched_cfg["final_lr"])
    warmup_steps   = int(sched_cfg["warmup_epochs"]) * batches_per_epoch
    cooldown_steps = total_steps - warmup_steps
    for pg in optimizer.param_groups:
        pg["lr"] = init_lr_v
    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step * (max_lr_v - init_lr_v) / warmup_steps / init_lr_v + 1.0
        if step < warmup_steps + cooldown_steps:
            cooldown_factor = (final_lr_v / max_lr_v) ** (1.0 / cooldown_steps)
            return (max_lr_v * (cooldown_factor ** (step - warmup_steps))) / init_lr_v
        return final_lr_v / init_lr_v
    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def _resolve(p) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


def _configure_logging(out_dir: Path) -> None:
    root = logging.getLogger()
    for h in list(root.handlers):
        h.close()
        root.removeHandler(h)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(out_dir / "train.log", mode="w")
    sh = logging.StreamHandler(sys.stdout)
    fh.setFormatter(formatter)
    sh.setFormatter(formatter)
    root.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(sh)


if __name__ == "__main__":
    main()
