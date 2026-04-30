"""Training entrypoint for 2D molecular baselines (DMPNN, etc.).

Distinct from scripts/main_train.py — does not use CycloFormerCore,
no conformer transformer, no aux-feature prediction. Just a 2D graph
model (DMPNN) producing a scalar PAMPA prediction.

Reuses:
    - ``src.mol_loader.MolLoader`` for split + cache loading + balanced sampling
    - ``src.mol_dataset.conformer_collate_fn`` for batched tensors
    - the same PAMPA label normalization ([-8, -4] -> [-1, 1])

Usage:
    python scripts/train_2d.py --config config/dmpnn_baseline.yaml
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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.mol_loader import MolLoader, get_conformer_selection_kwargs  # noqa: E402
from src.models_2d.dmpnn import DMPNN, DMPNNHead  # noqa: E402
from src.networks.cycloformer_model import CensoredAsymL1Loss  # noqa: E402


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)

    split_val = cfg["data"]["split"]
    if isinstance(split_val, list):
        # Multi-split mode: run each sequentially, append `_split{s}` to version,
        # combine test predictions + per-split test metrics into one CSV.
        # For multitask runs, each split yields 3 rows (one per select_by).
        base_version = str(cfg["training"]["version"])
        rows = []
        all_preds = []
        for s in split_val:
            per_cfg = copy.deepcopy(cfg)
            per_cfg["data"]["split"] = s
            per_cfg["training"]["version"] = f"{base_version}_split{s}"
            logging.info(f"===== Running split {s}  (version={per_cfg['training']['version']}) =====")
            per_rows, per_preds = run_one_split(per_cfg)
            for row in per_rows:
                rows.append({"split": s, **row})
            for sel, preds_df in per_preds.items():
                preds_df = preds_df.copy()
                preds_df["split"] = s
                preds_df["select_by"] = sel
                all_preds.append(preds_df)

        out_root = _resolve(cfg["paths"]["log_dir"])
        summary = pd.DataFrame(rows)
        summary.to_csv(out_root / f"{base_version}_splits_summary.csv", index=False)
        pd.concat(all_preds, ignore_index=True).to_csv(
            out_root / f"{base_version}_splits_predictions.csv", index=False
        )
        print("\n=== Per-split test metrics ===")
        print(summary.to_string(index=False))
        metric_cols = [c for c in ["mae", "rmse", "r2", "pearson", "cls_bce", "cls_acc", "cls_auc"]
                       if c in summary.columns]
        if "select_by" in summary.columns and summary["select_by"].nunique() > 1:
            for sel, sub in summary.groupby("select_by"):
                mean_row = sub[metric_cols].mean()
                std_row = sub[metric_cols].std()
                print(f"\nMean across {len(sub)} splits [select_by={sel}]: " +
                      "  ".join(f"{c}={mean_row[c]:.4f}±{std_row[c]:.4f}" for c in mean_row.index))
        else:
            mean_row = summary[metric_cols].mean()
            std_row = summary[metric_cols].std()
            print(f"\nMean across {len(summary)} splits: " +
                  "  ".join(f"{c}={mean_row[c]:.4f}±{std_row[c]:.4f}" for c in mean_row.index))
    else:
        run_one_split(cfg)


def run_one_split(cfg: dict) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    """Train + test a single-split run from ``cfg``.

    Returns
    -------
    rows : list[dict]
        One metrics dict per selection criterion. Each dict has a ``select_by``
        key ∈ {'mae'} (single-task) or {'mae', 'combined', 'bce'} (multitask).
    preds_dfs : dict[str, pd.DataFrame]
        Raw test predictions keyed by the same select_by names.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg["data"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ---- output dir + config copy + logging -------------------------------
    out_dir = _resolve(cfg["paths"]["log_dir"]) / f"run_{cfg['training']['version']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_logging(out_dir)
    logging.info(f"CLI command: {' '.join(sys.argv)}")
    with (out_dir / "config.yaml").open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # ---- data loader ------------------------------------------------------
    dc = cfg["data"]
    cache_file = _resolve(cfg["paths"]["cache_file"])
    env = dc["env"] if isinstance(dc["env"], list) else [dc["env"]]

    bin_counts_file = dc.get("bin_counts_file")
    loader = MolLoader(
        csv_path=_resolve(cfg["paths"]["csv_path"]),
        cache_file=cache_file,
        env=env,
        **get_conformer_selection_kwargs(dc),
        rep_frame_only=dc["rep_frame_only"],
        split=dc["split"],
        batch_size=dc["batch_size"],
        num_workers=dc["num_workers"],
        balanced_sampling=dc.get("balanced_sampling", "none") or "none",
        bin_counts_file=_resolve(bin_counts_file) if bin_counts_file else None,
    )

    train_dl = loader.train_dataloader()
    val_dl = loader.val_dataloader()
    test_dl = loader.test_dataloader()
    logging.info(f"Splits — train: {len(loader.ds_train)}  val: {len(loader.ds_val)}  test: {len(loader.ds_test)}")

    # ---- model -----------------------------------------------------------
    mcfg = cfg["model"]
    if mcfg["type"] != "dmpnn":
        raise ValueError(f"Unsupported model type for 2D training: {mcfg['type']!r}")
    dmpnn_cfg = mcfg["dmpnn"]
    head_cfg = cfg["head"]

    backbone = DMPNN(
        d_atom=loader.d_atom,
        d_bond_feat=int(dmpnn_cfg["d_bond_feat"]),
        d_hidden=int(dmpnn_cfg["d_hidden"]),
        depth=int(dmpnn_cfg["depth"]),
        dropout=float(dmpnn_cfg["dropout"]),
        d_out=int(dmpnn_cfg["d_out"]),
        aggregation_norm=float(dmpnn_cfg["aggregation_norm"]),
    ).to(device)
    head_reg = DMPNNHead(
        d_in=int(dmpnn_cfg["d_out"]),
        d_hidden=int(head_cfg["d_hidden"]),
        dropout=float(head_cfg["dropout"]),
    ).to(device)
    cls_head_cfg = head_cfg.get("cls")
    if cls_head_cfg is not None:
        head_cls = DMPNNHead(
            d_in=int(dmpnn_cfg["d_out"]),
            d_hidden=int(cls_head_cfg["d_hidden"]),
            dropout=float(cls_head_cfg["dropout"]),
        ).to(device)
    else:
        head_cls = None
    model = Model2D(backbone, head_reg, head_cls).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    cls_note = " + cls head" if head_cls is not None else ""
    logging.info(f"DMPNN + reg head{cls_note} params: {n_params:,}")

    # ---- optimizer + scheduler + loss ------------------------------------
    tc = cfg["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tc["learning_rate"]),
        weight_decay=float(tc["weight_decay"]),
    )
    epochs = int(tc["epochs"])
    batches_per_epoch = len(train_dl)
    total_steps = epochs * batches_per_epoch
    sched_cfg = tc.get("scheduler", {"type": "cosine"})
    sched_type = sched_cfg.get("type", "cosine")
    if sched_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=float(tc.get("min_lr", 1e-6)),
        )
    elif sched_type == "noam":
        # Linear warmup from init_lr → max_lr, then exponential decay → final_lr.
        # Mirrors chemprop's `build_NoamLike_LRSched` (chemprop/schedulers.py).
        init_lr_v  = float(sched_cfg["init_lr"])
        max_lr_v   = float(sched_cfg["max_lr"])
        final_lr_v = float(sched_cfg["final_lr"])
        warmup_steps   = int(sched_cfg["warmup_epochs"]) * batches_per_epoch
        cooldown_steps = total_steps - warmup_steps
        for pg in optimizer.param_groups:
            pg["lr"] = init_lr_v
        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                warmup_factor = (max_lr_v - init_lr_v) / warmup_steps
                return step * warmup_factor / init_lr_v + 1.0
            if step < warmup_steps + cooldown_steps:
                cooldown_factor = (final_lr_v / max_lr_v) ** (1.0 / cooldown_steps)
                return (max_lr_v * (cooldown_factor ** (step - warmup_steps))) / init_lr_v
            return final_lr_v / init_lr_v
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    else:
        raise ValueError(f"Unknown training.scheduler.type: {sched_type!r}")
    loss_name = tc.get("loss", "l1")
    if loss_name == "l1":
        criterion = nn.L1Loss()
    elif loss_name == "mse":
        criterion = nn.MSELoss()
    elif loss_name == "censored_asym_l1":
        closs = tc["censored_loss"]
        criterion = CensoredAsymL1Loss(
            slope=float(closs["slope"]),
            floor_val=float(closs["floor_val"]),
            ceil_val=float(closs["ceil_val"]),
        )
    else:
        raise ValueError(f"Unsupported loss for 2D training: {loss_name!r}")

    if head_cls is not None:
        cls_loss_name = tc["cls_loss"]
        if cls_loss_name != "bce":
            raise ValueError(
                f"Only 'bce' is supported for cls_loss, got {cls_loss_name!r}."
            )
        criterion_cls = nn.BCEWithLogitsLoss()
        cls_weight = float(tc["cls_weight"])
    else:
        criterion_cls = None
        cls_weight = 0.0

    clamp_eval = tc.get("clamp_eval")  # e.g. [-1.0, 1.0] enables clamp at val/test
    if clamp_eval is not None:
        clamp_eval = (float(clamp_eval[0]), float(clamp_eval[1]))

    # ---- training loop ---------------------------------------------------
    # Selection criteria:
    #   single-task  -> ["mae"]       (early-stop on val_mae)
    #   multitask    -> ["mae", "combined", "bce"]   (early-stop on val_combined,
    #                                                 the training objective)
    is_multitask = criterion_cls is not None
    crit_names = ["mae", "combined", "bce"] if is_multitask else ["mae"]
    primary = "combined" if is_multitask else "mae"

    def _ckpt_name(c: str) -> str:
        return f"best_by_{c}.pth" if is_multitask else "best_epoch_ckpt.pth"

    patience = int(tc.get("patience", 0))
    delta = float(tc.get("delta", 0.0))
    best_vals = {c: float("inf") for c in crit_names}
    best_epochs = {c: 0 for c in crit_names}
    ckpt_paths = {c: out_dir / _ckpt_name(c) for c in crit_names}
    stale = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        train_losses = run_epoch(
            model, train_dl, device, criterion, optimizer=optimizer, train=True,
            criterion_cls=criterion_cls, cls_weight=cls_weight,
            scheduler=scheduler,
        )
        val_metrics = run_eval(
            model, val_dl, device, criterion,
            criterion_cls=criterion_cls, clamp_eval=clamp_eval,
        )

        val_mae = val_metrics["mae"]
        crit_vals = {"mae": val_mae}
        if is_multitask:
            val_bce = val_metrics["cls_bce"]
            crit_vals["combined"] = val_mae + cls_weight * val_bce
            crit_vals["bce"] = val_bce

        for c in crit_names:
            if crit_vals[c] < best_vals[c] - delta:
                best_vals[c] = crit_vals[c]
                best_epochs[c] = epoch
                torch.save({
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_mae": val_mae,
                    f"val_{c}": crit_vals[c],
                }, ckpt_paths[c])

        # Early stopping against primary criterion.
        stale = 0 if best_epochs[primary] == epoch else stale + 1

        cls_log = ""
        if is_multitask:
            cls_log = (
                f"  train_cls={train_losses['cls']:.4f}  "
                f"val_bce={val_metrics['cls_bce']:.4f}  "
                f"val_acc={val_metrics['cls_acc']:.4f}  "
                f"val_auc={val_metrics['cls_auc']:.4f}  "
                f"val_combined={crit_vals['combined']:.4f}"
            )
        logging.info(
            f"Epoch {epoch:>4d}/{epochs}  lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"train_reg={train_losses['reg']:.4f}  val_mae={val_mae:.4f}  "
            f"val_rmse={val_metrics['rmse']:.4f}  "
            f"best_{primary}={best_vals[primary]:.4f}@{best_epochs[primary]}  "
            f"stale={stale}{cls_log}  elapsed={time.time() - t0:.1f}s"
        )

        if patience > 0 and stale >= patience:
            logging.info(
                f"Early stopping at epoch {epoch}: val_{primary} hasn't improved by >"
                f"{delta} for {patience} epochs."
            )
            break

    # ---- test each best checkpoint --------------------------------------
    rows = []
    preds_dfs = {}
    clamp_note = f" (clamped to {clamp_eval})" if clamp_eval is not None else ""
    for c in crit_names:
        ck = torch.load(ckpt_paths[c], map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        test_metrics = run_eval(
            model, test_dl, device, criterion,
            criterion_cls=criterion_cls, clamp_eval=clamp_eval,
        )
        pred_data = collect_predictions(model, test_dl, device)
        preds_df = pd.DataFrame({
            "CycPeptMPDB_ID": pred_data["ids"],
            "target": pred_data["targets"],
            "pred": pred_data["preds"],
        })
        if "cls_probs" in pred_data:
            preds_df["target_cls"] = pred_data["targets_cls"]
            preds_df["pred_cls_prob"] = pred_data["cls_probs"]
        suffix = f"_by_{c}" if is_multitask else ""
        csv_path = out_dir / f"test_predictions{suffix}.csv"
        preds_df.to_csv(csv_path, index=False)

        cls_summary = ""
        if is_multitask:
            cls_summary = (
                f"  BCE={test_metrics['cls_bce']:.4f}  "
                f"Acc={test_metrics['cls_acc']:.4f}  AUC={test_metrics['cls_auc']:.4f}"
            )
        logging.info(
            f"TEST[select_by={c}] (best @ epoch {ck['epoch']}){clamp_note}: "
            f"MAE={test_metrics['mae']:.4f}  RMSE={test_metrics['rmse']:.4f}  "
            f"R²={test_metrics['r2']:.4f}  Pearson={test_metrics['pearson']:.4f}{cls_summary}"
        )

        row = {
            "select_by": c,
            "mae": test_metrics["mae"],
            "rmse": test_metrics["rmse"],
            "r2": test_metrics["r2"],
            "pearson": test_metrics["pearson"],
            "best_epoch": int(ck["epoch"]),
        }
        if is_multitask:
            row["cls_bce"] = test_metrics["cls_bce"]
            row["cls_acc"] = test_metrics["cls_acc"]
            row["cls_auc"] = test_metrics["cls_auc"]
        rows.append(row)
        preds_dfs[c] = preds_df

    return rows, preds_dfs


# ---------------------------------------------------------------------------
# Model wrapper + eval helpers
# ---------------------------------------------------------------------------

class Model2D(nn.Module):
    """Compose DMPNN backbone + regression head (+ optional classification head).

    Forward returns a dict with key ``"reg"`` (always present, shape (B, 1))
    and optionally ``"cls_logit"`` (shape (B, 1)) when a cls head is attached.
    """
    def __init__(self, backbone: DMPNN, head_reg: DMPNNHead, head_cls: DMPNNHead | None):
        super().__init__()
        self.backbone = backbone
        self.head_reg = head_reg
        self.head_cls = head_cls

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        # 2D cache keys duplicate topology across conformer dim; take the slice at N_conf=0.
        node_feat = batch["node_feat"][:, 0]    # (B, N, d_atom)
        bond_features = batch["bond_features"]  # (B, N, N, 14) — molecule-level, no conformer dim
        atom_mask = batch["atom_mask"]          # (B, N)
        h = self.backbone(node_feat, bond_features, atom_mask)  # (B, d_out)
        out = {"reg": self.head_reg(h)}                          # (B, 1)
        if self.head_cls is not None:
            out["cls_logit"] = self.head_cls(h)              # (B, 1)
        return out


def run_epoch(
    model, loader, device, criterion, optimizer, train: bool,
    criterion_cls=None, cls_weight: float = 0.0, scheduler=None,
) -> dict[str, float]:
    """Returns per-epoch mean losses: {'reg': ..., 'cls': ..., 'total': ...}.
    'cls' is present only when ``criterion_cls`` is provided. ``scheduler`` is
    stepped per batch when ``train=True`` (cosine and noam are both per-step
    schedules)."""
    model.train(train)
    n_batches = len(loader)
    sums = {"reg": 0.0, "total": 0.0}
    if criterion_cls is not None:
        sums["cls"] = 0.0
    ctx = torch.enable_grad() if train else torch.inference_mode()
    with ctx:
        for batch in loader:
            batch = _to_device(batch, device)
            out = model(batch)
            target = batch["target"].flatten()
            loss_reg = criterion(out["reg"].flatten(), target)
            loss_total = loss_reg
            if criterion_cls is not None:
                target_cls = batch["target_cls"].flatten()
                loss_cls = criterion_cls(out["cls_logit"].flatten(), target_cls)
                loss_total = loss_reg + cls_weight * loss_cls
                sums["cls"] += loss_cls.item() / n_batches
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss_total.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            sums["reg"] += loss_reg.item() / n_batches
            sums["total"] += loss_total.item() / n_batches
    return sums


def run_eval(
    model, loader, device, criterion, criterion_cls=None,
    clamp_eval: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Returns a dict with regression metrics {loss, mae, rmse, r2, pearson}
    and, when ``criterion_cls`` is provided, classification metrics
    {cls_bce, cls_acc, cls_auc}.

    cls_acc and cls_auc use a hard binary label: y_hard = 1 iff raw PAMPA > -6
    (equivalently soft target > 0.5).
    """
    pred_data = collect_predictions(model, loader, device)
    preds = pred_data["preds"]
    targets = pred_data["targets"]
    if clamp_eval is not None:
        preds = np.clip(preds, clamp_eval[0], clamp_eval[1])
    err = preds - targets
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((targets - targets.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    pearson = float(np.corrcoef(preds, targets)[0, 1]) if len(preds) > 1 else float("nan")
    loss = float(np.abs(err).mean())  # match L1 reporting regardless of criterion
    metrics = {"loss": loss, "mae": mae, "rmse": rmse, "r2": r2, "pearson": pearson}

    if criterion_cls is not None:
        targets_cls = pred_data["targets_cls"]
        probs = pred_data["cls_probs"]
        # BCE on soft targets (numerically safe log)
        eps = 1e-7
        p = np.clip(probs, eps, 1.0 - eps)
        cls_bce = float(-np.mean(targets_cls * np.log(p) + (1 - targets_cls) * np.log(1 - p)))
        hard = (targets_cls > 0.5).astype(np.float32)
        cls_acc = float(np.mean((probs > 0.5).astype(np.float32) == hard))
        cls_auc = _roc_auc(hard, probs)
        metrics["cls_bce"] = cls_bce
        metrics["cls_acc"] = cls_acc
        metrics["cls_auc"] = cls_auc
    return metrics


def _roc_auc(y_hard: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U rank statistic.

    Returns NaN if one class is absent.
    """
    n_pos = int((y_hard == 1).sum())
    n_neg = int((y_hard == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    sum_ranks_pos = ranks[y_hard == 1].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def collect_predictions(model, loader, device) -> dict:
    """Run model over ``loader``; return dict with keys:
        preds, targets, ids  (always)
        cls_probs, targets_cls  (if model has a cls head)
    """
    model.eval()
    preds_list, targets_list, id_list = [], [], []
    cls_probs_list, cls_targets_list = [], []
    has_cls = getattr(getattr(model, "module", model), "head_cls", None) is not None
    with torch.inference_mode():
        for batch in loader:
            batch = _to_device(batch, device)
            out = model(batch)
            preds_list.append(out["reg"].flatten().detach().cpu().numpy())
            targets_list.append(batch["target"].flatten().detach().cpu().numpy())
            id_list.extend(batch["CycPeptMPDB_ID"])
            if has_cls:
                probs = torch.sigmoid(out["cls_logit"].flatten()).detach().cpu().numpy()
                cls_probs_list.append(probs)
                cls_targets_list.append(batch["target_cls"].flatten().detach().cpu().numpy())
    result = {
        "preds": np.concatenate(preds_list),
        "targets": np.concatenate(targets_list),
        "ids": id_list,
    }
    if has_cls:
        result["cls_probs"] = np.concatenate(cls_probs_list)
        result["targets_cls"] = np.concatenate(cls_targets_list)
    return result


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------

def _to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def _resolve(p) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


def _configure_logging(out_dir: Path) -> None:
    """Reset handlers so each split's train.log is independent."""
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
