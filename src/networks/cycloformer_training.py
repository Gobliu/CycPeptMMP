"""Training-loop methods for CycloFormerModule (mixin).

Provides: configure_optimizers, train_one_epoch, evaluate_one_epoch, predict.
"""

import types

import torch
import torch.nn as nn
from tqdm import tqdm

from src.utils import to_device


class CycloFormerTrainingMixin:
    """Mixin providing training / evaluation / inference methods.

    Expects the host class to have: ``model`` (a CycloFormerCore or DDP-wrapped
    CycloFormerCore), ``loss_fn``, ``device``, ``local_rank``, and ``forward()``.
    """

    def _get_tqdm(self, dataloader, desc, disable, leave=False):
        return tqdm(
            enumerate(dataloader),
            total=len(dataloader),
            unit="batch",
            desc=desc,
            disable=disable,
            leave=leave,
        )

    def configure_optimizers(self, config: dict):
        """Instantiate AdamW optimizer and LR scheduler from config.

        Discriminative LR is triggered automatically when
        ``paths.pretrained_checkpoint`` is set: the backbone uses
        0.1 x learning_rate, the rest uses learning_rate. Rationale:
        pretrained backbone features should drift gently, while freshly-
        initialized transformer + heads need full-speed training.
        """
        tc = config["training"]
        lr = tc["learning_rate"]
        wd = tc["weight_decay"]
        # Discriminative LR: default on when pretrained_checkpoint is set
        # (backbone at 0.1 * learning_rate). Explicit `backbone_lr_scale` in
        # config overrides the default — e.g., 1.0 disables the discrimination.
        default_scale = 0.1 if config["paths"].get("pretrained_checkpoint") else 1.0
        backbone_scale = tc.get("backbone_lr_scale", default_scale)
        if backbone_scale != 1.0:
            backbone_params = list(self.model.backbone.parameters())
            other_params = [
                p for n, p in self.model.named_parameters()
                if not n.startswith("backbone.")
            ]
            self.optimizer = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": lr * backbone_scale},
                    {"params": other_params, "lr": lr},
                ],
                weight_decay=wd,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=wd,
            )

        sched_cfg = tc.get("scheduler") or {}
        sched_type = sched_cfg.get("type", "cosine")

        if sched_type == "cosine":
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=tc["epochs"],
            )
        elif sched_type == "reduce_on_plateau":
            self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=sched_cfg.get("factor", 0.5),
                patience=sched_cfg.get("patience", 20),
                min_lr=sched_cfg.get("min_lr", 1e-6),
            )
        elif sched_type == "none":
            self.lr_scheduler = None
        else:
            raise ValueError(
                f"Unknown scheduler type {sched_type!r}. "
                "Choose from: 'cosine', 'reduce_on_plateau', 'none'."
            )

    def _compute_aux_loss(
        self, out: dict, batch: dict,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute weighted auxiliary loss and per-feature losses.

        Returns
        -------
        (weighted_total, per_feature_losses)
            weighted_total: scalar tensor for backprop
            per_feature_losses: {"aux {name}": float} for logging (detached)
        """
        empty = torch.tensor(0.0, device=self.device), {}
        if "aux_pred" not in out or "aux_target" not in batch or self.aux_weights is None:
            return empty
        aux_pred = out["aux_pred"]      # (B, N_conf, N_aux)
        aux_target = batch["aux_target"]  # (B, N_conf, N_aux)
        weights = torch.tensor(self.aux_weights, device=self.device, dtype=torch.float32)
        # Per-feature L1 loss, weighted and summed
        per_feat_loss = torch.abs(aux_pred - aux_target).mean(dim=(0, 1))  # (N_aux,)
        per_feature_losses = {
            f"aux {name}": per_feat_loss[i].detach().item()
            for i, name in enumerate(self.aux_feature_names)
        }
        return (per_feat_loss * weights).sum(), per_feature_losses

    def train_one_epoch(
        self,
        train_dataloader,
        epoch_idx: int,
        grad_scaler,
        callbacks: dict,
        config: dict,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        args = types.SimpleNamespace(**config["training"])
        self.model.train()

        loss_acc = torch.zeros((1,), device=self.device)
        aux_acc: dict[str, float] = {}
        n_batches = len(train_dataloader)

        for i, batch in self._get_tqdm(
            train_dataloader,
            desc=f"Epoch {epoch_idx}",
            disable=(self.local_rank != 0),
        ):
            batch = to_device(batch, self.device)

            for cb in callbacks.values():
                cb.on_batch_start()

            with torch.amp.autocast("cuda", enabled=args.amp):
                out = self.forward(batch)
                pred = out["pred"]
                target = batch["target"]
                main_loss = self.loss_fn(pred.flatten(), target.flatten())
                aux_loss, aux_per_feat = self._compute_aux_loss(out, batch)
                main_w = getattr(args, "main_loss_weight", 1.0)
                loss = (main_w * main_loss + aux_loss) / args.accumulate_grad_batches

            loss_acc += loss.detach()
            for k, v in aux_per_feat.items():
                aux_acc[k] = aux_acc.get(k, 0.0) + v / n_batches

            grad_scaler.scale(loss).backward()

            if (i + 1) % args.accumulate_grad_batches == 0 or (i + 1) == len(train_dataloader):
                if args.gradient_clip is not None:
                    grad_scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), args.gradient_clip)
                grad_scaler.step(self.optimizer)
                grad_scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

        return loss_acc / n_batches, aux_acc

    @torch.inference_mode()
    def evaluate_one_epoch(
        self,
        val_dataloader,
        callbacks: dict,
        config: dict,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        args = types.SimpleNamespace(**config["training"])
        self.model.eval()

        loss_acc = torch.zeros((1,), device=self.device)
        aux_acc: dict[str, float] = {}
        n_batches = len(val_dataloader)

        for _, batch in self._get_tqdm(
            val_dataloader,
            desc="Evaluation",
            disable=(self.local_rank != 0),
        ):
            batch = to_device(batch, self.device)

            for cb in callbacks.values():
                cb.on_batch_start()

            with torch.amp.autocast("cuda", enabled=args.amp):
                out = self.forward(batch)
                pred = out["pred"]
                target = batch["target"]

                for cb in callbacks.values():
                    cb.on_validation_step(None, target, pred)

                main_loss = self.loss_fn(pred.flatten(), target.flatten())
                aux_loss, aux_per_feat = self._compute_aux_loss(out, batch)
                main_w = getattr(args, "main_loss_weight", 1.0)
                loss = (main_w * main_loss + aux_loss) / args.accumulate_grad_batches

            loss_acc += loss.detach()
            for k, v in aux_per_feat.items():
                aux_acc[k] = aux_acc.get(k, 0.0) + v / n_batches

        return loss_acc / n_batches, aux_acc

    @torch.inference_mode()
    def predict(self, batch: dict) -> torch.Tensor:
        """Run inference and return raw predictions (B, 1)."""
        self.model.eval()
        batch = to_device(batch, self.device)
        return self.forward(batch)["pred"]
