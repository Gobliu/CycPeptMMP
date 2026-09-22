"""Warmup -> cosine -> (optional) hold learning-rate schedule.

Three phases, each switched on by config rather than by a flag:

  warmup   ``training.warmup_epochs > 0``: LinearLR from ``init_lr`` to
           ``max_lr``. Absent when warmup_epochs == 0.
  cosine   CosineAnnealingLR from ``max_lr`` down to ``final_lr`` over
           ``training.lr_cosine_epochs``.
  hold     ``lr_cosine_epochs < max_epochs``: ConstantLR at ``final_lr`` for
           the remaining epochs.

The hold phase is what decouples the LR horizon from the early-stop cap:
raising ``max_epochs`` to let training run longer does NOT stretch or revive
the cosine, it just extends the flat tail. With
``lr_cosine_epochs == max_epochs`` there is no hold and the behavior is the
plain warmup+cosine.
"""

from __future__ import annotations

import logging

import torch


def build_lr_schedule(optimizer: torch.optim.Optimizer, training_cfg: dict):
    """Build the scheduler described by ``training_cfg`` and log its shape.

    Reads ``max_lr``, ``init_lr``, ``final_lr``, ``warmup_epochs``,
    ``max_epochs`` and ``lr_cosine_epochs``. All six are required: a missing
    key raises instead of falling back, so a config cannot silently run a
    different schedule from the one it appears to describe.
    """
    warmup_epochs = int(training_cfg["warmup_epochs"])
    max_lr        = float(training_cfg["max_lr"])
    init_lr       = float(training_cfg["init_lr"])
    final_lr      = float(training_cfg["final_lr"])
    max_epochs    = int(training_cfg["max_epochs"])
    cosine_epochs = int(training_cfg["lr_cosine_epochs"])

    if warmup_epochs < 0:
        raise ValueError(f"training.warmup_epochs must be >= 0; got {warmup_epochs}")
    if cosine_epochs > max_epochs:
        raise ValueError(
            f"training.lr_cosine_epochs ({cosine_epochs}) must be <= "
            f"training.max_epochs ({max_epochs}); the cosine horizon cannot "
            "outrun the early-stop cap."
        )
    if cosine_epochs - warmup_epochs < 1:
        raise ValueError(
            f"the cosine phase needs at least one epoch: training.warmup_epochs "
            f"({warmup_epochs}) must be smaller than the cosine horizon "
            f"(lr_cosine_epochs = {cosine_epochs})."
        )

    phases, milestones, description = [], [], []
    if warmup_epochs > 0:
        phases.append(torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=max(init_lr / max_lr, 1e-12),
            end_factor=1.0,
            total_iters=warmup_epochs,
        ))
        milestones.append(warmup_epochs)
        description.append(f"warmup {warmup_epochs} ep ({init_lr:.1e} -> {max_lr:.1e})")

    phases.append(torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs - warmup_epochs,
        eta_min=final_lr,
    ))
    description.append(
        f"cosine to {final_lr:.1e} over {cosine_epochs - warmup_epochs} ep"
    )

    if cosine_epochs < max_epochs:
        phases.append(torch.optim.lr_scheduler.ConstantLR(
            optimizer,
            factor=max(final_lr / max_lr, 1e-12),
            total_iters=max_epochs,
        ))
        milestones.append(cosine_epochs)
        description.append(f"hold {final_lr:.1e} to the {max_epochs}-ep cap")

    logging.info("LR schedule: %s", ", then ".join(description))
    if len(phases) == 1:
        return phases[0]
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=phases, milestones=milestones,
    )
