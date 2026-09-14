"""Single-peptide regression model: shared backbone + scalar head.

Mirrors the structure of ``src.pair_model``: the backbone layer
(chemprop2d / attentivefp / gin_vn / graphgps) lives in
``src.networks.backbones``; this module composes it with the scalar head
and provides the ``SingleModel`` top-level wrapper.

  ScalarHead : one peptide feature tensor -> predicted scalar y.
               Single ``nn.Linear(in_dim, 1)``; forward squeezes to (B,).

  SingleModel    : composes Backbone (via ``build_backbone``) + ScalarHead.
"""

from __future__ import annotations

import torch
from torch import nn

from src.networks.backbones import build_backbone
from src.networks.mlp import three_linear_mlp


# ---------------------------------------------------------------------------
# Scalar head — MLP that maps one peptide feature to a y
# ---------------------------------------------------------------------------
class ScalarHead(nn.Module):
    """Maps a per-peptide feature vector to predicted scalar y.

    3 linear layers (2 hidden + 1 output) with ReLU + dropout between them.
    Hidden width defaults to ``4 * in_dim`` (512 for D=128), matching the
    trained single-peptide checkpoints:

        in_dim ─ Linear ─→ 4*in_dim ─ ReLU ─ Dropout ─ Linear ─→ 4*in_dim
               ─ ReLU ─ Dropout ─ Linear ─→ 1

    ``head_cfg['hidden_dim']``, when present, overrides ``h``.

    forward(features) -> Tensor of shape (B,).
    """

    def __init__(self, head_cfg: dict, in_dim: int):
        super().__init__()
        h = head_cfg.get("hidden_dim", 4 * in_dim)
        d = head_cfg["dropout"]
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(h, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


# ---------------------------------------------------------------------------
# Composed model
# ---------------------------------------------------------------------------
class SingleModel(nn.Module):
    """Backbone + ScalarHead, composed.

    forward(batch) -> (B,) scalar predictions, one per peptide in ``batch``.
    Caller passes the full ``cfg["backbone"]`` and ``cfg["head"]`` dicts;
    ``build_backbone`` dispatches to the right backbone class.
    """

    def __init__(self, backbone_cfg: dict, head_cfg: dict):
        super().__init__()
        self.backbone = build_backbone(backbone_cfg)
        self.head     = ScalarHead(head_cfg, in_dim=self.backbone.out_dim)

    def forward(self, batch) -> torch.Tensor:
        return self.head(self.backbone(batch))
