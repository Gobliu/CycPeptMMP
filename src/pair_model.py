"""Siamese-F Pair model: shared backbone + concat-MLP pair head.

The backbone layer (chemprop2d / painn3d / attentivefp / gin_vn / graphgps)
lives in ``src.networks.backbones``; this module composes it with the pair
head and provides the ``PairModel`` top-level wrapper.

  PairHead   : two pre-extracted feature tensors (f_A, f_B) -> predicted
               DeltaPAMPA. Two-hidden-layer concat-MLP:
                 (B, 2*out_dim) -> (B, head_hidden)
                                -> (B, head_hidden) -> (B, 1).
               Not antisymmetric by construction — antisymmetry is learned
               via the swap-augmented training loss.

  PairModel : composes Backbone (via ``build_backbone``) + PairHead.

See docs/design/pair-architecture-and-sampling-design.md §4 for the
architecture rationale.
"""

import torch
from torch import nn

from src.networks.backbones import build_backbone


# ---------------------------------------------------------------------------
# Pair head — concat-MLP that maps two peptide features to a Delta_y
# ---------------------------------------------------------------------------
class PairHead(nn.Module):
    """Maps a pair of pre-extracted peptide features to predicted DeltaPAMPA.

    Structure: 3 linear layers (2 hidden + 1 output) with ReLU + dropout
    between them; hidden width is fixed at ``2 * in_dim`` so head capacity
    scales with the backbone output (no separate YAML knob).

        in_dim ─ Linear ─-> 2*in_dim ─ ReLU ─ Dropout ─ Linear ─-> 2*in_dim
               ─ ReLU ─ Dropout ─ Linear ─-> 1

    forward(f_A, f_B) -> Tensor of shape (B, 1).
    Not antisymmetric by construction; antisymmetry is learned via the
    swap-augmented training loss.
    """

    def __init__(self, head_cfg: dict, in_dim: int):
        super().__init__()
        h = 2 * in_dim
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

    def forward(self, f_A: torch.Tensor, f_B: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([f_A, f_B], dim=-1))


# ---------------------------------------------------------------------------
# Composed model
# ---------------------------------------------------------------------------
class PairModel(nn.Module):
    """Backbone + PairHead, composed.

    For training and per-pool eval the caller should:

        features = model.backbone(batch_combined)   # one backbone pass over 2*B peptides
        f_A = features[idx_A]                       # pick A-side rows
        f_B = features[idx_B]                       # pick B-side rows
        pred      = model.head(f_A, f_B)
        pred_swap = model.head(f_B, f_A)            # if use_swap_aug

    For single-pair inference the convenience ``forward(batch_A, batch_B)``
    is fine — it costs two backbone passes per call but that's acceptable
    for the per-edge inference scenario.
    """

    def __init__(self, backbone_cfg: dict, head_cfg: dict):
        super().__init__()
        self.backbone = build_backbone(backbone_cfg)
        self.head     = PairHead(head_cfg, in_dim=2 * self.backbone.out_dim)

    def forward(self, batch_A, batch_B) -> torch.Tensor:
        f_A = self.backbone(batch_A)
        f_B = self.backbone(batch_B)
        return self.head(f_A, f_B)
