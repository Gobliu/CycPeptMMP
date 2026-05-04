"""Siamese-F model split into independent backbone + pair head.

Two separable modules so the same backbone can be paired with different
downstream heads, frozen for transfer, or swapped for another encoder
later (EGNN, PaiNN, etc.):

  Backbone   : BatchMolGraph (any number of peptides) -> per-peptide
               feature tensor of shape (n_peptides, hidden_dim).
               Internally a chemprop 2.x MPNN: BondMessagePassing
               (D-MPNN) + an aggregation (mean / sum / norm) +
               optional batch norm. We call mpnn.fingerprint(bmg) —
               chemprop's predictor head is replaced by our PairHead
               below.

  PairHead   : two pre-extracted feature tensors (f_A, f_B) ->
               predicted ΔPAMPA. Concat-MLP: (B, 2*hidden) ->
               (B, head_hidden) -> (B, 1). Not antisymmetric by
               construction — the model learns antisymmetry from the
               swap-augmented training loss.

  MatchedMolecularPairGraphModel : composes Backbone + PairHead.
               Provides forward(bmg_A, bmg_B) for single-pair
               inference convenience (2 backbone passes). Training
               and per-pool evaluation bypass `forward` and call
               `backbone(bmg_combined)` once per batch + `head`
               twice (once for +Δy, once for swap-aug -Δy) — saves
               ~50 % wall time vs. running the backbone four times.

See docs/design/mmp-architecture-and-sampling-design.md §4 for the
architecture rationale.
"""

import torch
from torch import nn

from chemprop.models import MPNN
from chemprop.nn import (
    BondMessagePassing,
    MeanAggregation,
    NormAggregation,
    RegressionFFN,
    SumAggregation,
)


_AGG_CLASSES = {
    "mean": MeanAggregation,
    "sum":  SumAggregation,
    "norm": NormAggregation,
}


def _build_mpnn(cfg: dict) -> MPNN:
    """Construct chemprop's MPNN encoder from the encoder config block.

    Required keys in `cfg`:
      - hidden_dim    : int    BondMessagePassing.d_h
      - depth         : int    BondMessagePassing.depth
      - dropout       : float  BondMessagePassing.dropout
      - aggregation   : str    one of "mean" / "sum" / "norm"
      - batch_norm    : bool   MPNN.bn -> BatchNorm1d if true, else Identity
    """
    mp = BondMessagePassing(
        d_h=cfg["hidden_dim"],
        depth=cfg["depth"],
        dropout=cfg["dropout"],
    )
    agg_name = cfg["aggregation"]
    if agg_name not in _AGG_CLASSES:
        raise ValueError(
            f"encoder.aggregation must be one of {sorted(_AGG_CLASSES)}; got {agg_name!r}"
        )
    agg = _AGG_CLASSES[agg_name]()
    # Predictor required by MPNN.__init__ but unused: we only call
    # mpnn.fingerprint(bmg) which stops before the predictor is invoked.
    placeholder_predictor = RegressionFFN(
        n_tasks=1, input_dim=cfg["hidden_dim"], hidden_dim=cfg["hidden_dim"],
    )
    return MPNN(
        message_passing=mp,
        agg=agg,
        predictor=placeholder_predictor,
        batch_norm=cfg["batch_norm"],
    )


# ---------------------------------------------------------------------------
# Backbone — chemprop D-MPNN feature extractor
# ---------------------------------------------------------------------------
class Backbone(nn.Module):
    """Per-peptide feature extractor.

    Wraps a chemprop MPNN. Calling ``backbone(bmg)`` runs message
    passing + aggregation on a single ``BatchMolGraph`` (which can hold
    any number of peptides) and returns a tensor of shape
    ``(n_peptides, hidden_dim)``.
    """

    def __init__(self, encoder_cfg: dict):
        super().__init__()
        self.mpnn = _build_mpnn(encoder_cfg)
        self.out_dim: int = int(encoder_cfg["hidden_dim"])

    def forward(self, bmg) -> torch.Tensor:
        return self.mpnn.fingerprint(bmg)


# ---------------------------------------------------------------------------
# Pair head — concat-MLP that maps two peptide features to a Δy
# ---------------------------------------------------------------------------
class PairHead(nn.Module):
    """Maps a pair of pre-extracted peptide features to predicted ΔPAMPA.

    forward(f_A, f_B) -> Tensor of shape (B, 1).
    Not antisymmetric by construction; antisymmetry is learned via the
    swap-augmented training loss.
    """

    def __init__(self, head_cfg: dict, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, head_cfg["hidden_dim"]),
            nn.ReLU(),
            nn.Dropout(head_cfg["dropout"]),
            nn.Linear(head_cfg["hidden_dim"], 1),
        )

    def forward(self, f_A: torch.Tensor, f_B: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([f_A, f_B], dim=-1))


# ---------------------------------------------------------------------------
# Composed model
# ---------------------------------------------------------------------------
class MatchedMolecularPairGraphModel(nn.Module):
    """Backbone + PairHead, composed.

    For training and per-pool eval the caller should:

        features = model.backbone(bmg_combined)   # one D-MPNN pass over 2*B peptides
        f_A = features[idx_A]                     # pick A-side rows
        f_B = features[idx_B]                     # pick B-side rows
        pred      = model.head(f_A, f_B)
        pred_swap = model.head(f_B, f_A)          # if use_swap_aug

    For single-pair inference the convenience ``forward(bmg_A, bmg_B)``
    is fine — it costs two backbone passes per call but that's
    acceptable for the per-edge inference scenario.
    """

    def __init__(self, encoder_cfg: dict, head_cfg: dict):
        super().__init__()
        self.backbone = Backbone(encoder_cfg)
        self.head     = PairHead(head_cfg, in_dim=2 * self.backbone.out_dim)

    def forward(self, bmg_A, bmg_B) -> torch.Tensor:
        f_A = self.backbone(bmg_A)
        f_B = self.backbone(bmg_B)
        return self.head(f_A, f_B)
