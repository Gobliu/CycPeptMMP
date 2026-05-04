"""Siamese-F model for the matched-molecular-pair graph pipeline.

Architecture (see docs/design/mmp-architecture-and-sampling-design.md §4):

    f_A = mpnn.fingerprint(bmg_A)         # chemprop DMPNN encoder, shared
    f_B = mpnn.fingerprint(bmg_B)         # same MPNN instance for both sides
    delta_y = head(concat([f_A, f_B]))    # 2*hidden -> hidden -> 1

The MPNN is the chemprop 2.x `MPNN` model with a `BondMessagePassing` core
and a mean aggregation. The constructor of `MPNN` requires a `predictor`
(used by chemprop's own training code), but we never call it — only
`mpnn.fingerprint(bmg)` is exercised here. We pass a small RegressionFFN
as a placeholder.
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
    """Construct the chemprop MPNN encoder from the encoder config block.

    Required keys in `cfg`:
      - hidden_dim    : int    (BondMessagePassing.d_h)
      - depth         : int    (BondMessagePassing.depth)
      - dropout       : float  (BondMessagePassing.dropout)
      - aggregation   : str    one of "mean" / "sum" / "norm"
      - batch_norm    : bool   whether MPNN.bn is BatchNorm1d or Identity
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

    # Predictor is required by MPNN.__init__ but never reached: we only call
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


class _PairHead(nn.Module):
    """Concat-MLP head: (B, 2*encoder_hidden) -> (B, hidden) -> (B, 1)."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MatchedMolecularPairGraphModel(nn.Module):
    """Shared chemprop MPNN encoder + concat-MLP head.

    forward(bmg_A, bmg_B) -> Tensor of shape (B, 1) — predicted ΔPAMPA
    (i.e. an estimate of pampa(A) − pampa(B)).
    """

    def __init__(self, encoder_cfg: dict, head_cfg: dict):
        super().__init__()
        self.mpnn = _build_mpnn(encoder_cfg)
        self.head = _PairHead(
            in_dim=2 * encoder_cfg["hidden_dim"],
            hidden_dim=head_cfg["hidden_dim"],
            dropout=head_cfg["dropout"],
        )

    def encode(self, bmg) -> torch.Tensor:
        """Per-peptide embedding via chemprop MPNN.fingerprint()."""
        return self.mpnn.fingerprint(bmg)

    def forward(self, bmg_A, bmg_B) -> torch.Tensor:
        f_A = self.encode(bmg_A)
        f_B = self.encode(bmg_B)
        return self.head(torch.cat([f_A, f_B], dim=-1))
