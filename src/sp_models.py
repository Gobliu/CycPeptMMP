"""Single-peptide regression models: backbone + scalar head, one per kind.

Each SP model is a thin composition wrapper: it reuses a backbone class
from ``src.mmp_model`` (which returns ``(B, hidden_dim)`` features) and
appends a single ``nn.Linear(hidden_dim, 1)`` to produce a scalar
prediction. The encoder body is therefore defined exactly once in
``src.mmp_model``; SP and MMP differ only at the head.

Dispatch:        ``build_sp_model(kind, hp)``.

Backbones registered in ``_SP_MODEL_REGISTRY``:

    chemprop2d   — D-MPNN (chemprop ``MPNN.fingerprint``).
    attentivefp  — Xiong et al., J Med Chem 2020.
    gin_vn       — Xu et al. ICLR 2019 + virtual-node (Gilmer 2017).
    graphgps     — Rampášek et al., NeurIPS 2022; local GINEConv +
                   global self-attention + RWSE.
    painn3d      — PaiNN (Schütt et al. 2021).

Featurization (provided by the per-backbone loader, dispatched in
``scripts/main_train_sp.py``):
  * chemprop2d                       — chemprop ``BatchMolGraph``.
  * attentivefp / gin_vn / graphgps  — PyG ``Batch`` from OGB
    ``smiles2graph``; for graphgps the batch also carries
    ``random_walk_pe`` (N, walk_length) from ``AddRandomWalkPE``.
  * painn3d                          — dict ``{h, x, edges,
    atom_to_peptide, n_peptides}`` from ``src.three_d_loader``.
"""

from __future__ import annotations

import torch
from torch import nn


# ---------------------------------------------------------------------------
# chemprop2d — D-MPNN fingerprint + scalar head
# ---------------------------------------------------------------------------
class ChempropBaseline(nn.Module):
    """Chemprop D-MPNN encoder + scalar regression head.

    Hyperparameters mirror ``backbone.chemprop2d`` in the MMP config:
        hidden_dim, depth, dropout, aggregation, batch_norm
    """

    def __init__(
        self,
        hidden_dim: int,
        depth: int,
        dropout: float,
        aggregation: str,
        batch_norm: bool,
    ) -> None:
        super().__init__()
        from src.mmp_model import _ChempropBackbone  # lazy: pulls in chemprop
        self.backbone = _ChempropBackbone({
            "hidden_dim":  hidden_dim,
            "depth":       depth,
            "dropout":     dropout,
            "aggregation": aggregation,
            "batch_norm":  batch_norm,
        })
        self.head = nn.Linear(self.backbone.out_dim, 1)

    def forward(self, bmg) -> torch.Tensor:
        feats = self.backbone(bmg)                       # (B, hidden_dim)
        return self.head(feats).squeeze(-1)              # (B,)


# ---------------------------------------------------------------------------
# attentivefp — PyG AttentiveFP + scalar head
# ---------------------------------------------------------------------------
class AttentiveFPBaseline(nn.Module):
    """AttentiveFP encoder + scalar regression head.

    Hyperparameters mirror ``backbone.attentivefp`` in the MMP config:
        hidden_dim, num_layers, num_timesteps, dropout
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        num_timesteps: int,
        dropout: float,
    ) -> None:
        super().__init__()
        from src.mmp_model import _AttentiveFPBackbone   # lazy: pulls in PyG
        self.backbone = _AttentiveFPBackbone({
            "hidden_dim":    hidden_dim,
            "num_layers":    num_layers,
            "num_timesteps": num_timesteps,
            "dropout":       dropout,
        })
        self.head = nn.Linear(self.backbone.out_dim, 1)

    def forward(self, data) -> torch.Tensor:
        feats = self.backbone(data)
        return self.head(feats).squeeze(-1)


# ---------------------------------------------------------------------------
# gin_vn — GIN + virtual node + scalar head
# ---------------------------------------------------------------------------
class GINVirtualNodeBaseline(nn.Module):
    """GIN-VN encoder + scalar regression head.

    Hyperparameters mirror ``backbone.gin_vn`` in the MMP config:
        num_layers, emb_dim, dropout, graph_pool
    """

    def __init__(
        self,
        num_layers: int,
        emb_dim: int,
        dropout: float,
        graph_pool: str,
    ) -> None:
        super().__init__()
        from src.mmp_model import _GINVNBackbone        # lazy: pulls in PyG
        self.backbone = _GINVNBackbone({
            "num_layers": num_layers,
            "emb_dim":    emb_dim,
            "dropout":    dropout,
            "graph_pool": graph_pool,
        })
        self.head = nn.Linear(self.backbone.out_dim, 1)

    def forward(self, data) -> torch.Tensor:
        feats = self.backbone(data)
        return self.head(feats).squeeze(-1)


# ---------------------------------------------------------------------------
# graphgps — GINEConv + global attention + RWSE + scalar head
# ---------------------------------------------------------------------------
class GraphGPSBaseline(nn.Module):
    """GraphGPS encoder + scalar regression head.

    Hyperparameters mirror ``backbone.graphgps`` in the MMP config:
        hidden_dim, num_layers, attn_heads, dropout, rwse_walk_length,
        graph_pool
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        attn_heads: int,
        dropout: float,
        rwse_walk_length: int,
        graph_pool: str,
    ) -> None:
        super().__init__()
        from src.mmp_model import _GraphGPSBackbone    # lazy: pulls in PyG
        self.backbone = _GraphGPSBackbone({
            "hidden_dim":       hidden_dim,
            "num_layers":       num_layers,
            "attn_heads":       attn_heads,
            "dropout":          dropout,
            "rwse_walk_length": rwse_walk_length,
            "graph_pool":       graph_pool,
        })
        self.head = nn.Linear(self.backbone.out_dim, 1)

    def forward(self, data) -> torch.Tensor:
        feats = self.backbone(data)
        return self.head(feats).squeeze(-1)


# ---------------------------------------------------------------------------
# painn3d — PaiNN over per-peptide atom coords + scalar head
# ---------------------------------------------------------------------------
class PaiNN3DBaseline(nn.Module):
    """PaiNN 3D encoder + scalar regression head.

    Hyperparameters mirror ``backbone.painn3d`` in the MMP config:
        hidden_nf, n_layers, n_rbf, cutoff
    """

    def __init__(
        self,
        hidden_nf: int,
        n_layers: int,
        n_rbf: int,
        cutoff: float,
    ) -> None:
        super().__init__()
        from src.mmp_model import _PaiNN3DBackbone  # lazy: pulls in PaiNN
        self.backbone = _PaiNN3DBackbone({
            "hidden_nf": hidden_nf,
            "n_layers":  n_layers,
            "n_rbf":     n_rbf,
            "cutoff":    cutoff,
        })
        self.head = nn.Linear(self.backbone.out_dim, 1)

    def forward(self, batch: dict) -> torch.Tensor:
        feats = self.backbone(batch)
        return self.head(feats).squeeze(-1)


# ---------------------------------------------------------------------------
# Registry — single source of truth for SP backbone selection.
# Adding a new backbone: register a class in src.mmp_model that exposes
# `out_dim` + `forward(batch) -> (B, out_dim)`, then add one composition
# wrapper above and one entry below.
# ---------------------------------------------------------------------------
_SP_MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "chemprop2d":  ChempropBaseline,
    "attentivefp": AttentiveFPBaseline,
    "gin_vn":      GINVirtualNodeBaseline,
    "graphgps":    GraphGPSBaseline,
    "painn3d":     PaiNN3DBaseline,
}


def build_sp_model(kind: str, hp: dict) -> nn.Module:
    """Return a SP backbone instance for ``kind`` and its hp dict.

    Args:
        kind: one of the keys in ``_SP_MODEL_REGISTRY``.
        hp:   model-specific hyperparameter dict (validated by the
              caller via ``src.config_validation.validate_sp_config``).
    """
    if kind not in _SP_MODEL_REGISTRY:
        raise ValueError(
            f"sp backbone.kind must be one of {sorted(_SP_MODEL_REGISTRY)}; got {kind!r}"
        )
    return _SP_MODEL_REGISTRY[kind](**hp)
