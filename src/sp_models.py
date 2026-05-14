"""Single-peptide regression backbones: chemprop2d + 3 PyG variants + painn3d.

Single dispatch entry point: ``build_sp_model(kind, hp)``. Every model
takes a backbone-specific batch and returns ``(B,)`` — predicted
scalar target per peptide.

Backbones registered in ``_SP_MODEL_REGISTRY``:

    chemprop2d   — D-MPNN; reuses ``_ChempropBackbone`` from
                   ``src.mmp_model`` (chemprop ``MPNN.fingerprint``) +
                   a scalar regression head.
    attentivefp  — Xiong et al., J Med Chem 2020.
    gin_vn       — Xu et al., ICLR 2019 + virtual-node trick
                   (Gilmer 2017); OGB-canonical 2D baseline.
    graphgps     — Rampášek et al., NeurIPS 2022; local GINEConv +
                   global self-attention + RWPE.
    painn3d      — PaiNN (Schütt et al. 2021); reuses
                   ``_PaiNN3DBackbone`` from ``src.mmp_model`` +
                   a scalar regression head.

Featurization expected (provided by the per-backbone loader):
  * chemprop2d                       — chemprop ``BatchMolGraph``.
  * attentivefp / gin_vn / graphgps  — PyG ``Batch`` from OGB
    ``smiles2graph``; for graphgps the batch also carries ``pe``
    (N, walk_length) from ``AddRandomWalkPE``.
  * painn3d                          — dict ``{h, x, edges,
    atom_to_peptide, n_peptides}`` from ``src.sp_3d_loader``.

PyG / ogb / chemprop imports are all lazy inside each class so the
module file imports cleanly under any env subset.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# chemprop2d — D-MPNN fingerprint + scalar head
# ---------------------------------------------------------------------------
class ChempropBaseline(nn.Module):
    """Chemprop D-MPNN encoder + scalar regression head.

    Reuses ``src.mmp_model._ChempropBackbone`` (chemprop ``MPNN``
    wrapper returning ``(B, hidden_dim)`` graph fingerprints) and adds a
    single ``nn.Linear(hidden_dim, 1)`` so the model outputs ``(B,)``
    scalar predictions. Same architecture as the MMP chemprop2d
    backbone — only the readout head differs (scalar here, paired-
    feature there).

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
# AttentiveFP
# ---------------------------------------------------------------------------
class AttentiveFPBaseline(nn.Module):
    """Wrapper over PyG's AttentiveFP with OGB encoders so the input is
    plain categorical atom/bond features (matches GIN-VN / GraphGPS).

    Hyperparameters (Xiong et al. 2020 defaults):
        hidden_dim     128
        num_layers     2     # message-passing depth
        num_timesteps  2     # readout GRU steps
        dropout        0.0
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        num_timesteps: int,
        dropout: float,
    ) -> None:
        super().__init__()
        from torch_geometric.nn import AttentiveFP as _AttentiveFP
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
        self.atom_encoder = AtomEncoder(emb_dim=hidden_dim)
        self.bond_encoder = BondEncoder(emb_dim=hidden_dim)
        self.gnn = _AttentiveFP(
            in_channels=hidden_dim,
            hidden_channels=hidden_dim,
            out_channels=1,
            edge_dim=hidden_dim,
            num_layers=num_layers,
            num_timesteps=num_timesteps,
            dropout=dropout,
        )

    def forward(self, data) -> torch.Tensor:
        x = self.atom_encoder(data.x)
        edge_attr = self.bond_encoder(data.edge_attr)
        out = self.gnn(x, data.edge_index, edge_attr, data.batch)
        return out.squeeze(-1)


# ---------------------------------------------------------------------------
# GIN-VN  (Graph Isomorphism Network with virtual node)
# ---------------------------------------------------------------------------
class GINVirtualNodeBaseline(nn.Module):
    """GIN with a single virtual node connected to every atom, summed-in
    before each GIN layer and updated by an MLP between layers.

    Adapted from the OGB ``examples/graphproppred/mol/conv.py`` reference,
    minus the ogb-specific dataset glue, with bond features routed
    through GINEConv (GIN-VN-edge variant — strictly stronger and used
    by every modern OGB-Mol leaderboard entry).

    Hyperparameters (OGB-canonical):
        num_layers   5
        emb_dim      300
        dropout      0.5
        graph_pool   "mean"   # one of {"mean", "sum"}
    """

    def __init__(
        self,
        num_layers: int,
        emb_dim: int,
        dropout: float,
        graph_pool: str,
    ) -> None:
        super().__init__()
        from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
        if num_layers < 2:
            raise ValueError("GIN-VN needs num_layers >= 2")
        self.num_layers = num_layers
        self.dropout = dropout
        self.atom_encoder = AtomEncoder(emb_dim=emb_dim)
        self.bond_encoders = nn.ModuleList(
            [BondEncoder(emb_dim=emb_dim) for _ in range(num_layers)]
        )
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(emb_dim, 2 * emb_dim),
                nn.BatchNorm1d(2 * emb_dim),
                nn.ReLU(),
                nn.Linear(2 * emb_dim, emb_dim),
            )
            self.convs.append(GINEConv(mlp, train_eps=True))
            self.bns.append(nn.BatchNorm1d(emb_dim))
        self.virtual_node_emb = nn.Embedding(1, emb_dim)
        nn.init.zeros_(self.virtual_node_emb.weight)
        self.virtual_node_mlps = nn.ModuleList()
        for _ in range(num_layers - 1):
            self.virtual_node_mlps.append(
                nn.Sequential(
                    nn.Linear(emb_dim, 2 * emb_dim),
                    nn.BatchNorm1d(2 * emb_dim),
                    nn.ReLU(),
                    nn.Linear(2 * emb_dim, emb_dim),
                    nn.BatchNorm1d(emb_dim),
                    nn.ReLU(),
                )
            )
        self.pool = global_mean_pool if graph_pool == "mean" else global_add_pool
        self._global_add_pool = global_add_pool
        self.head = nn.Linear(emb_dim, 1)

    def forward(self, data) -> torch.Tensor:
        h = self.atom_encoder(data.x)
        n_graphs = int(data.batch.max().item()) + 1
        vn = self.virtual_node_emb(
            torch.zeros(n_graphs, dtype=torch.long, device=h.device)
        )
        for layer in range(self.num_layers):
            h = h + vn[data.batch]
            edge_attr = self.bond_encoders[layer](data.edge_attr)
            h = self.convs[layer](h, data.edge_index, edge_attr)
            h = self.bns[layer](h)
            if layer < self.num_layers - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
                vn_in = self._global_add_pool(h, data.batch) + vn
                vn = self.virtual_node_mlps[layer](vn_in)
                vn = F.dropout(vn, p=self.dropout, training=self.training)
            else:
                h = F.dropout(h, p=self.dropout, training=self.training)
        g = self.pool(h, data.batch)
        return self.head(g).squeeze(-1)


# ---------------------------------------------------------------------------
# GraphGPS  (local MPNN + global self-attention with random-walk PE)
# ---------------------------------------------------------------------------
class GraphGPSBaseline(nn.Module):
    """GraphGPS layers stacked over OGB-encoded atom/bond features +
    random-walk positional encoding (RWPE).

    Hyperparameters (Rampášek et al. 2022 reference for OGB-Mol):
        channels       64
        pe_dim         8
        walk_length    20      # used to compute pe in the data transform
        num_layers     10
        attn_heads     4
        attn_dropout   0.5
        graph_pool     "mean"

    Expects ``data.pe`` of shape (N, walk_length) produced by
    ``torch_geometric.transforms.AddRandomWalkPE(walk_length=walk_length,
    attr_name='pe')``.
    """

    def __init__(
        self,
        channels: int,
        pe_dim: int,
        walk_length: int,
        num_layers: int,
        attn_heads: int,
        attn_dropout: float,
        graph_pool: str,
    ) -> None:
        super().__init__()
        from torch_geometric.nn import GINEConv, GPSConv, global_add_pool, global_mean_pool
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
        self.atom_encoder = AtomEncoder(emb_dim=channels - pe_dim)
        self.pe_proj = nn.Linear(walk_length, pe_dim)
        self.bond_encoder = BondEncoder(emb_dim=channels)
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            local_mlp = nn.Sequential(
                nn.Linear(channels, channels),
                nn.ReLU(),
                nn.Linear(channels, channels),
            )
            local = GINEConv(local_mlp, train_eps=True)
            self.convs.append(
                GPSConv(
                    channels=channels,
                    conv=local,
                    heads=attn_heads,
                    attn_kwargs={"dropout": attn_dropout},
                )
            )
        self.pool = global_mean_pool if graph_pool == "mean" else global_add_pool
        self.head = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(),
            nn.Linear(channels, 1),
        )

    def forward(self, data) -> torch.Tensor:
        x_node = self.atom_encoder(data.x)
        x_pe = self.pe_proj(data.pe)
        h = torch.cat([x_node, x_pe], dim=-1)
        edge_attr = self.bond_encoder(data.edge_attr)
        for conv in self.convs:
            h = conv(h, data.edge_index, data.batch, edge_attr=edge_attr)
        g = self.pool(h, data.batch)
        return self.head(g).squeeze(-1)


# ---------------------------------------------------------------------------
# painn3d — PaiNN over per-peptide atom coords + scalar head
# ---------------------------------------------------------------------------
class PaiNN3DBaseline(nn.Module):
    """PaiNN 3D encoder + scalar regression head.

    Reuses ``src.mmp_model._PaiNN3DBackbone`` (PaiNN over atom features
    + coords, with norm-pool over atoms-per-peptide returning
    ``(B, hidden_nf)``) and adds ``nn.Linear(hidden_nf, 1)`` so the
    model outputs ``(B,)``. Same architecture as MMP painn3d — only
    the readout head differs (scalar here, paired feature there).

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
        feats = self.backbone(batch)                     # (B, hidden_nf)
        return self.head(feats).squeeze(-1)              # (B,)


# ---------------------------------------------------------------------------
# Registry — single source of truth for SP backbone selection.
# Adding a new backbone: write the class with `forward(batch) -> (B,)`,
# then add one entry below. The loader / collate / to_device dispatch
# lives in scripts/main_train_sp.py (_SP_BACKEND).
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
              caller via ``src.config_validation._validate_sp_<kind>``).
    """
    if kind not in _SP_MODEL_REGISTRY:
        raise ValueError(
            f"sp model.kind must be one of {sorted(_SP_MODEL_REGISTRY)}; got {kind!r}"
        )
    return _SP_MODEL_REGISTRY[kind](**hp)
