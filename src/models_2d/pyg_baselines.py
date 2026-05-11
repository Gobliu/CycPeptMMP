"""2D-GNN baselines on PyG: AttentiveFP, GIN-VN, GraphGPS.

Single dispatch entry point: ``build_pyg_baseline(kind, hp)``. All three
models output a scalar regression target on a PyG mini-batch and share
the same I/O contract:

    forward(data) -> (B,) tensor of predicted PAMPA_norm

Featurization assumed: OGB ``smiles2graph`` (categorical 9-atom feats,
3-bond feats), wrapped in ``torch_geometric.data.Data`` with fields
``x`` (N, 9, long), ``edge_index`` (2, E, long), ``edge_attr`` (E, 3,
long), ``batch`` (N,). For GraphGPS the data also carries ``pe`` (N,
walk_length, float) from ``AddRandomWalkPE``.

References (architectural):
    AttentiveFP   — Xiong et al., J Med Chem 2020. PyG class
                    ``torch_geometric.nn.models.AttentiveFP``.
    GIN-VN        — Xu et al., ICLR 2019 (GIN); Gilmer et al. 2017
                    (virtual node). OGB-canonical 2D baseline.
    GraphGPS      — Rampášek et al., NeurIPS 2022. Local MPNN
                    (GINEConv) interleaved with global self-attention
                    + random-walk positional encoding.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from torch_geometric.nn import (
    AttentiveFP as _AttentiveFP,
    GINEConv,
    GPSConv,
    global_add_pool,
    global_mean_pool,
)
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
def build_pyg_baseline(kind: str, hp: dict) -> nn.Module:
    """Return a 2D-GNN baseline module given ``kind`` and its hp dict.

    Args:
        kind: one of {"attentivefp", "gin_vn", "graphgps"}.
        hp:   model-specific hyperparameter dict (validated by the caller).
    """
    if kind == "attentivefp":
        return AttentiveFPBaseline(**hp)
    if kind == "gin_vn":
        return GINVirtualNodeBaseline(**hp)
    if kind == "graphgps":
        return GraphGPSBaseline(**hp)
    raise ValueError(f"unknown 2D baseline kind: {kind!r}")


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
    through GINEConv (i.e. GIN-VN-edge variant — strictly stronger and
    used by every modern OGB-Mol leaderboard entry).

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
        if num_layers < 2:
            raise ValueError("GIN-VN needs num_layers >= 2")
        self.num_layers = num_layers
        self.dropout = dropout
        self.atom_encoder = AtomEncoder(emb_dim=emb_dim)
        self.bond_encoders = nn.ModuleList([BondEncoder(emb_dim=emb_dim) for _ in range(num_layers)])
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
                vn_in = global_add_pool(h, data.batch) + vn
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
