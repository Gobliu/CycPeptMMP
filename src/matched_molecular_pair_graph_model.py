"""Siamese-F model split into independent backbone + pair head.

Two separable modules so the same backbone can be paired with different
downstream heads or swapped for another encoder. The backbone is selected
via ``backbone.kind`` ∈ ``_BACKBONE_REGISTRY``; new backbones are added by
writing a class with the required ``out_dim`` attribute and
``forward(batch) -> (n_peptides, out_dim)`` API, then registering it in
the registry.

  Backbone   : per-batch input -> per-peptide feature tensor (n_peptides, out_dim).
               - chemprop2d: chemprop MPNN over a BatchMolGraph; aggregation
                 (mean / sum / norm) and batch_norm are configured inside chemprop.
               - painn3d:    PaiNN over per-atom (h, x, edges); norm-pool
                 (sum_per_peptide / 100.0) at the top, matching chemprop's
                 NormAggregation (fixed divisor — preserves a residual size
                 signal while keeping magnitudes optimizer-friendly).

  PairHead   : two pre-extracted feature tensors (f_A, f_B) -> predicted
               ΔPAMPA. Two-hidden-layer concat-MLP:
                 (B, 2*out_dim) -> (B, head_hidden)
                                -> (B, head_hidden) -> (B, 1).
               Not antisymmetric by construction — antisymmetry is learned
               via the swap-augmented training loss.

  MatchedMolecularPairGraphModel : composes Backbone + PairHead.

See docs/design/mmp-architecture-and-sampling-design.md §4 for the
architecture rationale.
"""

import torch
from torch import nn

from src.networks.painn_backbone import PaiNNBackbone


# ---------------------------------------------------------------------------
# Backbone — chemprop 2D D-MPNN
# ---------------------------------------------------------------------------
class _ChempropBackbone(nn.Module):
    """Chemprop D-MPNN feature extractor.

    Wraps ``chemprop.models.MPNN`` (BondMessagePassing + Mean/Sum/Norm
    aggregation + optional batch-norm). ``chemprop`` is imported lazily so
    this module can be imported under conda envs without chemprop installed
    — the import only fires when this backbone is actually constructed.

    forward(bmg) -> (n_peptides, hidden_dim).
    """

    _AGG_NAMES = ("mean", "sum", "norm")

    def __init__(self, cfg: dict):
        super().__init__()
        # Lazy chemprop imports: only fire when chemprop2d backbone is built.
        from chemprop.models import MPNN
        from chemprop.nn import (
            BondMessagePassing,
            MeanAggregation,
            NormAggregation,
            RegressionFFN,
            SumAggregation,
        )

        agg_classes = {
            "mean": MeanAggregation,
            "sum":  SumAggregation,
            "norm": NormAggregation,
        }
        agg_name = cfg["aggregation"]
        if agg_name not in agg_classes:
            raise ValueError(
                f"backbone.chemprop2d.aggregation must be one of {self._AGG_NAMES}; "
                f"got {agg_name!r}"
            )

        mp = BondMessagePassing(
            d_h=cfg["hidden_dim"],
            depth=cfg["depth"],
            dropout=cfg["dropout"],
        )
        # Predictor required by MPNN.__init__ but unused: we only call
        # mpnn.fingerprint(bmg), which stops before the predictor is invoked.
        placeholder_predictor = RegressionFFN(
            n_tasks=1, input_dim=cfg["hidden_dim"], hidden_dim=cfg["hidden_dim"],
        )
        self.mpnn = MPNN(
            message_passing=mp,
            agg=agg_classes[agg_name](),
            predictor=placeholder_predictor,
            batch_norm=cfg["batch_norm"],
        )
        self.out_dim: int = int(cfg["hidden_dim"])

    def forward(self, bmg) -> torch.Tensor:
        return self.mpnn.fingerprint(bmg)


# ---------------------------------------------------------------------------
# Backbone — PaiNN 3D
# ---------------------------------------------------------------------------
class _PaiNN3DBackbone(nn.Module):
    """PaiNN backbone + norm-pool over atoms-per-peptide.

    PaiNN itself returns per-atom embeddings. This wrapper pools them into a
    per-peptide tensor by summing per peptide (via ``index_add_`` over
    ``atom_to_peptide``) and dividing by a fixed constant — chemprop's
    NormAggregation default of 100.0. Matches ``chemprop.nn.NormAggregation``:
    preserves a size signal while keeping activations optimizer-friendly.

    forward(batch) -> (n_peptides, hidden_nf), where ``batch`` is the dict
    produced by ``collate_peptides_3d`` from
    ``src.matched_molecular_pair_graph_3d_loader``:
        h               (sum_atoms, 72)        float32
        x               (sum_atoms, 3)         float32
        edges           list[Tensor, Tensor]
        atom_to_peptide (sum_atoms,)           long, in [0, n_peptides)
        n_peptides      int
    """

    _NORM_DIVISOR = 100.0  # match chemprop NormAggregation default

    def __init__(self, cfg: dict):
        super().__init__()
        self.painn = PaiNNBackbone(
            d_atom=72,                       # cache fixed (chemprop MultiHotAtomFeaturizer.v2)
            hidden_nf=cfg["hidden_nf"],
            n_layers=cfg["n_layers"],
            n_rbf=cfg["n_rbf"],
            cutoff=cfg["cutoff"],
        )
        self.out_dim: int = int(cfg["hidden_nf"])

    def forward(self, batch: dict) -> torch.Tensor:
        atom_emb = self.painn(batch["h"], batch["x"], batch["edges"])  # (sum_atoms, hidden)
        n_peps = int(batch["n_peptides"])
        out = atom_emb.new_zeros((n_peps, atom_emb.size(-1)))
        out.index_add_(0, batch["atom_to_peptide"], atom_emb)
        return out / self._NORM_DIVISOR


# ---------------------------------------------------------------------------
# Backbone registry — single source of truth for backbone selection.
# Adding a new backbone: write the class with `out_dim` + `forward(batch) ->
# (n_peptides, out_dim)`, then add one entry below. Train-script dispatch
# (loader / sampler / collate) is registered separately in the train script.
# ---------------------------------------------------------------------------
class _AttentiveFPPairBackbone(nn.Module):
    """AttentiveFP encoder over OGB-featurized peptides.

    Replaces chemprop's D-MPNN with PyG's AttentiveFP for the 2D
    pair-graph siamese-F architecture. Inputs are PyG ``Batch`` objects
    produced by ``src.matched_molecular_pair_graph_pyg_loader``:

        batch.x          (sum_atoms, 9)   long   — OGB atom feats (incl. chirality)
        batch.edge_index (2, sum_edges)   long
        batch.edge_attr  (sum_edges, 3)   long   — OGB bond feats (incl. E/Z stereo)
        batch.batch      (sum_atoms,)     long   — peptide assignment in [0, n_peptides)

    Forward returns ``(n_peptides, hidden_dim)`` per-graph embeddings —
    the GRU readout output of PyG's AttentiveFP with ``out_channels``
    set equal to ``hidden_channels`` so the head sees feature vectors,
    not scalar predictions.

    PyG + ogb imports are lazy so the file can be imported under the
    chemprop env (where PyG may be absent) without triggering an
    ImportError; the lazy import only fires when this backbone is
    actually instantiated.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        from torch_geometric.nn.models import AttentiveFP
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
        hidden = int(cfg["hidden_dim"])
        self.atom_encoder = AtomEncoder(emb_dim=hidden)
        self.bond_encoder = BondEncoder(emb_dim=hidden)
        self.gnn = AttentiveFP(
            in_channels=hidden,
            hidden_channels=hidden,
            out_channels=hidden,
            edge_dim=hidden,
            num_layers=cfg["num_layers"],
            num_timesteps=cfg["num_timesteps"],
            dropout=cfg["dropout"],
        )
        self.out_dim: int = hidden

    def forward(self, batch) -> torch.Tensor:
        x = self.atom_encoder(batch.x)
        edge_attr = self.bond_encoder(batch.edge_attr)
        return self.gnn(x, batch.edge_index, edge_attr, batch.batch)


class _GINVNPairBackbone(nn.Module):
    """GIN with virtual node (GINEConv variant) as the per-peptide encoder.

    Mirrors OGB's canonical 2D GNN baseline (Hu et al., 2020). Inputs
    are PyG ``Batch`` objects with OGB categorical atom/bond features
    (same featurization as the AttentiveFP pair backbone). Forward
    returns ``(n_peptides, emb_dim)`` per-graph embeddings via mean
    pooling — no scalar regression head; the pair head sees feature
    vectors.

    PyG / ogb imports are lazy so this module can be imported under the
    chemprop env without triggering an ImportError.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        from torch.nn import functional as F  # noqa: F401  (used by forward via self)
        from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
        num_layers = int(cfg["num_layers"])
        emb_dim = int(cfg["emb_dim"])
        if num_layers < 2:
            raise ValueError("GIN-VN needs num_layers >= 2")
        self.num_layers = num_layers
        self.dropout = float(cfg["dropout"])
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
        graph_pool = cfg["graph_pool"]
        self._graph_pool = global_mean_pool if graph_pool == "mean" else global_add_pool
        self._global_add_pool = global_add_pool
        self.out_dim: int = emb_dim

    def forward(self, batch) -> torch.Tensor:
        from torch.nn import functional as F
        h = self.atom_encoder(batch.x)
        n_graphs = int(batch.batch.max().item()) + 1
        vn = self.virtual_node_emb(
            torch.zeros(n_graphs, dtype=torch.long, device=h.device)
        )
        for layer in range(self.num_layers):
            h = h + vn[batch.batch]
            edge_attr = self.bond_encoders[layer](batch.edge_attr)
            h = self.convs[layer](h, batch.edge_index, edge_attr)
            h = self.bns[layer](h)
            if layer < self.num_layers - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
                vn_in = self._global_add_pool(h, batch.batch) + vn
                vn = self.virtual_node_mlps[layer](vn_in)
                vn = F.dropout(vn, p=self.dropout, training=self.training)
            else:
                h = F.dropout(h, p=self.dropout, training=self.training)
        return self._graph_pool(h, batch.batch)


class _GraphGPSPairBackbone(nn.Module):
    """GraphGPS encoder over OGB-featurized peptides + RWSE positional encoding.

    Hybrid graph transformer (Rampášek et al. 2022): each layer combines a
    local MPNN (GINEConv) with global self-attention. Atom inputs are
    OGB categorical features projected by ``AtomEncoder`` plus Random Walk
    Structural Encoding (RWSE), projected to ``hidden_dim`` and added to
    the atom embedding. Bond features go through ``BondEncoder`` and are
    consumed by the inner GINEConv inside each ``GPSConv`` layer.

    Inputs are PyG ``Batch`` objects from
    ``src.matched_molecular_pair_graph_pyg_loader.PeptidePairGraphPyGLoader``
    built with ``rwse_walk_length`` set; the loader attaches
    ``batch.random_walk_pe`` of shape ``(sum_atoms, walk_length)``.

    Forward returns ``(n_peptides, hidden_dim)`` per-graph embeddings via
    mean or sum pool — no scalar regression head; the pair head sees
    feature vectors.

    PyG / ogb imports are lazy so this module can be imported under envs
    where PyG is absent.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        from torch_geometric.nn import (
            GPSConv, GINEConv, global_mean_pool, global_add_pool,
        )
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

        hidden      = int(cfg["hidden_dim"])
        num_layers  = int(cfg["num_layers"])
        attn_heads  = int(cfg["attn_heads"])
        dropout     = float(cfg["dropout"])
        walk_length = int(cfg["rwse_walk_length"])
        graph_pool  = cfg["graph_pool"]

        if hidden % attn_heads != 0:
            raise ValueError(
                f"backbone.graphgps.hidden_dim ({hidden}) must be divisible by "
                f"attn_heads ({attn_heads})"
            )

        self.atom_encoder = AtomEncoder(emb_dim=hidden)
        self.bond_encoder = BondEncoder(emb_dim=hidden)
        # RWSE projector: walk_length-d return-probability vector -> hidden
        self.rwse_encoder = nn.Sequential(
            nn.Linear(walk_length, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            gine_mlp = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
            )
            mpnn = GINEConv(gine_mlp, edge_dim=hidden)
            self.convs.append(
                GPSConv(channels=hidden, conv=mpnn, heads=attn_heads, dropout=dropout)
            )

        if graph_pool == "mean":
            self._graph_pool = global_mean_pool
        elif graph_pool == "sum":
            self._graph_pool = global_add_pool
        else:
            raise ValueError(
                f"backbone.graphgps.graph_pool must be 'mean' or 'sum'; got {graph_pool!r}"
            )
        self.out_dim: int = hidden

    def forward(self, batch) -> torch.Tensor:
        x = self.atom_encoder(batch.x) + self.rwse_encoder(batch.random_walk_pe)
        edge_attr = self.bond_encoder(batch.edge_attr)
        for conv in self.convs:
            x = conv(x, batch.edge_index, batch.batch, edge_attr=edge_attr)
        return self._graph_pool(x, batch.batch)


_BACKBONE_REGISTRY: dict[str, type[nn.Module]] = {
    "chemprop2d":  _ChempropBackbone,
    "painn3d":     _PaiNN3DBackbone,
    "attentivefp": _AttentiveFPPairBackbone,
    "gin_vn":      _GINVNPairBackbone,
    "graphgps":    _GraphGPSPairBackbone,
}


def build_backbone(backbone_cfg: dict) -> nn.Module:
    """Construct the backbone selected by ``backbone_cfg["kind"]``.

    ``backbone_cfg`` shape:

        {"kind": "chemprop2d" | "painn3d",
         "chemprop2d": {...},
         "painn3d":    {...}}

    Only the per-kind block matching ``kind`` is consumed; the others are
    ignored (they're allowed to be present so a single YAML can carry both
    sets of hyperparameters).
    """
    kind = backbone_cfg["kind"]
    if kind not in _BACKBONE_REGISTRY:
        raise ValueError(
            f"backbone.kind must be one of {sorted(_BACKBONE_REGISTRY)}; got {kind!r}"
        )
    return _BACKBONE_REGISTRY[kind](backbone_cfg[kind])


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
        h = head_cfg["hidden_dim"]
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
class MatchedMolecularPairGraphModel(nn.Module):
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
