"""Per-peptide feature-extractor backbones, shared between Pair and Single models.

Each backbone is an ``nn.Module`` with:
  * ``out_dim``: int  — feature width of the per-peptide output.
  * ``forward(batch) -> (n_peptides, out_dim)``: the per-batch input shape
    depends on the backbone's featurizer (chemprop ``BatchMolGraph`` or PyG
    ``Batch``).

Backbones are wired in via the ``_BACKBONE_REGISTRY`` dict / ``build_backbone``
factory at the bottom. Adding a new backbone: write the class with the API
above, then add one entry to the registry.

  chemprop2d:  chemprop MPNN over a BatchMolGraph; aggregation
               (mean / sum / norm) and batch_norm are configured inside chemprop.
  attentivefp: AttentiveFP encoder over OGB-featurized peptides; GRU readout.
  gin_vn:      GIN with virtual node (GINEConv variant) — OGB canonical 2D baseline.
  graphgps:    GraphGPS hybrid (local MPNN + global attention) + RWSE positional encoding.
  pna:         Principal Neighbourhood Aggregation — multiple aggregators + degree scalers.

Heavy backbone-specific deps (chemprop / PyG / ogb) are lazy-imported
inside each class's ``__init__`` so this module can be imported under any
conda env without pulling them in eagerly — the import only fires when the
specific backbone is actually constructed.
"""

import torch
from torch import nn
from torch.nn import functional as F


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
                f"backbone.chemprop2d.aggregation must be one of {tuple(agg_classes)}; "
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
        # Freeze the unused predictor. Its weights stay in the state_dict, so
        # existing checkpoints still load, but they drop out of
        # ``print_parameters_count`` (which filters on requires_grad) instead of
        # inflating the reported size of every chemprop2d model. They already
        # received no gradient -- fingerprint() never reaches them.
        for p in self.mpnn.predictor.parameters():
            p.requires_grad_(False)
        self.out_dim: int = int(cfg["hidden_dim"])

    def forward(self, bmg) -> torch.Tensor:
        return self.mpnn.fingerprint(bmg)


# ---------------------------------------------------------------------------
# Backbone — AttentiveFP (PyG)
# ---------------------------------------------------------------------------
class _AttentiveFPBackbone(nn.Module):
    """AttentiveFP encoder over OGB-featurized peptides.

    Replaces chemprop's D-MPNN with PyG's AttentiveFP for the 2D
    pair-graph siamese-F architecture. Inputs are PyG ``Batch`` objects
    produced by ``src.loaders.pyg_loader``:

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


# ---------------------------------------------------------------------------
# Backbone — GIN with virtual node (PyG)
# ---------------------------------------------------------------------------
class _GINVNBackbone(nn.Module):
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
        if graph_pool == "mean":
            self._graph_pool = global_mean_pool
        elif graph_pool == "sum":
            self._graph_pool = global_add_pool
        else:
            raise ValueError(
                f"backbone.gin_vn.graph_pool must be 'mean' or 'sum'; got {graph_pool!r}"
            )
        # The virtual node always aggregates by sum regardless of graph_pool:
        # it accumulates the whole graph, it does not read out a mean feature.
        self._global_add_pool = global_add_pool
        self.out_dim: int = emb_dim

    def forward(self, batch) -> torch.Tensor:
        h = self.atom_encoder(batch.x)
        # batch.num_graphs, not batch.batch.max().item(): the latter forces a
        # GPU->CPU sync on every forward pass to recover a count PyG already has.
        vn = self.virtual_node_emb(
            torch.zeros(batch.num_graphs, dtype=torch.long, device=h.device)
        )
        for layer in range(self.num_layers):
            h = h + vn[batch.batch]
            edge_attr = self.bond_encoders[layer](batch.edge_attr)
            h = self.convs[layer](h, batch.edge_index, edge_attr)
            h = self.bns[layer](h)
            if layer < self.num_layers - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
                vn_in = self._global_add_pool(h, batch.batch, size=batch.num_graphs) + vn
                vn = self.virtual_node_mlps[layer](vn_in)
                vn = F.dropout(vn, p=self.dropout, training=self.training)
            else:
                h = F.dropout(h, p=self.dropout, training=self.training)
        return self._graph_pool(h, batch.batch, size=batch.num_graphs)


# ---------------------------------------------------------------------------
# Backbone — GraphGPS (PyG)
# ---------------------------------------------------------------------------
class _GraphGPSBackbone(nn.Module):
    """GraphGPS encoder over OGB-featurized peptides + RWSE positional encoding.

    Hybrid graph transformer (Rampášek et al. 2022): each layer combines a
    local MPNN (GINEConv) with global self-attention. Atom inputs are
    OGB categorical features projected by ``AtomEncoder`` plus Random Walk
    Structural Encoding (RWSE), projected to ``hidden_dim`` and added to
    the atom embedding. Bond features go through ``BondEncoder`` and are
    consumed by the inner GINEConv inside each ``GPSConv`` layer.

    Inputs are PyG ``Batch`` objects from
    ``src.loaders.pyg_loader.PyGLoader``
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
        return self._graph_pool(x, batch.batch, size=batch.num_graphs)


# ---------------------------------------------------------------------------
# Backbone — PNA (PyG)
# ---------------------------------------------------------------------------
# The canonical PNA setting (Corso et al., NeurIPS 2020): every layer applies
# all four aggregators and all three degree scalers, then mixes the twelve
# results. Varying these is an ablation of PNA, not a hyperparameter of it, so
# they are fixed here rather than exposed in the config.
_PNA_AGGREGATORS = ["mean", "min", "max", "std"]
_PNA_SCALERS = ["identity", "amplification", "attenuation"]


class _PNABackbone(nn.Module):
    """Principal Neighbourhood Aggregation encoder over OGB-featurized peptides.

    The other three backbones all reduce a neighbourhood by summation:
    chemprop2d sums bond messages, gin_vn and graphgps both sum inside a
    ``GINEConv``. PNA's claim is that one aggregator cannot separate
    neighbourhoods a different one would, so each layer runs four aggregators
    side by side and rescales each by node degree.

    Inputs are PyG ``Batch`` objects with OGB categorical atom/bond features
    (same featurization as gin_vn — no positional encoding needed). Forward
    returns ``(n_peptides, emb_dim)`` per-graph embeddings via mean or sum
    pool; the pair head sees feature vectors, not a scalar prediction.

    ``cfg["deg"]`` is the training-set atom-degree histogram: ``deg[i]`` counts
    atoms of in-degree ``i``. PNAConv turns it into the constants that
    normalise its degree scalers, so it is a training-set statistic and must
    never be computed over val/test peptides. ``scripts/build_pna_degree_histogram.py``
    writes one per split and ``run_sweep.py`` fills this field in per split; a
    hand-written single-split config has to carry the list itself. The derived
    constants land in the checkpoint as the ``avg_deg_lin`` / ``avg_deg_log``
    buffers, so a reloaded model keeps the histogram it trained with even if
    the config it is rebuilt from carries a different one.

    ``graph_pool`` is ``mean`` in the shipped configs, matching every other
    backbone. Sum pooling is tempting here — all four PNA aggregators are
    scale-invariant, so unlike gin_vn (whose virtual node sums over the graph)
    nothing else carries molecule size, and at initialisation sum does give a
    wider spread of pooled features across peptides. That reverses under
    training. Over 150 steps on split 0, sum started at loss 5.91 against
    mean's 0.37 — unnormalised sums over ~70 atoms blow up the feature scale
    for the head to undo — and finished with *less* across-peptide spread than
    mean (0.330 vs 0.395). Initialisation spread does not predict the trained
    model here; measure before changing this.

    PyG / ogb imports are lazy so this module can be imported under the
    chemprop env without triggering an ImportError.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        from torch_geometric.nn import PNAConv, global_add_pool, global_mean_pool
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

        num_layers = int(cfg["num_layers"])
        emb_dim = int(cfg["emb_dim"])
        towers = int(cfg["towers"])
        if num_layers < 2:
            raise ValueError("PNA needs num_layers >= 2")
        if emb_dim % towers != 0:
            raise ValueError(
                f"backbone.pna.emb_dim ({emb_dim}) must be divisible by "
                f"towers ({towers})"
            )
        deg = torch.tensor(cfg["deg"], dtype=torch.long)
        if deg.numel() < 2 or int(deg.sum()) <= 0:
            raise ValueError(
                f"backbone.pna.deg must be a non-empty degree histogram with a "
                f"positive total; got {cfg['deg']!r}"
            )

        self.num_layers = num_layers
        self.dropout = float(cfg["dropout"])
        self.atom_encoder = AtomEncoder(emb_dim=emb_dim)
        self.bond_encoders = nn.ModuleList(
            [BondEncoder(emb_dim=emb_dim) for _ in range(num_layers)]
        )
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                PNAConv(
                    in_channels=emb_dim,
                    out_channels=emb_dim,
                    aggregators=_PNA_AGGREGATORS,
                    scalers=_PNA_SCALERS,
                    deg=deg,
                    edge_dim=emb_dim,
                    towers=towers,
                )
            )
            self.bns.append(nn.BatchNorm1d(emb_dim))

        graph_pool = cfg["graph_pool"]
        if graph_pool == "mean":
            self._graph_pool = global_mean_pool
        elif graph_pool == "sum":
            self._graph_pool = global_add_pool
        else:
            raise ValueError(
                f"backbone.pna.graph_pool must be 'mean' or 'sum'; got {graph_pool!r}"
            )
        self.out_dim: int = emb_dim

    def forward(self, batch) -> torch.Tensor:
        h = self.atom_encoder(batch.x)
        for layer in range(self.num_layers):
            edge_attr = self.bond_encoders[layer](batch.edge_attr)
            h = self.convs[layer](h, batch.edge_index, edge_attr)
            h = self.bns[layer](h)
            if layer < self.num_layers - 1:
                h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self._graph_pool(h, batch.batch, size=batch.num_graphs)


# ---------------------------------------------------------------------------
# Backbone registry — single source of truth for backbone selection.
# Adding a new backbone: write the class with `out_dim` + `forward(batch) ->
# (n_peptides, out_dim)`, then add one entry below. The matching data side
# (which loader and featurization the kind needs) is registered separately in
# `src/loaders/loader_factory.py`.
# ---------------------------------------------------------------------------
_BACKBONE_REGISTRY: dict[str, type[nn.Module]] = {
    "chemprop2d":  _ChempropBackbone,
    "attentivefp": _AttentiveFPBackbone,
    "gin_vn":      _GINVNBackbone,
    "graphgps":    _GraphGPSBackbone,
    "pna":         _PNABackbone,
}


def build_backbone(backbone_cfg: dict) -> nn.Module:
    """Construct the backbone selected by ``backbone_cfg["kind"]``.

    ``backbone_cfg`` shape:

        {"kind": "chemprop2d" | "attentivefp" | "gin_vn" | "graphgps" | "pna",
         "chemprop2d":  {...},
         "attentivefp": {...},
         "gin_vn":      {...},
         "graphgps":    {...},
         "pna":         {...}}

    Only the per-kind block matching ``kind`` is consumed; the others are
    ignored (they're allowed to be present so a single YAML can carry both
    sets of hyperparameters).
    """
    if "kind" not in backbone_cfg:
        raise KeyError("backbone_cfg missing required key 'kind'")
    kind = backbone_cfg["kind"]
    if kind not in _BACKBONE_REGISTRY:
        raise ValueError(
            f"backbone.kind must be one of {sorted(_BACKBONE_REGISTRY)}; got {kind!r}"
        )
    if kind not in backbone_cfg:
        raise KeyError(f"backbone_cfg missing block for kind {kind!r}")
    return _BACKBONE_REGISTRY[kind](backbone_cfg[kind])
