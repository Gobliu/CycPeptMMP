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
               ΔPAMPA. Concat-MLP: (B, 2*out_dim) -> (B, head_hidden) -> (B, 1).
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
_BACKBONE_REGISTRY: dict[str, type[nn.Module]] = {
    "chemprop2d": _ChempropBackbone,
    "painn3d":    _PaiNN3DBackbone,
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
