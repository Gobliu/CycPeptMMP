"""Siamese-F Pair model: shared backbone + a pair head over the two features.

The backbone layer (chemprop2d / painn3d / attentivefp / gin_vn / graphgps)
lives in ``src.networks.backbones``; this module composes it with a pair head
and provides the ``PairModel`` top-level wrapper.

Two pair heads, differing only in how the feature pair is presented to the
MLP. Both take ``(f_A, f_B)`` of width ``D``, return ``(B, 1)``, and share the
same 3-linear body with ``h = 2 * in_dim``:

  ConcatPairHead        z = [f_A, f_B]                          (2D)
  DiffMeanCosPairHead   z = [d, m, cos]                         (2D + 1)
                          d   = f_B - f_A                (odd under swap)
                          m   = (f_A + f_B) / 2          (even under swap)
                          cos = cos(f_A, f_B)            (even under swap)

``[d, m]`` is an invertible linear map of ``[f_A, f_B]`` (``f_A = m - d/2``,
``f_B = m + d/2``), so the two heads span the same functions of the feature
pair and neither is more expressive. What differs is that the second hands
the MLP the odd and even components separately instead of leaving the first
Linear to discover them. Whether that helps is untested — it is an
inductive-bias argument, not a capacity one.

How much the split can buy depends on the loss mode, because the two modes
combine the head's two orderings differently:

  ``mse``              eval scores ``0.5 * (head(f_A, f_B) - head(f_B, f_A))``
                       (``evaluate_pool(symmetrize=True)``) — an exact odd
                       projection, so every even thing the head computes is
                       discarded at the output.
  ``significance_bce`` there is no exact odd projection. Training scores the
                       forward logit against ``t`` and the swapped one against
                       ``1 - t``; eval reads direction from
                       ``combined_confidence = 0.5 * (s_fwd + (1 - s_swp))``,
                       an average on the PROBABILITY scale. Sigmoid is
                       nonlinear, so the even part of the logit does not
                       cancel — it is only pushed down by the swap-augmented
                       loss. The reparameterization argument is correspondingly
                       weaker here.

``cos`` is the one term outside the linear span of ``[f_A, f_B]``, and it is
bounded, unlike ``d`` and ``m``.

  PairModel : composes Backbone (via ``build_backbone``) + a pair head
              (via ``build_pair_head``, dispatching on ``head.kind``).

See docs/design/pair-architecture-and-sampling-design.md §4 for the
architecture rationale.
"""

import torch
from torch import nn

from src.networks.backbones import build_backbone


# ---------------------------------------------------------------------------
# Pair heads — both map two peptide features to one scalar
# ---------------------------------------------------------------------------
class ConcatPairHead(nn.Module):
    """Pair head over the raw concatenation ``z = [f_A, f_B]``.

    The original head. Input width is ``2 * feature_dim``; the first Linear
    therefore computes ``W_A f_A + W_B f_B``, which already spans the
    difference and the mean — see the module docstring.

    forward(f_A, f_B) -> Tensor of shape (B, 1). The scalar is read as Delta_y
    under ``loss.kind == mse`` and as a logit (``s = sigmoid(z) = P(A more
    permeable than B)``) under ``significance_bce``.

    Not antisymmetric by construction. Every caller runs both orderings —
    ``main_train_pair.train_one_epoch`` (swap-augmented loss),
    ``evaluate_pool(symmetrize=True)``, ``evaluate_pool_significance`` and
    ``main_infer_pair`` — and combines them per the module docstring.
    """

    def __init__(self, head_cfg: dict, feature_dim: int):
        super().__init__()
        self.in_dim = 2 * feature_dim
        self.net = _three_linear_mlp(self.in_dim, head_cfg["dropout"])

    def forward(self, f_A: torch.Tensor, f_B: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([f_A, f_B], dim=-1))


class DiffMeanCosPairHead(nn.Module):
    """Pair head over ``z = [d, m, cos]`` — the odd/even split of the pair.

    Input width is ``2 * feature_dim + 1``. Carries the same information as
    ``ConcatPairHead`` (``[d, m]`` is an invertible linear map of
    ``[f_A, f_B]``) plus the cosine, which is not in that span.

    The antisymmetry note on ``ConcatPairHead`` applies here unchanged: this
    head is not antisymmetric on its own either. ``d`` flips sign under swap
    while ``m`` and ``cos`` do not, so the caller's swap handling is unaffected
    by which head is in use.

    ``cos`` is computed without an epsilon floor: a zero-norm feature yields
    NaN, which propagates to the loss and stops training loudly, rather than
    being silently rescued the way ``F.cosine_similarity``'s default ``eps``
    would. Fast-fail, per docs/code/error-handling-exceptions.md.
    """

    def __init__(self, head_cfg: dict, feature_dim: int):
        super().__init__()
        self.in_dim = 2 * feature_dim + 1
        self.net = _three_linear_mlp(self.in_dim, head_cfg["dropout"])

    def forward(self, f_A: torch.Tensor, f_B: torch.Tensor) -> torch.Tensor:
        diff = f_B - f_A
        mean = 0.5 * (f_A + f_B)
        cosine = (
            (f_A * f_B).sum(dim=-1)
            / (torch.linalg.vector_norm(f_A, dim=-1)
               * torch.linalg.vector_norm(f_B, dim=-1))
        ).unsqueeze(-1)
        return self.net(torch.cat([diff, mean, cosine], dim=-1))


class ConcatHadamardPairHead(nn.Module):
    """Pair head over ``z = [f_A, f_B, f_A * f_B]`` — concat plus the product.

    Input width is ``3 * feature_dim``. Strictly contains ``ConcatPairHead``'s
    representation, so it cannot be less expressive; what it adds is the
    elementwise product, a multiplicative interaction the other two heads can
    only approximate through the MLP.

    The product alone would be useless here: ``f_A * f_B`` is symmetric, so a
    head built on it would give ``z_fwd == z_swp`` and carry no direction at
    all. It is the concat part that makes the head order-sensitive; the product
    rides along as an even term, like ``mean`` and ``cos`` in
    ``DiffMeanCosPairHead``.

    Note this head is larger than the other two — ``_three_linear_mlp`` derives
    its hidden width from ``in_dim``, so a wider input means ~2.2x the head
    parameters of ``concat``. A win here is therefore not attributable to the
    parameterization alone.
    """

    def __init__(self, head_cfg: dict, feature_dim: int):
        super().__init__()
        self.in_dim = 3 * feature_dim
        self.net = _three_linear_mlp(self.in_dim, head_cfg["dropout"])

    def forward(self, f_A: torch.Tensor, f_B: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([f_A, f_B, f_A * f_B], dim=-1))


class ConcatDiffHadamardPairHead(nn.Module):
    """Pair head over ``z = [f_A, f_B, f_A - f_B, f_A * f_B]`` — the InferSent block.

    Input width is ``4 * feature_dim``. The sentence-pair encoder convention
    (Conneau et al. 2017), where two independently encoded inputs are combined
    as ``[u, v, u-v, u*v]`` before a classifier.

    Relative to ``ConcatHadamardPairHead`` this adds only ``f_A - f_B``, which
    is spanned linearly by ``[f_A, f_B]`` — so it adds no expressiveness, it
    only hands the first Linear the odd component pre-formed instead of leaving
    it to be discovered. The Hadamard block remains the one term outside that
    span.

    Two caveats worth carrying into any comparison:

    Capacity. ``_three_linear_mlp`` derives its hidden width from ``in_dim``,
    so 4D input gives roughly 3.7x the head parameters of ``concat`` and 1.8x
    ``concat_hadamard``. A win is not attributable to the parameterization
    without a width-matched control.

    Provenance. The block comes from natural-language inference, where the two
    inputs have fixed asymmetric roles (premise, hypothesis) and order carries
    meaning. Here every caller runs both orderings and combines them, so the
    even terms are cancelled (``mse``) or suppressed (``significance_bce``).
    That does not make them inert — the MLP is nonlinear, so an even input can
    still modulate the odd output — but the block is doing something different
    from what it does in the setting it was designed for.
    """

    def __init__(self, head_cfg: dict, feature_dim: int):
        super().__init__()
        self.in_dim = 4 * feature_dim
        self.net = _three_linear_mlp(self.in_dim, head_cfg["dropout"])

    def forward(self, f_A: torch.Tensor, f_B: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([f_A, f_B, f_A - f_B, f_A * f_B], dim=-1))


# ---------------------------------------------------------------------------
# Composed model
# ---------------------------------------------------------------------------
class PairModel(nn.Module):
    """Backbone + pair head, composed.

    For training and per-pool eval the caller should:

        features = model.backbone(batch_combined)   # one backbone pass over 2*B peptides
        f_A = features[idx_A]                       # pick A-side rows
        f_B = features[idx_B]                       # pick B-side rows
        out_fwd = model.head(f_A, f_B)
        out_swp = model.head(f_B, f_A)              # second ordering

    and combine the two orderings per the module docstring (exact
    antisymmetrization under ``mse``; ``combined_confidence`` under
    ``significance_bce``).

    For single-pair inference the convenience ``forward(batch_A, batch_B)``
    is fine — it costs two backbone passes per call but that's acceptable
    for the per-edge inference scenario.
    """

    def __init__(self, backbone_cfg: dict, head_cfg: dict):
        super().__init__()
        self.backbone = build_backbone(backbone_cfg)
        self.head     = build_pair_head(head_cfg, feature_dim=self.backbone.out_dim)

    def forward(self, batch_A, batch_B) -> torch.Tensor:
        f_A = self.backbone(batch_A)
        f_B = self.backbone(batch_B)
        return self.head(f_A, f_B)


# ---------------------------------------------------------------------------
# Head registry + factory (mirrors src.networks.backbones.build_backbone).
# Adding a new pair head: write the class with `forward(f_A, f_B) -> (B, 1)`
# and `__init__(head_cfg, feature_dim)`, then add one entry below and to
# `_HEAD_KINDS` in src/config_validation.py.
# ---------------------------------------------------------------------------
_PAIR_HEAD_REGISTRY = {
    "concat":               ConcatPairHead,
    "diff_mean_cos":        DiffMeanCosPairHead,
    "concat_hadamard":      ConcatHadamardPairHead,
    "concat_diff_hadamard": ConcatDiffHadamardPairHead,
}


def build_pair_head(head_cfg: dict, feature_dim: int) -> nn.Module:
    """Instantiate the pair head named by ``head_cfg['kind']``.

    ``feature_dim`` is the backbone's ``out_dim`` (the width of one peptide
    feature). Each head derives its own input width from it, since the two
    parameterizations are not the same width.
    """
    kind = head_cfg["kind"]
    if kind not in _PAIR_HEAD_REGISTRY:
        raise ValueError(
            f"head.kind must be one of {list(_PAIR_HEAD_REGISTRY)}; got {kind!r}"
        )
    return _PAIR_HEAD_REGISTRY[kind](head_cfg, feature_dim)


# ---------------------------------------------------------------------------
# Shared MLP body
# ---------------------------------------------------------------------------
def _three_linear_mlp(in_dim: int, dropout: float) -> nn.Sequential:
    """3 linear layers (2 hidden + 1 output) with ReLU + dropout between them.

    Hidden width is fixed at ``2 * in_dim`` so capacity scales with whatever
    parameterization the head feeds in (no separate YAML knob).

        in_dim ─ Linear ─-> 2*in_dim ─ ReLU ─ Dropout ─ Linear ─-> 2*in_dim
               ─ ReLU ─ Dropout ─ Linear ─-> 1
    """
    h = 2 * in_dim
    return nn.Sequential(
        nn.Linear(in_dim, h),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(h, h),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(h, 1),
    )
