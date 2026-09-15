"""Tests for the pair heads in src/pair_model.py.

Checks what the module docstring claims about the two parameterizations —
that they carry the same information, that `diff_mean_cos` splits the pair
into its odd and even parts, and that a degenerate feature fails loudly
rather than being silently rescued.

`PairModel` is exercised only through `pair_score`, which is where the
antisymmetry of the model output is imposed. Constructing a full `PairModel`
needs a backbone, whose heavy deps (chemprop / PyG / ogb) are env-specific;
`pair_score` touches nothing but `self.head`, so it is tested against a
stand-in carrying just a head.
"""

import types

import pytest
import torch
import torch.nn.functional as F

from src.config_validation import _HEAD_KINDS, _validate_head
from src.networks.mlp import BlockLinear, block_mlp
from src.pair_model import (
    ConcatDiffHadamardPairHead,
    ConcatHadamardPairHead,
    ConcatPairHead,
    DiffMeanCosPairHead,
    PairModel,
    _PAIR_HEAD_REGISTRY,
    build_pair_head,
)

_FEATURE_DIM = 16
_BATCH = 8
_HEAD_CFG = {"kind": "concat", "dropout": 0.0}


def _pair_score(head, f_A, f_B):
    """Run the real ``PairModel.pair_score`` against a head-only stand-in."""
    return PairModel.pair_score(types.SimpleNamespace(head=head), f_A, f_B)


@pytest.fixture
def features():
    """A reproducible (f_A, f_B) pair of backbone-width features."""
    gen = torch.Generator().manual_seed(0)
    f_A = torch.randn(_BATCH, _FEATURE_DIM, generator=gen)
    f_B = torch.randn(_BATCH, _FEATURE_DIM, generator=gen)
    return f_A, f_B


# ---------------------------------------------------------------------------
# Widths and shapes
# ---------------------------------------------------------------------------
def test_concat_in_dim_is_two_features():
    head = ConcatPairHead(_HEAD_CFG, feature_dim=_FEATURE_DIM)
    assert head.in_dim == 2 * _FEATURE_DIM


def test_diff_mean_cos_in_dim_adds_the_cosine():
    head = DiffMeanCosPairHead(_HEAD_CFG, feature_dim=_FEATURE_DIM)
    assert head.in_dim == 2 * _FEATURE_DIM + 1


def test_concat_hadamard_in_dim_adds_the_product_block():
    head = ConcatHadamardPairHead(_HEAD_CFG, feature_dim=_FEATURE_DIM)
    assert head.in_dim == 3 * _FEATURE_DIM


def test_concat_diff_hadamard_in_dim_is_four_blocks():
    head = ConcatDiffHadamardPairHead(_HEAD_CFG, feature_dim=_FEATURE_DIM)
    assert head.in_dim == 4 * _FEATURE_DIM


def test_concat_diff_hadamard_adds_only_the_difference_to_concat_hadamard(features):
    """The extra block over `concat_hadamard` is f_A - f_B, which [f_A, f_B] spans.

    Pinned as a test because it is the reason a win for this head would not be
    attributable to the difference term: the representation gains nothing the
    3-block head could not already reach, only a pre-formed odd component and
    1.8x the parameters.
    """
    f_A, f_B = features
    three = torch.cat([f_A, f_B, f_A * f_B], dim=-1)
    four = torch.cat([f_A, f_B, f_A - f_B, f_A * f_B], dim=-1)
    assert four.shape[-1] == three.shape[-1] + _FEATURE_DIM
    torch.testing.assert_close(four[..., :2 * _FEATURE_DIM], three[..., :2 * _FEATURE_DIM])
    # the added block is recoverable from the concat part alone
    torch.testing.assert_close(
        four[..., 2 * _FEATURE_DIM:3 * _FEATURE_DIM],
        four[..., :_FEATURE_DIM] - four[..., _FEATURE_DIM:2 * _FEATURE_DIM],
    )


def test_hadamard_product_is_symmetric(features):
    """f_A * f_B is even under swap — it carries no direction on its own.

    This is why the head concatenates it with [f_A, f_B] rather than using it
    alone: a head built only on the product would give z_fwd == z_swp and its
    antisymmetrized logit would be identically zero.
    """
    f_A, f_B = features
    torch.testing.assert_close(f_A * f_B, f_B * f_A)


@pytest.mark.parametrize("kind", _HEAD_KINDS)
def test_output_is_one_scalar_per_pair(kind, features):
    f_A, f_B = features
    head = build_pair_head({"kind": kind, "dropout": 0.0}, feature_dim=_FEATURE_DIM)
    assert head(f_A, f_B).shape == (_BATCH, 1)


# ---------------------------------------------------------------------------
# The [d, m, cos] parameterization
# ---------------------------------------------------------------------------
def test_diff_and_mean_invert_back_to_the_feature_pair(features):
    """[d, m] is an invertible linear map of [f_A, f_B] — the same-span claim."""
    f_A, f_B = features
    d = f_B - f_A
    m = 0.5 * (f_A + f_B)
    torch.testing.assert_close(m - d / 2, f_A)
    torch.testing.assert_close(m + d / 2, f_B)


def test_cosine_term_matches_torch(features):
    f_A, f_B = features
    cosine = (
        (f_A * f_B).sum(dim=-1)
        / (torch.linalg.vector_norm(f_A, dim=-1) * torch.linalg.vector_norm(f_B, dim=-1))
    )
    torch.testing.assert_close(cosine, F.cosine_similarity(f_A, f_B, dim=-1))


def test_swap_parity_of_the_three_blocks(features):
    """d is odd under swap; m and cos are even. This is what the head hands the MLP."""
    f_A, f_B = features
    d_fwd, d_swp = f_B - f_A, f_A - f_B
    m_fwd, m_swp = 0.5 * (f_A + f_B), 0.5 * (f_B + f_A)
    cos_fwd = F.cosine_similarity(f_A, f_B, dim=-1)
    cos_swp = F.cosine_similarity(f_B, f_A, dim=-1)

    torch.testing.assert_close(d_swp, -d_fwd)
    torch.testing.assert_close(m_swp, m_fwd)
    torch.testing.assert_close(cos_swp, cos_fwd)


def test_zero_norm_feature_yields_nan_not_a_rescued_value():
    """No epsilon floor: a zero-norm feature must fail loudly (fast-fail)."""
    head = DiffMeanCosPairHead(_HEAD_CFG, feature_dim=_FEATURE_DIM)
    head.eval()
    f_A = torch.zeros(1, _FEATURE_DIM)
    f_B = torch.ones(1, _FEATURE_DIM)
    assert torch.isnan(head(f_A, f_B)).all()


# ---------------------------------------------------------------------------
# Antisymmetry is the model's job, not the head's and not the loss's
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", _HEAD_KINDS)
def test_head_is_not_antisymmetric_on_its_own(kind, features):
    """No head is odd by construction — PairModel.pair_score makes it so."""
    f_A, f_B = features
    head = build_pair_head({"kind": kind, "dropout": 0.0}, feature_dim=_FEATURE_DIM)
    head.eval()
    assert not torch.allclose(head(f_A, f_B), -head(f_B, f_A))


@pytest.mark.parametrize("kind", _HEAD_KINDS)
def test_pair_score_is_exactly_antisymmetric(kind, features):
    """The model output is odd under swap for any head and any weights.

    This is the invariant censored_mse relies on: it reads the score as
    Delta_y and never has to teach the antisymmetry.
    """
    f_A, f_B = features
    head = build_pair_head({"kind": kind, "dropout": 0.2}, feature_dim=_FEATURE_DIM)
    head.eval()                      # dropout off: the two calls share no masks
    torch.testing.assert_close(_pair_score(head, f_A, f_B),
                               -_pair_score(head, f_B, f_A))


def test_pair_score_antisymmetry_is_broken_by_dropout_in_train_mode(features):
    """Documents the one case where the model output is NOT exactly odd.

    The two head calls inside `pair_score` draw independent dropout masks in
    train mode, so the even parts do not cancel. The score stays odd in
    expectation (the noise is zero-mean), and the identity is exact again at
    eval. Losses see this noise; metrics never do, since eval() is set first.
    """
    f_A, f_B = features
    head = build_pair_head({"kind": "concat", "dropout": 0.2}, feature_dim=_FEATURE_DIM)

    head.train()
    torch.manual_seed(1)
    ab = _pair_score(head, f_A, f_B)
    torch.manual_seed(1)                 # identical RNG state for the swapped call
    ba = _pair_score(head, f_B, f_A)
    assert not torch.allclose(ab, -ba, atol=1e-6)

    head.eval()
    torch.testing.assert_close(_pair_score(head, f_A, f_B),
                               -_pair_score(head, f_B, f_A))


@pytest.mark.parametrize("kind", _HEAD_KINDS)
def test_pair_score_returns_one_scalar_per_pair(kind, features):
    """Shape is (B,), not (B, 1) — losses compare it against a 1-d target."""
    f_A, f_B = features
    head = build_pair_head({"kind": kind, "dropout": 0.0}, feature_dim=_FEATURE_DIM)
    assert _pair_score(head, f_A, f_B).shape == (_BATCH,)


def test_significance_confidence_is_order_consistent(features):
    """sigmoid(score) satisfies P(A>B) + P(B>A) == 1 exactly, with no averaging.

    A corollary of the antisymmetry above rather than a live requirement: the
    only consumer of sigmoid(score) was the archived significance_bce
    objective. Kept because the property is what would make reviving it cheap.
    """
    f_A, f_B = features
    head = build_pair_head({"kind": "concat", "dropout": 0.0}, feature_dim=_FEATURE_DIM)
    head.eval()
    s_AB = torch.sigmoid(_pair_score(head, f_A, f_B))
    s_BA = torch.sigmoid(_pair_score(head, f_B, f_A))
    torch.testing.assert_close(s_AB + s_BA, torch.ones(_BATCH))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def test_registry_matches_the_validator_kinds():
    """src/config_validation.py::_HEAD_KINDS mirrors the registry — keep them in sync."""
    assert tuple(_PAIR_HEAD_REGISTRY) == _HEAD_KINDS


@pytest.mark.parametrize(
    "kind,expected",
    [("concat", ConcatPairHead),
     ("diff_mean_cos", DiffMeanCosPairHead),
     ("concat_hadamard", ConcatHadamardPairHead),
     ("concat_diff_hadamard", ConcatDiffHadamardPairHead)],
)
def test_build_pair_head_dispatches_on_kind(kind, expected):
    head = build_pair_head({"kind": kind, "dropout": 0.0}, feature_dim=_FEATURE_DIM)
    assert isinstance(head, expected)


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="head.kind must be one of"):
        build_pair_head({"kind": "concat_mlp", "dropout": 0.0}, feature_dim=_FEATURE_DIM)


def test_missing_kind_is_rejected():
    """No default — an old config without head.kind must fail, not silently concat."""
    with pytest.raises(KeyError):
        build_pair_head({"dropout": 0.0}, feature_dim=_FEATURE_DIM)


def test_block_mlp_with_one_block_is_the_plain_three_linear_stack():
    mlp = block_mlp(in_dim=128, hidden_dim=512, dropout=0.1, n_blocks=1)
    assert isinstance(mlp[0], torch.nn.Linear)
    assert mlp[0].weight.shape == (512, 128)
    assert mlp[3].weight.shape == (512, 512)
    assert mlp[6].weight.shape == (1, 512)


def test_block_mlp_cuts_only_the_first_layer_into_blocks():
    mlp = block_mlp(in_dim=128, hidden_dim=512, dropout=0.0, n_blocks=4)
    first = mlp[0]
    assert isinstance(first, BlockLinear) and first.n_blocks == 4
    assert first.conv.weight.shape == (512, 32, 1)                     # (out, in/4, kernel 1)
    assert mlp[3].weight.shape == (512, 512) and mlp[6].weight.shape == (1, 512)
    n_first = sum(p.numel() for p in first.parameters())
    assert n_first == 4 * (32 * 128 + 128)                            # a quarter of a full Linear's weights
    assert mlp(torch.randn(5, 128)).shape == (5, 1)


def test_block_linear_equals_a_full_linear_with_zeroed_off_diagonal_blocks():
    """Slice b of the output depends on slice b of the input only."""
    layer = BlockLinear(in_dim=8, out_dim=12, n_blocks=4)
    full = torch.nn.Linear(8, 12)
    with torch.no_grad():
        full.weight.zero_()
        for b in range(4):
            rows = slice(3 * b, 3 * (b + 1))
            full.weight[rows, 2 * b:2 * (b + 1)] = layer.conv.weight[rows, :, 0]
            full.bias[rows] = layer.conv.bias[rows]
    x = torch.randn(6, 8)
    assert torch.allclose(layer(x), full(x), atol=1e-6)


def test_block_mlp_rejects_widths_that_do_not_split():
    """The check lives in block_mlp: it sees the derived width, which the config validator never does."""
    with pytest.raises(ValueError, match="multiples of n_blocks"):
        block_mlp(in_dim=33, hidden_dim=64, dropout=0.0, n_blocks=4)
    with pytest.raises(ValueError, match="multiples of n_blocks"):
        block_mlp(in_dim=32, hidden_dim=1023, dropout=0.0, n_blocks=4)
    with pytest.raises(ValueError, match="n_blocks must be >= 1"):
        block_mlp(in_dim=32, hidden_dim=64, dropout=0.0, n_blocks=0)


def test_pair_head_blocks_key_builds_a_block_diagonal_first_layer(features):
    f_A, f_B = features
    head = build_pair_head({"kind": "concat_diff_hadamard", "dropout": 0.0, "blocks": 4}, _FEATURE_DIM)
    assert isinstance(head.net[0], BlockLinear) and head.net[0].n_blocks == 4
    score = _pair_score(head, f_A, f_B)
    assert score.shape == (_BATCH,)
    assert torch.allclose(score, -_pair_score(head, f_B, f_A), atol=1e-6)
    with pytest.raises(ValueError, match="multiples of n_blocks"):
        build_pair_head({"kind": "diff_mean_cos", "dropout": 0.0, "blocks": 4}, _FEATURE_DIM)   # 2D + 1 input


def test_validator_bounds_head_blocks():
    _validate_head({"dropout": 0.1, "blocks": 4})
    for bad in (0, True, 2.5):
        with pytest.raises(ValueError, match="head.blocks"):
            _validate_head({"dropout": 0.1, "blocks": bad})


def test_scalar_head_architecture():
    from src.single_model import ScalarHead
    head = ScalarHead({"dropout": 0.2}, in_dim=128)
    assert head.in_dim == 128
    assert head.net[0].weight.shape == (512, 128)
    assert head.net[3].weight.shape == (512, 512)
    assert head.net[6].weight.shape == (1, 512)
    x = torch.randn(4, 128)
    out = head(x)
    assert out.shape == (4,)

