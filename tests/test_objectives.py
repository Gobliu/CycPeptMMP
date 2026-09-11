"""Unit tests for src/objectives/."""

import math
import pytest
import torch
import torch.nn.functional as F

from src.objectives import (
    BaseObjective,
    SingleCensoredMseObjective,
    PairCensoredMseObjective,
    PairSignificanceBceObjective,
    build_objective,
    censored_mae,
    censored_mse,
    censored_residual,
    delta_bound_direction,
    pair_significance_loss,
    soft_significance_label,
)


# ===========================================================================
# 1. Censored MSE Math Tests
# ===========================================================================
def test_censored_residual_uncensored():
    pred = torch.tensor([0.2, -0.5, 0.7])
    target = torch.tensor([0.1, -0.4, 0.5])
    resid = censored_residual(pred, target, is_upper=None, is_lower=None)
    assert torch.allclose(resid, pred - target)


def test_censored_residual_upper_bound():
    # True <= target -> predicting below target is free (resid <= 0 -> 0)
    target = torch.tensor([-0.7])
    is_upper = torch.tensor([True])
    is_lower = torch.tensor([False])

    # Predicting below (-1.2) -> resid = -0.5 -> consistent with bound -> resid=0
    pred_below = torch.tensor([-1.2])
    resid_below = censored_residual(pred_below, target, is_upper, is_lower)
    assert resid_below.item() == 0.0

    # Predicting above (-0.3) -> resid = +0.4 -> penalized normally
    pred_above = torch.tensor([-0.3])
    resid_above = censored_residual(pred_above, target, is_upper, is_lower)
    assert pytest.approx(resid_above.item(), rel=1e-5) == 0.4


def test_censored_residual_lower_bound():
    # True >= target -> predicting above target is free (resid >= 0 -> 0)
    target = torch.tensor([0.7])
    is_upper = torch.tensor([False])
    is_lower = torch.tensor([True])

    # Predicting above (1.2) -> resid = +0.5 -> consistent -> resid=0
    pred_above = torch.tensor([1.2])
    resid_above = censored_residual(pred_above, target, is_upper, is_lower)
    assert resid_above.item() == 0.0

    # Predicting below (0.3) -> resid = -0.4 -> penalized
    pred_below = torch.tensor([0.3])
    resid_below = censored_residual(pred_below, target, is_upper, is_lower)
    assert pytest.approx(resid_below.item(), rel=1e-5) == -0.4


def test_leaky_censored_residual():
    target = torch.tensor([-0.7])
    is_upper = torch.tensor([True])
    is_lower = torch.tensor([False])
    pred_below = torch.tensor([-1.2])  # resid = -0.5

    alpha = 0.1
    resid_leaky = censored_residual(pred_below, target, is_upper, is_lower, alpha=alpha)
    assert pytest.approx(resid_leaky.item(), rel=1e-5) == alpha * (-0.5)


def test_censored_mse_and_mae_shapes():
    pred = torch.randn(10)
    target = torch.randn(10)
    mse = censored_mse(pred, target)
    mae = censored_mae(pred, target)
    assert mse.ndim == 0
    assert mae.ndim == 0
    assert mse.item() >= 0
    assert mae.item() >= 0

    with pytest.raises(ValueError, match="shape mismatch"):
        censored_mse(pred[:5], target)


# ===========================================================================
# 2. Delta Bound Direction Tests (Pair Mode)
# ===========================================================================
def test_delta_bound_direction():
    # Case 1: i at lower floor (-1.0), j interior (-0.3) -> UPPER bound
    pi = torch.tensor([-1.0])
    pj = torch.tensor([-0.3])
    up, lo = delta_bound_direction(pi, pj, assert_no_same_end_clamped=True)
    assert bool(up.item()) is True
    assert bool(lo.item()) is False

    # Case 2: j at lower floor (-1.0), i interior (-0.3) -> LOWER bound
    up, lo = delta_bound_direction(pj, pi, assert_no_same_end_clamped=True)
    assert bool(up.item()) is False
    assert bool(lo.item()) is True

    # Case 3: clipped at opposite ends -> direction certain, one-sided like a
    # single clipped endpoint (floor vs ceiling: Delta <= -2; ceiling vs floor: Delta >= +2)
    up, lo = delta_bound_direction(torch.tensor([-1.0]), torch.tensor([1.0]), assert_no_same_end_clamped=True)
    assert bool(up.item()) is True and bool(lo.item()) is False
    up, lo = delta_bound_direction(torch.tensor([1.0]), torch.tensor([-1.0]), assert_no_same_end_clamped=True)
    assert bool(up.item()) is False and bool(lo.item()) is True

    # Case 4: clipped at the same end -> no direction; raises, or neither mask when the guard is off
    for end in (-1.0, 1.0):
        pi_c, pj_c = torch.tensor([end]), torch.tensor([end])
        with pytest.raises(ValueError, match="same end"):
            delta_bound_direction(pi_c, pj_c, assert_no_same_end_clamped=True)
        up, lo = delta_bound_direction(pi_c, pj_c, assert_no_same_end_clamped=False)
        assert bool(up.item()) is False and bool(lo.item()) is False

# ===========================================================================
# 3. Significance BCE Math Tests
# ===========================================================================
def test_soft_significance_label():
    se_diff = 0.13
    eps = 0.02
    # delta = 0 -> t = Phi(0) = 0.5
    t0 = soft_significance_label(torch.tensor([0.0]), se_diff, eps)
    assert pytest.approx(t0.item(), rel=1e-4) == 0.5

    # Large positive delta -> t clamped to 1 - eps
    t_pos = soft_significance_label(torch.tensor([10.0]), se_diff, eps)
    assert pytest.approx(t_pos.item(), rel=1e-4) == 1.0 - eps

    # Large negative delta -> t clamped to eps
    t_neg = soft_significance_label(torch.tensor([-10.0]), se_diff, eps)
    assert pytest.approx(t_neg.item(), rel=1e-4) == eps


def test_pair_significance_loss_swap_symmetry():
    se_diff = 0.13
    eps = 0.02
    z = torch.tensor([1.5])
    delta = torch.tensor([0.2])
    is_upper = torch.tensor([False])
    is_lower = torch.tensor([False])

    loss_fwd = pair_significance_loss(z, delta, is_upper, is_lower, se_diff, eps)
    loss_rev = pair_significance_loss(-z, -delta, is_lower, is_upper, se_diff, eps)
    assert torch.allclose(loss_fwd, loss_rev)


# ===========================================================================
# 4. Objective Factory & Classes
# ===========================================================================
def test_build_objective():
    # Single mode
    cfg_single = {"loss": {"kind": "censored_mse", "censor_lo": -1.0, "censor_hi": 1.0, "alpha": 0.05}}
    obj_single = build_objective(cfg_single, mode="single")
    assert isinstance(obj_single, SingleCensoredMseObjective)
    assert obj_single.val_metric_key == "val/MAE"
    assert obj_single.alpha == 0.05

    # Pair mode - censored_mse
    cfg_pair_mse = {"loss": {"kind": "censored_mse", "alpha": 0.0}}
    obj_pair_mse = build_objective(cfg_pair_mse, mode="pair")
    assert isinstance(obj_pair_mse, PairCensoredMseObjective)
    assert obj_pair_mse.val_metric_key == "R2_val/MAE"

    # Pair mode - significance_bce
    cfg_pair_bce = {"loss": {"kind": "significance_bce", "se_diff": 0.13, "label_eps": 0.02}}
    obj_pair_bce = build_objective(cfg_pair_bce, mode="pair")
    assert isinstance(obj_pair_bce, PairSignificanceBceObjective)
    assert obj_pair_bce.val_metric_key == "R2_val/BCE"

    # Invalid mode / kind
    with pytest.raises(ValueError, match="does not support loss.kind"):
        build_objective({"loss": {"kind": "significance_bce"}}, mode="single")


def test_single_censored_mse_objective_loss():
    obj = SingleCensoredMseObjective({"censor_lo": -1.0, "censor_hi": 1.0, "alpha": 0.0})
    pred = torch.tensor([-1.5, 0.0, 1.2])
    y = torch.tensor([-1.0, 0.2, 1.0])
    loss = obj.training_loss(pred, y)
    metric = obj.train_metric(pred, y)
    # 1st point: pred -1.5, y -1.0 -> below floor -> resid 0
    # 2nd point: pred 0.0, y 0.2 -> resid -0.2 -> sq 0.04
    # 3rd point: pred 1.2, y 1.0 -> above ceiling -> resid 0
    # mean sq = 0.04 / 3
    assert pytest.approx(loss.item(), rel=1e-4) == 0.04 / 3.0
    assert pytest.approx(metric, rel=1e-4) == 0.2 / 3.0
