"""Unit tests for src/loss/."""

import math
import pytest
import torch
import torch.nn.functional as F

from src.loss import (
    BaseObjective,
    SingleCensoredMseObjective,
    PairCensoredMseObjective,
    build_objective,
    build_pair_objective,
    censored_mae,
    censored_mse,
    censored_residual,
    delta_bound_direction,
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

    # A kind no registry knows
    with pytest.raises(ValueError, match="does not support loss.kind"):
        build_objective({"loss": {"kind": "significance_bce"}}, mode="pair")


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


def test_build_objective_validation():
    # Missing loss block
    with pytest.raises(KeyError, match="Config must contain 'loss.kind'"):
        build_objective({})
    # Missing kind inside loss
    with pytest.raises(KeyError, match="Config must contain 'loss.kind'"):
        build_objective({"loss": {}})
    # Invalid mode
    with pytest.raises(ValueError, match="mode must be 'single' or 'pair'"):
        build_objective({"loss": {"kind": "censored_mse"}}, mode="invalid_mode")
    # build_pair_objective helper
    obj = build_pair_objective({"loss": {"kind": "censored_mse"}})
    assert isinstance(obj, PairCensoredMseObjective)


def test_pair_censored_mse_objective():
    obj = PairCensoredMseObjective({"alpha": 0.0})
    pred = torch.tensor([-1.5, 0.5])
    delta_y = torch.tensor([-1.0, 0.2])
    pampa_i = torch.tensor([-1.0, 0.5])
    pampa_j = torch.tensor([0.0, 0.3])

    # Via pampa_i, pampa_j kwargs
    loss = obj.training_loss(pred, delta_y, pampa_i=pampa_i, pampa_j=pampa_j)
    metric = obj.train_metric(pred, delta_y, pampa_i=pampa_i, pampa_j=pampa_j)
    assert loss.ndim == 0
    assert isinstance(metric, float)

    # Missing masks AND pampa endpoints raises ValueError
    with pytest.raises(ValueError, match="Either .* must be provided"):
        obj.training_loss(pred, delta_y)

    # assert_sources_valid
    with pytest.raises(ValueError, match="requires a non-null data.clamp_min_absdiff"):
        obj.assert_sources_valid({"clamp_min_absdiff": None})
    obj.assert_sources_valid({"clamp_min_absdiff": 0.21})


def test_single_censored_mse_evaluate():
    obj = SingleCensoredMseObjective({"censor_lo": -1.0, "censor_hi": 1.0, "alpha": 0.0})
    device = torch.device("cpu")

    # Empty pids
    empty_res = obj.evaluate(None, [], None, device, regime_name="val")
    assert empty_res["val/n"] == 0
    assert math.isnan(empty_res["val/MAE"])

    # Non-empty evaluation with mock loader & model
    class MockModel(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([0.0, 1.5])

    class MockLoader:
        def iter_peptide_batches(self, pids, batch_size):
            yield torch.zeros(2, 4), torch.tensor([0.2, 1.0])
        def to_device(self, batch, device):
            return batch

    res = obj.evaluate(MockModel(), [1, 2], MockLoader(), device, regime_name="test")
    assert res["test/n"] == 2
    # point 1: pred 0.0, y 0.2 -> resid -0.2
    # point 2: pred 1.5, y 1.0 (clamped hi) -> resid 0.0
    assert pytest.approx(res["test/MAE"], rel=1e-4) == 0.1


def test_pair_censored_mse_evaluate(monkeypatch):
    import pandas as pd
    obj = PairCensoredMseObjective({"alpha": 0.0})
    device = torch.device("cpu")

    # Empty edges
    empty_res = obj.evaluate(None, pd.DataFrame(), None, device, regime_name="R2_val")
    assert empty_res["R2_val/n"] == 0
    assert math.isnan(empty_res["R2_val/MAE"])

    # Non-empty evaluation with mock
    class MockPairModel(torch.nn.Module):
        def forward(self, batch, idx_A, idx_B):
            return torch.tensor([0.5])

    class MockLoader:
        def to_device(self, batch, device):
            return batch

    import sys
    monkeypatch.setattr(
        sys.modules["src.loss.censored"],
        "collate_edges",
        lambda loader, rows: (None, torch.tensor([0]), torch.tensor([1])),
    )

    df = pd.DataFrame([{"pampa_diff": 0.5, "pampa_i": 0.2, "pampa_j": -0.3}])
    res = obj.evaluate(MockPairModel(), df, MockLoader(), device, regime_name="R2_val", batch_size=2)
    assert res["R2_val/n"] == 1
    assert pytest.approx(res["R2_val/MAE"], rel=1e-5) == 0.0



# ===========================================================================
# 5. Guards added by the loss audit
# ===========================================================================
def test_single_objective_rejects_a_pool_with_nothing_censored():
    """censored_mse on an all-interior pool is plain MSE; say so instead of running it."""
    obj = SingleCensoredMseObjective({"censor_lo": -1.0, "censor_hi": 1.0})
    with pytest.raises(ValueError, match="no target reaches a censoring bound"):
        obj.assert_targets_censored(torch.tensor([-0.5, 0.0, 0.9]))


def test_single_objective_accepts_a_pool_that_reaches_a_bound():
    obj = SingleCensoredMseObjective({"censor_lo": -1.0, "censor_hi": 1.0})
    obj.assert_targets_censored(torch.tensor([-1.0, 0.0, 0.9]))  # must not raise


def test_pair_objective_takes_its_clamp_from_config():
    """Pair reads the same YAML bounds as Single, not a module constant."""
    assert PairCensoredMseObjective({"censor_lo": -0.8, "censor_hi": 0.8}).clamp_val == 0.8
    assert PairCensoredMseObjective({}).clamp_val == 1.0


def test_pair_objective_rejects_asymmetric_bounds():
    """delta_bound_direction tests |y| against one value, so asymmetry cannot be honoured."""
    with pytest.raises(ValueError, match="symmetric bounds"):
        PairCensoredMseObjective({"censor_lo": -0.5, "censor_hi": 1.0})


def test_leaky_alpha_is_no_longer_a_silent_synonym_for_alpha():
    from src.config_validation import _validate_loss
    # the objective no longer falls back to it ...
    assert SingleCensoredMseObjective({"leaky_alpha": 0.5}).alpha == 0.0
    # ... and the validator rejects it rather than ignoring it
    with pytest.raises(ValueError, match="leaky_alpha was removed"):
        _validate_loss({"kind": "censored_mse", "leaky_alpha": 0.5})


def test_uncensored_metrics_report_the_plain_error_only():
    """The censored MAE scores a bound-compliant prediction 0; this excludes those."""
    from src.loss.censored import _uncensored_metrics
    resid = torch.tensor([0.0, 2.0, -4.0])
    censored = torch.tensor([True, False, False])
    out = _uncensored_metrics(resid, censored, "val")
    assert out["val/uncensored_n"] == 2
    assert out["val/uncensored_MAE"] == pytest.approx(3.0)


def test_uncensored_metrics_are_nan_when_every_sample_is_censored():
    from src.loss.censored import _uncensored_metrics
    out = _uncensored_metrics(torch.zeros(2), torch.tensor([True, True]), "val")
    assert out["val/uncensored_n"] == 0
    assert math.isnan(out["val/uncensored_MAE"])


def test_eval_batch_size_is_validated_when_present():
    from src.config_validation import _validate_training
    base = {"seed": 0, "batch_size": 8, "warmup_epochs": 1, "init_lr": 1e-5,
            "max_lr": 1e-3, "final_lr": 1e-6, "lr_cosine_epochs": 2, "max_epochs": 2, "patience": 1}
    _validate_training(base)                              # absent is fine
    _validate_training({**base, "eval_batch_size": 32})   # positive is fine
    with pytest.raises(ValueError, match="eval_batch_size must be > 0"):
        _validate_training({**base, "eval_batch_size": 0})


def test_lr_cosine_epochs_is_required():
    """No fallback to max_epochs: a config without the key must fail validation."""
    from src.config_validation import _validate_training
    base = {"seed": 0, "batch_size": 8, "warmup_epochs": 1, "init_lr": 1e-5,
            "max_lr": 1e-3, "final_lr": 1e-6, "lr_cosine_epochs": 2, "max_epochs": 2, "patience": 1}
    _validate_training(base)
    missing = {k: v for k, v in base.items() if k != "lr_cosine_epochs"}
    with pytest.raises((KeyError, ValueError), match="lr_cosine_epochs"):
        _validate_training(missing)
    with pytest.raises(ValueError, match="lr_cosine_epochs must be in 1..max_epochs"):
        _validate_training({**base, "lr_cosine_epochs": 3})


def test_learning_rates_are_bounded_by_max_lr():
    """init_lr and final_lr may be 0 but not above the peak; the peak must be positive."""
    from src.config_validation import _validate_training
    base = {"seed": 0, "batch_size": 8, "warmup_epochs": 1, "init_lr": 1e-5,
            "max_lr": 1e-3, "final_lr": 1e-6, "lr_cosine_epochs": 2, "max_epochs": 2, "patience": 1}
    _validate_training({**base, "init_lr": 0, "final_lr": 0})       # zero floors are fine
    _validate_training({**base, "init_lr": 1e-3, "final_lr": 1e-3})  # equal to the peak is fine
    with pytest.raises(ValueError, match="max_lr must be > 0"):
        _validate_training({**base, "max_lr": 0})
    with pytest.raises(ValueError, match="init_lr must be in 0..max_lr"):
        _validate_training({**base, "init_lr": 2e-3})
    with pytest.raises(ValueError, match="final_lr must be in 0..max_lr"):
        _validate_training({**base, "final_lr": -1e-6})


# ===========================================================================
# 6. Second-pass audit fixes
# ===========================================================================
def test_empty_pool_emits_the_same_keys_as_a_populated_one():
    """MetricsCsvLogger locks the header on epoch 0 and drops unknown keys after."""
    from src.loss.censored import _empty_metrics, _uncensored_metrics
    populated = {"val/n", "val/MAE", "val/RMSE"} | set(
        _uncensored_metrics(torch.zeros(1), torch.tensor([False]), "val")
    )
    assert set(_empty_metrics("val")) == populated


def test_pair_objective_rejects_a_positive_lower_bound():
    """abs(censor_lo) == censor_hi accepted censor_lo=+1.0; censor_lo == -censor_hi does not."""
    with pytest.raises(ValueError, match="symmetric bounds"):
        PairCensoredMseObjective({"censor_lo": 1.0, "censor_hi": 1.0})


def test_negative_alpha_is_rejected_at_construction():
    """validate_config only guards the YAML path; direct construction is guarded here."""
    for cls in (SingleCensoredMseObjective, PairCensoredMseObjective):
        with pytest.raises(ValueError, match="alpha must be >= 0"):
            cls({"alpha": -0.1})


def test_assert_edges_valid_rejects_a_same_end_pool():
    import pandas as pd
    obj = PairCensoredMseObjective({})
    with pytest.raises(ValueError, match="same end"):
        obj.assert_edges_valid(pd.DataFrame({"pampa_i": [-1.0], "pampa_j": [-1.0]}), "R1")


def test_assert_edges_valid_accepts_opposite_ends_and_empty_pools():
    import pandas as pd
    obj = PairCensoredMseObjective({})
    obj.assert_edges_valid(pd.DataFrame({"pampa_i": [1.0], "pampa_j": [-1.0]}), "R1")
    obj.assert_edges_valid(pd.DataFrame({"pampa_i": [], "pampa_j": []}), "R1")


def test_training_loss_does_not_re_check_same_end_edges():
    """The guard moved to assert_edges_valid; repeating it per batch syncs CUDA->CPU."""
    obj = PairCensoredMseObjective({})
    pred = torch.tensor([0.0])
    delta = torch.tensor([0.0])
    same_end_i, same_end_j = torch.tensor([-1.0]), torch.tensor([-1.0])
    obj.training_loss(pred, delta, pampa_i=same_end_i, pampa_j=same_end_j)  # must not raise
