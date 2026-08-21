"""Tests for the composable training blocks in src/training/ and the pair objective.

These are the pieces `scripts/main_train_pair.py` used to inline. Each is
checked on its own so a change to one cannot silently alter a training run.
"""

import csv

import pytest
import torch
from torch import nn

from src.objectives import (
    PairCensoredMseObjective,
    PairSignificanceBceObjective,
    build_objective,
)
from src.training.early_stopping import EarlyStopping
from src.training.lr_schedule import build_lr_schedule
from src.training.metrics_csv import MetricsCsvLogger

_LOSS_CFG = {"kind": "censored_mse", "censor_lo": -1.0, "censor_hi": 1.0,
             "se_diff": 0.13, "label_eps": 0.02}


def _optimizer(lr):
    return torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=lr)


def _lr_trace(optimizer, scheduler, epochs):
    """LR seen at each epoch, stepping optimizer before scheduler (torch's order)."""
    lrs = []
    for _ in range(epochs):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return lrs


# ---------------------------------------------------------------------------
# Objective registry — the only place loss.kind is read
# ---------------------------------------------------------------------------
def test_build_pair_objective_dispatches_on_kind():
    cfg = {"loss": dict(_LOSS_CFG)}
    assert isinstance(build_objective(cfg, mode="pair"), PairCensoredMseObjective)
    cfg["loss"]["kind"] = "significance_bce"
    assert isinstance(build_objective(cfg, mode="pair"), PairSignificanceBceObjective)


def test_build_pair_objective_rejects_unknown_kind():
    with pytest.raises(ValueError, match="does not support loss.kind"):
        build_objective({"loss": {**_LOSS_CFG, "kind": "invalid_kind"}}, mode="pair")


def test_objectives_declare_their_early_stop_metric():
    """main binds EarlyStopping to this key, so it must exist per objective."""
    assert PairCensoredMseObjective(_LOSS_CFG).val_metric_key == "R2_val/MAE"
    assert PairSignificanceBceObjective(_LOSS_CFG).val_metric_key == "R2_val/BCE"


def test_censored_mse_allows_both_graph_flavours_but_clip_needs_the_filter():
    obj = PairCensoredMseObjective(_LOSS_CFG)
    noclip = {"sources": {"kelly": {"graph_pkl": "a/kelly_noclip_pair_graph.pkl"}},
              "clamp_min_absdiff": None}
    obj.assert_sources_valid(noclip)          # nothing censored -> plain MSE

    clip = {"sources": {"kelly": {"graph_pkl": "a/kelly_pair_graph.pkl"}},
            "clamp_min_absdiff": None}
    with pytest.raises(ValueError, match="clamp_min_absdiff"):
        obj.assert_sources_valid(clip)
    obj.assert_sources_valid({**clip, "clamp_min_absdiff": 0.21})


def test_significance_rejects_noclip_graphs():
    obj = PairSignificanceBceObjective(_LOSS_CFG)
    with pytest.raises(ValueError, match="CLIP pair graphs"):
        obj.assert_sources_valid(
            {"sources": {"kelly": {"graph_pkl": "a/kelly_noclip_pair_graph.pkl"}},
             "clamp_min_absdiff": 0.21}
        )


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------
def test_early_stopping_checkpoints_only_on_improvement(tmp_path):
    ckpt = tmp_path / "best.pth"
    stopper = EarlyStopping(patience=2, ckpt_path=ckpt, metric_key="R2_val/MAE")
    model, opt = nn.Linear(2, 1), _optimizer(0.1)

    assert stopper.update({"R2_val/MAE": 0.5}, model, opt, 0) is True
    assert ckpt.exists()
    mtime = ckpt.stat().st_mtime_ns

    assert stopper.update({"R2_val/MAE": 0.7}, model, opt, 1) is False
    assert ckpt.stat().st_mtime_ns == mtime      # worse epoch must not overwrite
    assert stopper.best_value == 0.5 and stopper.best_epoch == 0


def test_early_stopping_fires_after_patience(tmp_path):
    stopper = EarlyStopping(patience=2, ckpt_path=tmp_path / "b.pth",
                            metric_key="R2_val/MAE")
    model, opt = nn.Linear(2, 1), _optimizer(0.1)
    stopper.update({"R2_val/MAE": 0.5}, model, opt, 0)
    assert not stopper.should_stop
    stopper.update({"R2_val/MAE": 0.6}, model, opt, 1)
    assert not stopper.should_stop
    stopper.update({"R2_val/MAE": 0.6}, model, opt, 2)
    assert stopper.should_stop


def test_early_stopping_fails_loudly_on_a_missing_metric(tmp_path):
    """A typo'd metric key must not read as 'never improved'."""
    stopper = EarlyStopping(patience=1, ckpt_path=tmp_path / "b.pth",
                            metric_key="R2_val/BCE")
    with pytest.raises(KeyError, match="R2_val/BCE"):
        stopper.update({"R2_val/MAE": 0.5}, nn.Linear(2, 1), _optimizer(0.1), 0)


# ---------------------------------------------------------------------------
# Metrics CSV
# ---------------------------------------------------------------------------
def test_metrics_csv_fixes_columns_from_the_first_row(tmp_path):
    path = tmp_path / "log.csv"
    log = MetricsCsvLogger(path)
    log.write({"train/loss": 1.0, "R2_val/MAE": 0.5}, 0)
    log.write({"train/loss": 0.9, "R2_val/MAE": 0.4, "surprise": 7.0}, 1)

    rows = list(csv.DictReader(path.open()))
    assert list(rows[0]) == ["epoch", "R2_val/MAE", "train/loss"]
    assert rows[1]["epoch"] == "1" and rows[1]["train/loss"] == "0.9"
    assert "surprise" not in rows[1]          # late key dropped, not misaligned


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------
def test_lr_schedule_warms_up_then_decays():
    opt = _optimizer(1e-3)
    sched = build_lr_schedule(opt, {"max_lr": 1e-3, "init_lr": 1e-4,
                                    "final_lr": 1e-4, "warmup_epochs": 2,
                                    "max_epochs": 10})
    lrs = _lr_trace(opt, sched, 10)
    assert lrs[0] == pytest.approx(1e-4)      # starts at init_lr
    assert lrs[2] == pytest.approx(1e-3)      # peaks at max_lr after warmup
    assert lrs[-1] < lrs[2]                   # then decays
    assert lrs[-1] >= 1e-4 - 1e-9             # never below final_lr


def test_lr_schedule_holds_final_lr_past_the_cosine_horizon():
    """lr_cosine_epochs < max_epochs must flatten, not stretch or revive."""
    opt = _optimizer(1e-3)
    sched = build_lr_schedule(opt, {"max_lr": 1e-3, "final_lr": 1e-4,
                                    "warmup_epochs": 0, "max_epochs": 8,
                                    "lr_cosine_epochs": 4})
    lrs = _lr_trace(opt, sched, 8)
    assert lrs[4] == pytest.approx(1e-4, rel=1e-6)
    assert lrs[5:] == pytest.approx([1e-4] * 3, rel=1e-6)


def test_lr_schedule_rejects_a_horizon_past_the_cap():
    with pytest.raises(ValueError, match="lr_cosine_epochs"):
        build_lr_schedule(_optimizer(1e-3),
                          {"max_lr": 1e-3, "max_epochs": 5, "lr_cosine_epochs": 10})
