"""Tests for the composable training blocks in src/training/ and the pair objective.

These are the pieces `scripts/main_train_pair.py` used to inline. Each is
checked on its own so a change to one cannot silently alter a training run.
"""

import csv
import pathlib

import pytest
import torch
from torch import nn

from src.loss import (
    PairCensoredMseObjective,
    build_objective,
)
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.early_stopping import EarlyStopping
from src.training.lr_schedule import build_lr_schedule
from src.training.metrics_csv import MetricsCsvLogger
from src.training.run_dir import create_run_dir

_LOSS_CFG = {"kind": "censored_mse", "censor_lo": -1.0, "censor_hi": 1.0}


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


def test_build_pair_objective_rejects_unknown_kind():
    with pytest.raises(ValueError, match="does not support loss.kind"):
        build_objective({"loss": {**_LOSS_CFG, "kind": "invalid_kind"}}, mode="pair")


def test_objectives_declare_their_early_stop_metric():
    """main binds EarlyStopping to this key, so it must exist per objective."""
    assert PairCensoredMseObjective(_LOSS_CFG).val_metric_key == "R2_val/MAE"


def test_pair_objectives_require_the_clipped_edge_filter():
    """The pair graphs keep clipped peptides, so every pair objective needs clamp_min_absdiff."""
    sources = {"sources": {"kelly": {"graph_pkl": "a/kelly_pair_graph.pkl"}}}
    for objective in (PairCensoredMseObjective(_LOSS_CFG),):
        with pytest.raises(ValueError, match="clamp_min_absdiff"):
            objective.assert_sources_valid({**sources, "clamp_min_absdiff": None})
        objective.assert_sources_valid({**sources, "clamp_min_absdiff": 0.21})


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------
def test_early_stopping_checkpoints_only_on_improvement(tmp_path):
    ckpt = tmp_path / "best.pth"
    stopper = EarlyStopping(patience=2, ckpt_path=ckpt, metric_key="R2_val/MAE", lr_cosine_epochs=0)
    model, opt = nn.Linear(2, 1), _optimizer(0.1)

    assert stopper.update({"R2_val/MAE": 0.5}, model, opt, 0) is True
    assert ckpt.exists()
    mtime = ckpt.stat().st_mtime_ns

    assert stopper.update({"R2_val/MAE": 0.7}, model, opt, 1) is False
    assert ckpt.stat().st_mtime_ns == mtime      # worse epoch must not overwrite
    assert stopper.best_value == 0.5 and stopper.best_epoch == 0


def test_early_stopping_fires_after_patience(tmp_path):
    stopper = EarlyStopping(patience=2, ckpt_path=tmp_path / "b.pth",
                            metric_key="R2_val/MAE", lr_cosine_epochs=0)
    model, opt = nn.Linear(2, 1), _optimizer(0.1)
    stopper.update({"R2_val/MAE": 0.5}, model, opt, 0)
    assert not stopper.should_stop
    stopper.update({"R2_val/MAE": 0.6}, model, opt, 1)
    assert not stopper.should_stop
    stopper.update({"R2_val/MAE": 0.6}, model, opt, 2)
    assert stopper.should_stop


def test_early_stopping_patience_waits_for_the_lr_floor(tmp_path):
    """Before epoch lr_cosine_epochs the counter stays at 0, however long the run has gone without improving."""
    stopper = EarlyStopping(patience=2, ckpt_path=tmp_path / "b.pth",
                            metric_key="R2_val/MAE", lr_cosine_epochs=5)
    model, opt = nn.Linear(2, 1), _optimizer(0.1)
    stopper.update({"R2_val/MAE": 0.5}, model, opt, 0)          # lucky early epoch
    for epoch in range(1, 5):                                     # four flat epochs before the floor
        stopper.update({"R2_val/MAE": 0.6}, model, opt, epoch)
        assert not stopper.should_stop
    stopper.update({"R2_val/MAE": 0.6}, model, opt, 5)          # first epoch at the floor counts
    assert not stopper.should_stop
    stopper.update({"R2_val/MAE": 0.6}, model, opt, 6)
    assert stopper.should_stop                                    # shortest run: floor + patience = 7 epochs
    assert stopper.best_epoch == 0 and stopper.best_value == 0.5  # the early checkpoint is still the best


def test_early_stopping_improvement_after_the_floor_restarts_patience(tmp_path):
    stopper = EarlyStopping(patience=2, ckpt_path=tmp_path / "b.pth",
                            metric_key="R2_val/MAE", lr_cosine_epochs=3)
    model, opt = nn.Linear(2, 1), _optimizer(0.1)
    for epoch, value in enumerate([0.5, 0.6, 0.6, 0.6, 0.4, 0.45]):
        stopper.update({"R2_val/MAE": value}, model, opt, epoch)
    assert stopper.best_epoch == 4 and not stopper.should_stop   # one flat epoch since the improvement
    stopper.update({"R2_val/MAE": 0.45}, model, opt, 6)
    assert stopper.should_stop


def test_early_stopping_rejects_a_negative_floor(tmp_path):
    with pytest.raises(ValueError, match="lr_cosine_epochs must be >= 0"):
        EarlyStopping(patience=2, ckpt_path=tmp_path / "b.pth", metric_key="R2_val/MAE", lr_cosine_epochs=-1)


def test_early_stopping_fails_loudly_on_a_missing_metric(tmp_path):
    """A typo'd metric key must not read as 'never improved'."""
    stopper = EarlyStopping(patience=1, ckpt_path=tmp_path / "b.pth",
                            metric_key="R2_val/BCE", lr_cosine_epochs=0)
    with pytest.raises(KeyError, match="R2_val/BCE"):
        stopper.update({"R2_val/MAE": 0.5}, nn.Linear(2, 1), _optimizer(0.1), 0)


def test_early_stopping_rejects_a_non_finite_metric(tmp_path):
    """NaN compares false to every best, so unchecked it reads as 'no improvement'."""
    stopper = EarlyStopping(patience=1, ckpt_path=tmp_path / "b.pth",
                            metric_key="R2_val/MAE", lr_cosine_epochs=0)
    with pytest.raises(FloatingPointError, match="R2_val/MAE is nan"):
        stopper.update({"R2_val/MAE": float("nan")}, nn.Linear(2, 1), _optimizer(0.1), 0)
    assert not (tmp_path / "b.pth").exists()


# ---------------------------------------------------------------------------
# Checkpoint: one writer, one reader, plus the legacy shape
# ---------------------------------------------------------------------------
def test_checkpoint_round_trip_and_legacy_key(tmp_path):
    model, opt = nn.Linear(2, 1), _optimizer(0.1)
    with torch.no_grad():
        model.weight.fill_(0.25)
    save_checkpoint(tmp_path / "c.pth", model, opt, 7, {"R2_val/MAE": 0.3})

    state = load_checkpoint(tmp_path / "c.pth", device="cpu")
    assert state["epoch"] == 7 and state["metrics"] == {"R2_val/MAE": 0.3}
    assert torch.equal(state["model_state_dict"]["weight"], model.state_dict()["weight"])
    assert state["optimizer_state_dict"] is not None

    torch.save({"model": model.state_dict(), "epoch": 3, "val_mae": 0.1}, tmp_path / "old.pth")
    legacy = load_checkpoint(tmp_path / "old.pth", device="cpu")
    assert torch.equal(legacy["model_state_dict"]["weight"], model.state_dict()["weight"])


def test_save_checkpoint_replaces_the_file_atomically(tmp_path, monkeypatch):
    """A write that dies halfway must leave the previous checkpoint readable."""
    path = tmp_path / "best.pth"
    model, opt = nn.Linear(2, 1), _optimizer(0.1)
    save_checkpoint(path, model, opt, 1, {"R2_val/MAE": 0.5})
    assert not path.with_name("best.pth.tmp").exists()

    def half_written_save(payload, target):
        pathlib.Path(target).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", half_written_save)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(path, model, opt, 2, {"R2_val/MAE": 0.4})
    assert load_checkpoint(path, device="cpu")["epoch"] == 1


def test_early_stopping_writes_what_load_checkpoint_reads(tmp_path):
    """EarlyStopping must go through save_checkpoint, so writer and reader cannot drift."""
    ckpt = tmp_path / "best.pth"
    stopper = EarlyStopping(patience=2, ckpt_path=ckpt, metric_key="R2_val/MAE", lr_cosine_epochs=0)
    stopper.update({"R2_val/MAE": 0.5, "epoch": 4}, nn.Linear(2, 1), _optimizer(0.1), 4)

    state = load_checkpoint(ckpt, device="cpu")
    assert {"model_state_dict", "optimizer_state_dict", "epoch", "metrics"} <= set(state)
    assert state["epoch"] == 4 and state["metrics"]["R2_val/MAE"] == 0.5


# ---------------------------------------------------------------------------
# Run directory
# ---------------------------------------------------------------------------
def _run_dir_cfg(experiments_dir, training_extra):
    return {"paths": {"experiments_dir": experiments_dir}, "training": {"seed": 0, **training_extra}}


def test_create_run_dir_honours_version_zero(tmp_path):
    run_dir = create_run_dir(_run_dir_cfg("exp", {"version": 0}), tmp_path)
    assert run_dir == tmp_path / "exp" / "run_0"
    assert (run_dir / "config.yaml").exists()


def test_create_run_dir_auto_versions_and_refuses_to_clobber(tmp_path):
    first = create_run_dir(_run_dir_cfg("exp", {}), tmp_path)
    assert first.name == "run_0"
    (first / "best_epoch_ckpt.pth").write_bytes(b"x")

    second = create_run_dir(_run_dir_cfg("exp", {}), tmp_path)
    assert second.name == "run_1"                     # next free index

    with pytest.raises(FileExistsError, match="already contains checkpoints"):
        create_run_dir(_run_dir_cfg("exp", {"version": 0}), tmp_path)


# ---------------------------------------------------------------------------
# Metrics CSV
# ---------------------------------------------------------------------------
def test_metrics_csv_fixes_columns_from_the_first_row(tmp_path):
    path = tmp_path / "log.csv"
    log = MetricsCsvLogger(path)
    log.write({"train/loss": 1.0, "R2_val/MAE": 0.5}, 0)
    log.write({"train/loss": 0.9, "R2_val/MAE": 0.4}, 1)

    rows = list(csv.DictReader(path.open()))
    assert list(rows[0]) == ["epoch", "R2_val/MAE", "train/loss"]
    assert rows[1]["epoch"] == "1" and rows[1]["train/loss"] == "0.9"


def test_metrics_csv_rejects_a_changed_metric_schema(tmp_path):
    """A key appearing or vanishing mid-run is an error, not a silently dropped column."""
    log = MetricsCsvLogger(tmp_path / "log.csv")
    log.write({"train/loss": 1.0, "R2_val/MAE": 0.5}, 0)
    with pytest.raises(ValueError, match="new keys \\['surprise'\\]"):
        log.write({"train/loss": 0.9, "R2_val/MAE": 0.4, "surprise": 7.0}, 1)
    with pytest.raises(ValueError, match="missing keys \\['R2_val/MAE'\\]"):
        log.write({"train/loss": 0.9}, 1)


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------
def test_lr_schedule_warms_up_then_decays():
    opt = _optimizer(1e-3)
    sched = build_lr_schedule(opt, {"max_lr": 1e-3, "init_lr": 1e-4,
                                    "final_lr": 1e-4, "warmup_epochs": 2,
                                    "max_epochs": 10, "lr_cosine_epochs": 10})
    lrs = _lr_trace(opt, sched, 10)
    assert lrs[0] == pytest.approx(1e-4)      # starts at init_lr
    assert lrs[2] == pytest.approx(1e-3)      # peaks at max_lr after warmup
    assert lrs[-1] < lrs[2]                   # then decays
    assert lrs[-1] >= 1e-4 - 1e-9             # never below final_lr


def test_lr_schedule_holds_final_lr_past_the_cosine_horizon():
    """lr_cosine_epochs < max_epochs must flatten, not stretch or revive."""
    opt = _optimizer(1e-3)
    sched = build_lr_schedule(opt, {"max_lr": 1e-3, "init_lr": 1e-3, "final_lr": 1e-4,
                                    "warmup_epochs": 0, "max_epochs": 8,
                                    "lr_cosine_epochs": 4})
    lrs = _lr_trace(opt, sched, 8)
    assert lrs[4] == pytest.approx(1e-4, rel=1e-6)
    assert lrs[5:] == pytest.approx([1e-4] * 3, rel=1e-6)


def test_lr_schedule_rejects_a_horizon_past_the_cap():
    with pytest.raises(ValueError, match="lr_cosine_epochs"):
        build_lr_schedule(_optimizer(1e-3),
                          {"max_lr": 1e-3, "init_lr": 1e-4, "final_lr": 1e-4,
                           "warmup_epochs": 0, "max_epochs": 5, "lr_cosine_epochs": 10})


def test_lr_schedule_has_no_fallback_for_a_missing_cosine_horizon():
    """lr_cosine_epochs used to default to max_epochs; a forgotten key must now raise."""
    with pytest.raises(KeyError, match="lr_cosine_epochs"):
        build_lr_schedule(_optimizer(1e-3),
                          {"max_lr": 1e-3, "init_lr": 1e-4, "final_lr": 1e-4,
                           "warmup_epochs": 0, "max_epochs": 5})


def test_lr_schedule_rejects_a_warmup_that_leaves_no_cosine():
    """warmup_epochs >= the cosine horizon used to build a silent one-epoch cosine."""
    with pytest.raises(ValueError, match="cosine phase needs at least one epoch"):
        build_lr_schedule(_optimizer(1e-3),
                          {"max_lr": 1e-3, "init_lr": 1e-4, "final_lr": 1e-4,
                           "warmup_epochs": 2, "max_epochs": 2, "lr_cosine_epochs": 2})
