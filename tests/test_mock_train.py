"""Integration smoke test for unified training loop (Single and Pair modes)."""

import pathlib
import pytest
import torch
from torch import nn

from src.objectives import build_objective
from src.training.early_stopping import EarlyStopping
from src.training.epoch_loop import run_training
from src.training.lr_schedule import build_lr_schedule
from src.training.metrics_csv import MetricsCsvLogger


class DummyLoader:
    def __init__(self, is_pair=False):
        self.is_pair = is_pair
        if is_pair:
            self.edge_pools = {"R2_val": [], "R3_val": []}
        else:
            self.val_pids = []

    def set_train_mode(self):
        pass

    def set_eval_mode(self):
        pass

    def to_device(self, batch, device):
        return batch


class DummySingleSampler:
    def __init__(self, n_batches=3, batch_size=4):
        self.n_batches = n_batches
        self.batch_size = batch_size

    def __iter__(self):
        for _ in range(self.n_batches):
            batch = torch.randn(self.batch_size, 8)
            y = torch.randn(self.batch_size)
            yield batch, y

    def __len__(self):
        return self.n_batches


class DummyPairSampler:
    def __init__(self, n_batches=3, batch_size=4):
        self.n_batches = n_batches
        self.batch_size = batch_size

    def __iter__(self):
        for _ in range(self.n_batches):
            batch = torch.randn(2 * self.batch_size, 8)
            idx_A = torch.arange(0, self.batch_size)
            idx_B = torch.arange(self.batch_size, 2 * self.batch_size)
            delta_y = torch.randn(self.batch_size)
            pampa_i = torch.rand(self.batch_size) * 1.6 - 0.8
            pampa_j = torch.rand(self.batch_size) * 1.6 - 0.8
            yield batch, idx_A, idx_B, delta_y, pampa_i, pampa_j

    def __len__(self):
        return self.n_batches


class DummySingleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(8, 1)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DummyPairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(8, 1)

    def forward(self, batch, idx_A, idx_B):
        hA = self.net(batch[idx_A]).squeeze(-1)
        hB = self.net(batch[idx_B]).squeeze(-1)
        return hA - hB


def test_unified_training_single_mode(tmp_path: pathlib.Path):
    device = torch.device("cpu")
    model = DummySingleModel()
    sampler = DummySingleSampler(n_batches=2, batch_size=4)
    loader = DummyLoader(is_pair=False)
    objective = build_objective({"loss": {"kind": "censored_mse", "censor_lo": -1.0, "censor_hi": 1.0}}, mode="single")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = build_lr_schedule(optimizer, {"max_lr": 1e-3, "max_epochs": 3, "warmup_epochs": 0, "final_lr": 1e-4})
    csv_log = MetricsCsvLogger(tmp_path / "train_log.csv")
    stopper = EarlyStopping(patience=2, ckpt_path=tmp_path / "best_epoch_ckpt.pth", metric_key="val/MAE")

    best = run_training(
        model=model,
        sampler=sampler,
        loader=loader,
        objective=objective,
        optimizer=optimizer,
        scheduler=scheduler,
        csv_log=csv_log,
        stopper=stopper,
        device=device,
        max_epochs=2,
        eval_pools={"val": []},
    )

    assert (tmp_path / "train_log.csv").exists()


def test_unified_training_pair_mode(tmp_path: pathlib.Path):
    device = torch.device("cpu")
    model = DummyPairModel()
    sampler = DummyPairSampler(n_batches=2, batch_size=4)
    loader = DummyLoader(is_pair=True)
    objective = build_objective({"loss": {"kind": "censored_mse"}}, mode="pair")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = build_lr_schedule(optimizer, {"max_lr": 1e-3, "max_epochs": 3, "warmup_epochs": 0, "final_lr": 1e-4})
    csv_log = MetricsCsvLogger(tmp_path / "train_log.csv")
    stopper = EarlyStopping(patience=2, ckpt_path=tmp_path / "best_epoch_ckpt.pth", metric_key="R2_val/MAE")

    best = run_training(
        model=model,
        sampler=sampler,
        loader=loader,
        objective=objective,
        optimizer=optimizer,
        scheduler=scheduler,
        csv_log=csv_log,
        stopper=stopper,
        device=device,
        max_epochs=2,
        eval_pools={"R2_val": [], "R3_val": []},
    )

    assert (tmp_path / "train_log.csv").exists()
