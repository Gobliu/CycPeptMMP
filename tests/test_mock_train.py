"""Integration smoke test for the unified training loop (Single and Pair modes).

A dummy loader stands in for the real ones: a peptide is an 8-d random vector
keyed by pid, and the loader exposes the batch API the objectives call
(``iter_peptide_batches`` for Single, ``collate`` behind ``collate_edges`` for
Pair). The eval pools are small but not empty, so ``evaluate`` runs for real
and the tracked metric is a finite number the stopper can select on.
"""

import csv
import logging
import math
import pathlib

import pandas as pd
import pytest
import torch
from torch import nn

from src.loss import build_objective
from src.training.checkpoint import load_checkpoint
from src.training.early_stopping import EarlyStopping
from src.training.epoch_loop import run_training, train_one_epoch
from src.training.lr_schedule import build_lr_schedule
from src.training.metrics_csv import MetricsCsvLogger

_FEATURE_DIM = 8
_N_PEPTIDES = 12
_SINGLE_LOSS_CFG = {"loss": {"kind": "censored_mse", "censor_lo": -1.0, "censor_hi": 1.0}}
_PAIR_LOSS_CFG = {"loss": {"kind": "censored_mse"}}
_SCHEDULE_CFG = {"max_lr": 1e-3, "init_lr": 1e-3, "final_lr": 1e-4, "warmup_epochs": 0,
                 "max_epochs": 3, "lr_cosine_epochs": 3}


class DummyLoader:
    """Random peptide features by pid, plus the batch API the objectives call.

    pid 0 sits on the upper censoring bound and pid 1 on the lower one, so
    both censored paths run; every other target is strictly inside the bounds.
    """

    def __init__(self, is_pair: bool):
        g = torch.Generator().manual_seed(0)
        self.features = torch.randn(_N_PEPTIDES, _FEATURE_DIM, generator=g)
        self.targets = torch.rand(_N_PEPTIDES, generator=g) * 1.6 - 0.8
        self.targets[0], self.targets[1] = 1.0, -1.0
        pids = list(range(_N_PEPTIDES))
        if is_pair:
            self.edge_pools = {
                "R2_val": self._all_pairs(pids[:6]),
                "R3_val": self._all_pairs(pids[6:]),
            }
        else:
            self.val_pids = pids[:6]

    def collate(self, pids):
        return self.features[list(pids)]

    def y_tensor(self, pids):
        return self.targets[list(pids)]

    def iter_peptide_batches(self, pids, batch_size):
        pids = list(pids)
        for start in range(0, len(pids), batch_size):
            chunk = pids[start:start + batch_size]
            yield self.collate(chunk), self.y_tensor(chunk)

    def to_device(self, batch, device):
        return batch

    def _all_pairs(self, pids) -> pd.DataFrame:
        """Every unordered pair as one edge row, in the pair-graph edge schema."""
        rows = [
            (i, j, self.targets[i].item(), self.targets[j].item())
            for a, i in enumerate(pids) for j in pids[a + 1:]
        ]
        edges = pd.DataFrame(rows, columns=["id_i", "id_j", "pampa_i", "pampa_j"])
        edges["pampa_diff"] = edges["pampa_i"] - edges["pampa_j"]
        return edges


class DummySingleSampler:
    """Random peptide batches from the loader, in build_single_dataloader's layout."""

    def __init__(self, loader: DummyLoader, n_batches: int, batch_size: int):
        self.loader, self.n_batches, self.batch_size = loader, n_batches, batch_size
        self.g = torch.Generator().manual_seed(1)

    def __iter__(self):
        for _ in range(self.n_batches):
            pids = torch.randint(0, _N_PEPTIDES, (self.batch_size,), generator=self.g).tolist()
            yield self.loader.collate(pids), self.loader.y_tensor(pids)

    def __len__(self):
        return self.n_batches


class DummyPairSampler:
    """Random edge batches from the loader, in PairEdgeDataset.collate's layout.

    ``id_j`` is drawn as an offset from ``id_i`` so no edge pairs a peptide
    with itself, which also rules out a same-end clamped edge.
    """

    def __init__(self, loader: DummyLoader, n_batches: int, batch_size: int):
        self.loader, self.n_batches, self.batch_size = loader, n_batches, batch_size
        self.g = torch.Generator().manual_seed(2)

    def __iter__(self):
        bs = self.batch_size
        for _ in range(self.n_batches):
            id_i = torch.randint(0, _N_PEPTIDES, (bs,), generator=self.g)
            id_j = (id_i + torch.randint(1, _N_PEPTIDES, (bs,), generator=self.g)) % _N_PEPTIDES
            pampa_i = self.loader.y_tensor(id_i.tolist())
            pampa_j = self.loader.y_tensor(id_j.tolist())
            yield (
                self.loader.collate(id_i.tolist() + id_j.tolist()),
                torch.arange(0, bs),
                torch.arange(bs, 2 * bs),
                pampa_i - pampa_j,
                pampa_i,
                pampa_j,
            )

    def __len__(self):
        return self.n_batches


class DummySingleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(_FEATURE_DIM, 1)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DummyPairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(_FEATURE_DIM, 1)

    def forward(self, batch, idx_A, idx_B):
        hA = self.net(batch[idx_A]).squeeze(-1)
        hB = self.net(batch[idx_B]).squeeze(-1)
        return hA - hB


def _train(tmp_path, model, train_loader, loader, objective, max_epochs, eval_pools):
    """Wire the training blocks the way the train scripts do, then run."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=_SCHEDULE_CFG["max_lr"])
    scheduler = build_lr_schedule(optimizer, _SCHEDULE_CFG)
    csv_log = MetricsCsvLogger(tmp_path / "training_log.csv")
    stopper = EarlyStopping(
        patience=2, ckpt_path=tmp_path / "best_epoch_ckpt.pth",
        metric_key=objective.val_metric_key,
        lr_cosine_epochs=_SCHEDULE_CFG["lr_cosine_epochs"],
    )
    best = run_training(
        model=model,
        train_loader=train_loader,
        loader=loader,
        objective=objective,
        optimizer=optimizer,
        scheduler=scheduler,
        csv_log=csv_log,
        stopper=stopper,
        device=torch.device("cpu"),
        max_epochs=max_epochs,
        eval_pools=eval_pools,
    )
    return best, stopper


def _csv_rows(path: pathlib.Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


def _epoch_lines(caplog) -> list[str]:
    return [r.message for r in caplog.records if r.message.startswith("epoch ")]


def test_unified_training_single_mode(tmp_path: pathlib.Path, caplog):
    caplog.set_level(logging.INFO)
    loader = DummyLoader(is_pair=False)
    objective = build_objective(_SINGLE_LOSS_CFG, mode="single")

    best, stopper = _train(
        tmp_path, DummySingleModel(), DummySingleSampler(loader, 2, 4), loader, objective,
        max_epochs=2, eval_pools=None,
    )

    rows = _csv_rows(tmp_path / "training_log.csv")
    assert [r["epoch"] for r in rows] == ["0", "1"]
    assert float(rows[0]["val/n"]) == 6                      # the auto-detected pool
    assert all(math.isfinite(float(r["val/MAE"])) for r in rows)
    assert math.isfinite(best) and best == stopper.best_value

    state = load_checkpoint(tmp_path / "best_epoch_ckpt.pth", device="cpu")
    assert state["epoch"] == stopper.best_epoch
    assert state["metrics"]["val/MAE"] == best

    lines = _epoch_lines(caplog)
    assert len(lines) == 2
    assert "train/MAE=" in lines[0] and "val/MAE=" in lines[0]


def test_unified_training_pair_mode(tmp_path: pathlib.Path, caplog):
    caplog.set_level(logging.INFO)
    loader = DummyLoader(is_pair=True)
    objective = build_objective(_PAIR_LOSS_CFG, mode="pair")

    best, stopper = _train(
        tmp_path, DummyPairModel(), DummyPairSampler(loader, 2, 4), loader, objective,
        max_epochs=2, eval_pools=None,
    )

    rows = _csv_rows(tmp_path / "training_log.csv")
    assert [r["epoch"] for r in rows] == ["0", "1"]
    assert float(rows[0]["R2_val/n"]) == 15 and float(rows[0]["R3_val/n"]) == 15
    assert all(math.isfinite(float(r["R2_val/MAE"])) for r in rows)
    assert math.isfinite(best) and stopper.best_epoch in (0, 1)
    assert (tmp_path / "best_epoch_ckpt.pth").exists()
    assert not (tmp_path / "best_epoch_ckpt.pth.tmp").exists()

    lines = _epoch_lines(caplog)
    assert len(lines) == 2
    assert "R2_val/MAE=" in lines[0] and "R3_val/MAE=" in lines[0]
    assert "clamp_acc" not in lines[0]


def test_run_training_refuses_an_empty_eval_pool(tmp_path: pathlib.Path):
    """An empty pool would log NaN all run long; say so before the first epoch."""
    loader = DummyLoader(is_pair=False)
    objective = build_objective(_SINGLE_LOSS_CFG, mode="single")
    with pytest.raises(ValueError, match="eval pool 'val' is empty"):
        _train(
            tmp_path, DummySingleModel(), DummySingleSampler(loader, 1, 4), loader, objective,
            max_epochs=1, eval_pools={"val": []},
        )


def test_train_one_epoch_raises_on_a_non_finite_loss():
    """A NaN loss must stop the run before it reaches the weights, not be averaged into the log."""
    loader = DummyLoader(is_pair=False)
    model = DummySingleModel()
    with torch.no_grad():
        model.net.weight.fill_(float("nan"))
    objective = build_objective(_SINGLE_LOSS_CFG, mode="single")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with pytest.raises(FloatingPointError, match="training loss is nan"):
        train_one_epoch(
            model, DummySingleSampler(loader, 1, 4), loader, objective, optimizer,
            torch.device("cpu"),
        )
