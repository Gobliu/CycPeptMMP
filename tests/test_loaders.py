"""Unit tests for PeptideTable and PeptideLoader base class."""

import pathlib
import pytest
import pandas as pd
import torch

from src.peptide_table import PeptideTable
from src.base_loader import PeptideLoader


class DummyCustomLoader(PeptideLoader):
    """Concrete loader for testing PeptideLoader base class methods."""

    def collate(self, pids: list[int]):
        return {"pids": pids}

    def to_device(self, batch, device):
        return batch

    def set_train_mode(self):
        pass

    def set_eval_mode(self):
        pass


@pytest.fixture
def dummy_split_csv(tmp_path: pathlib.Path) -> pathlib.Path:
    csv_path = tmp_path / "dummy_split.csv"
    df = pd.DataFrame({
        "CycPeptMPDB_ID": [101, 102, 103, 104],
        "SMILES": [
            "CC(=O)NC1CSSCC(NC(=O)C)C(=O)N1",
            "NC1CSSCC(N)C(=O)N1",
            "CC1NC(=O)C(C)NC(=O)C(C)NC1=O",
            "c1ccccc1",
        ],
        "PAMPA_norm": [-1.0, 0.2, 0.8, 1.0],
        "strat_split_0": ["train", "train", "val", "test"],
    })
    df.to_csv(csv_path, index=False)
    return csv_path


def test_peptide_table_loading(dummy_split_csv: pathlib.Path):
    table = PeptideTable(dummy_split_csv, split_k=0, target_col="PAMPA_norm")
    assert len(table.all_pids) == 4
    assert table.train_pids == [101, 102]
    assert table.val_pids == [103]
    assert table.test_pids == [104]

    y_tensor = table.y_tensor([101, 103])
    assert torch.allclose(y_tensor, torch.tensor([-1.0, 0.8]))


def test_peptide_table_filter_pids(dummy_split_csv: pathlib.Path):
    table = PeptideTable(dummy_split_csv, split_k=0, target_col="PAMPA_norm")
    table.filter_pids({101, 103})
    assert table.all_pids == [101, 103]
    assert table.train_pids == [101]
    assert table.val_pids == [103]
    assert table.test_pids == []


def test_custom_loader_collate_and_iter(dummy_split_csv: pathlib.Path):
    table = PeptideTable(dummy_split_csv, split_k=0, target_col="PAMPA_norm")
    loader = DummyCustomLoader(table)
    assert len(loader.train_pids) == 2
    assert len(loader.val_pids) == 1
    assert len(loader.test_pids) == 1

    batches = list(loader.iter_peptide_batches(loader.train_pids, batch_size=2, shuffle=False, seed=42))
    assert len(batches) == 1
    b, y = batches[0]
    assert b["pids"] == [101, 102]
    assert torch.allclose(y, torch.tensor([-1.0, 0.2]))


def test_chemprop_loader_collate_and_iter(dummy_split_csv: pathlib.Path):
    pytest.importorskip("chemprop")
    from src.chemprop_loader import ChempropLoader
    loader = ChempropLoader(dummy_split_csv, split_k=0, target_col="PAMPA_norm")
    assert len(loader.train_pids) == 2
    bmg = loader.collate([101, 102])
    assert bmg is not None
