"""Unit tests for PeptideTable and PeptideLoader base class."""

import pathlib
import pytest
import pandas as pd
import torch

from src.loaders import PeptideLoader, PeptideTable


class DummyCustomLoader(PeptideLoader):
    """Concrete loader for testing PeptideLoader base class methods."""

    def collate(self, pids: list[int]):
        return {"pids": pids}

    def to_device(self, batch, device):
        return batch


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

    batches = list(loader.iter_peptide_batches(loader.train_pids, batch_size=2))
    assert len(batches) == 1
    b, y = batches[0]
    assert b["pids"] == [101, 102]
    assert torch.allclose(y, torch.tensor([-1.0, 0.2]))


def test_chemprop_loader_collate_and_iter(dummy_split_csv: pathlib.Path):
    pytest.importorskip("chemprop")
    from src.loaders import ChempropLoader
    loader = ChempropLoader(dummy_split_csv, split_k=0, target_col="PAMPA_norm")
    assert len(loader.train_pids) == 2
    bmg = loader.collate([101, 102])
    assert bmg is not None


def test_peptide_table_y_tensor_error_reporting(dummy_split_csv: pathlib.Path):
    # 1. target_col not set
    table_no_target = PeptideTable(dummy_split_csv, split_k=0, target_col=None)
    with pytest.raises(RuntimeError, match="target_col was not set"):
        table_no_target.y_tensor([101])

    # 2. empty table after filtering
    table_empty = PeptideTable(dummy_split_csv, split_k=0, target_col="PAMPA_norm", allowed_pids={9999})
    assert len(table_empty.meta) == 0
    with pytest.raises(RuntimeError, match="peptide table is empty after filtering"):
        table_empty.y_tensor([9999])

    # 3. missing pid from populated table
    table_valid = PeptideTable(dummy_split_csv, split_k=0, target_col="PAMPA_norm")
    with pytest.raises(KeyError, match="peptide ID 9999 not found in target table"):
        table_valid.y_tensor([9999])


def test_iter_peptide_batches_without_target_col_raises(dummy_split_csv: pathlib.Path):
    """A target-less table must fail here, not yield None for a consumer to trip over."""
    table = PeptideTable(dummy_split_csv, split_k=0, target_col=None)
    loader = DummyCustomLoader(table)
    with pytest.raises(RuntimeError, match="target_col was not set"):
        list(loader.iter_peptide_batches(loader.train_pids, batch_size=2))


def test_loader_factory_validation(dummy_split_csv: pathlib.Path, tmp_path: pathlib.Path):
    from src.loaders.loader_factory import build_pair_loader, build_single_loader
    bad_cfg = {
        "backbone": {"kind": "unknown_backbone"},
        "paths": {"split_csv": str(dummy_split_csv)},
        "data": {"split_k": 0},
    }
    with pytest.raises(KeyError, match="unknown backbone.kind"):
        build_pair_loader(bad_cfg, tmp_path)
    with pytest.raises(KeyError, match="unknown backbone.kind"):
        build_single_loader(bad_cfg, {101}, tmp_path)
