"""Unit tests for backbone registry, factory validation, and composed model integration."""

import pytest
import torch
from torch import nn

from src.networks.backbones import _BACKBONE_REGISTRY, build_backbone
from src.pair_model import PairModel
from src.single_model import SingleModel


def test_backbone_registry_completeness():
    assert set(_BACKBONE_REGISTRY.keys()) == {
        "chemprop2d",
        "attentivefp",
        "gin_vn",
        "graphgps",
        "pna",
    }


def test_build_backbone_missing_kind():
    with pytest.raises(KeyError, match="missing required key 'kind'"):
        build_backbone({"chemprop2d": {}})


def test_build_backbone_unknown_kind():
    with pytest.raises(ValueError, match="backbone.kind must be one of"):
        build_backbone({"kind": "transformer3d"})


def test_build_backbone_missing_block():
    with pytest.raises(KeyError, match="missing block for kind 'chemprop2d'"):
        build_backbone({"kind": "chemprop2d"})


def test_chemprop_backbone_construction():
    pytest.importorskip("chemprop")
    cfg = {
        "kind": "chemprop2d",
        "chemprop2d": {
            "hidden_dim": 64,
            "depth": 2,
            "dropout": 0.0,
            "aggregation": "mean",
            "batch_norm": False,
        },
    }
    backbone = build_backbone(cfg)
    assert backbone.out_dim == 64
    assert all(not p.requires_grad for p in backbone.mpnn.predictor.parameters())


@pytest.fixture
def ensure_ogb(monkeypatch):
    """Provide minimal mock AtomEncoder and BondEncoder if ogb is not installed."""
    try:
        import ogb  # noqa: F401
    except ImportError:
        import sys
        import types

        class _MockAtomEncoder(nn.Module):
            def __init__(self, emb_dim):
                super().__init__()
                self.lin = nn.Linear(9, emb_dim)
            def forward(self, x):
                return self.lin(x.float())

        class _MockBondEncoder(nn.Module):
            def __init__(self, emb_dim):
                super().__init__()
                self.lin = nn.Linear(3, emb_dim)
            def forward(self, edge_attr):
                return self.lin(edge_attr.float())

        mock_ogb = types.ModuleType("ogb")
        mock_gp = types.ModuleType("ogb.graphproppred")
        mock_mol = types.ModuleType("ogb.graphproppred.mol_encoder")
        mock_mol.AtomEncoder = _MockAtomEncoder
        mock_mol.BondEncoder = _MockBondEncoder

        monkeypatch.setitem(sys.modules, "ogb", mock_ogb)
        monkeypatch.setitem(sys.modules, "ogb.graphproppred", mock_gp)
        monkeypatch.setitem(sys.modules, "ogb.graphproppred.mol_encoder", mock_mol)


def test_pyg_backbones_construction_and_forward(ensure_ogb):
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Batch, Data

    cfgs = [
        ("attentivefp", {"kind": "attentivefp", "attentivefp": {"hidden_dim": 16, "num_layers": 2, "num_timesteps": 2, "dropout": 0.0}}),
        ("gin_vn", {"kind": "gin_vn", "gin_vn": {"emb_dim": 16, "num_layers": 2, "dropout": 0.0, "graph_pool": "mean"}}),
        ("graphgps", {"kind": "graphgps", "graphgps": {"hidden_dim": 16, "num_layers": 2, "attn_heads": 2, "dropout": 0.0, "rwse_walk_length": 4, "graph_pool": "mean"}}),
        ("pna", {"kind": "pna", "pna": {"emb_dim": 16, "num_layers": 2, "towers": 2, "dropout": 0.0, "graph_pool": "sum", "deg": [0, 2, 4, 1]}}),
    ]

    d1 = Data(
        x=torch.zeros(3, 9, dtype=torch.long),
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long),
        edge_attr=torch.zeros(4, 3, dtype=torch.long),
        random_walk_pe=torch.randn(3, 4),
        num_nodes=3,
    )
    d2 = Data(
        x=torch.zeros(4, 9, dtype=torch.long),
        edge_index=torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long),
        edge_attr=torch.zeros(6, 3, dtype=torch.long),
        random_walk_pe=torch.randn(4, 4),
        num_nodes=4,
    )
    batch = Batch.from_data_list([d1, d2])

    for kind, cfg in cfgs:
        backbone = build_backbone(cfg)
        assert backbone.out_dim == 16
        out = backbone(batch)
        assert out.shape == (2, 16)
        out.sum().backward()
        for param in backbone.parameters():
            if param.requires_grad:
                assert param.grad is not None


class _DummyBackbone(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.out_dim = 16

    def forward(self, x):
        return x


def test_composed_pair_model_forward_contract(monkeypatch):
    monkeypatch.setitem(_BACKBONE_REGISTRY, "dummy", _DummyBackbone)
    model = PairModel(
        backbone_cfg={"kind": "dummy", "dummy": {}},
        head_cfg={"kind": "concat", "dropout": 0.0},
    )

    batch = torch.randn(8, 16)
    idx_A = torch.arange(0, 4)
    idx_B = torch.arange(4, 8)

    score = model(batch, idx_A, idx_B)
    assert score.shape == (4,)
    score_rev = model(batch, idx_B, idx_A)
    assert torch.allclose(score, -score_rev, atol=1e-6)


def test_composed_single_model_forward_contract(monkeypatch):
    monkeypatch.setitem(_BACKBONE_REGISTRY, "dummy", _DummyBackbone)
    model = SingleModel(
        backbone_cfg={"kind": "dummy", "dummy": {}},
        head_cfg={"dropout": 0.0},
    )

    batch = torch.randn(4, 16)
    pred = model(batch)
    assert pred.shape == (4,)


def test_pna_rejects_deg_that_towers_or_histogram_make_invalid(ensure_ogb):
    """The two PNA-only config errors that would otherwise surface deep inside PyG."""
    pytest.importorskip("torch_geometric")

    def cfg(**overrides):
        block = {"emb_dim": 16, "num_layers": 2, "towers": 2,
                 "dropout": 0.0, "graph_pool": "sum", "deg": [0, 2, 4, 1]}
        block.update(overrides)
        return {"kind": "pna", "pna": block}

    with pytest.raises(ValueError, match="must be divisible by"):
        build_backbone(cfg(towers=5))

    # An all-zero histogram would make PNAConv's degree scalers divide by zero.
    with pytest.raises(ValueError, match="positive total"):
        build_backbone(cfg(deg=[0, 0, 0, 0]))
