"""Smoke tests for CycloFormerModule forward pass and gradient flow."""

import torch
import pytest


def _make_cpmp_batch(B=2, N_conf=3, N_atoms=6, F=25):
    """Build a minimal synthetic CPMP-format batch dict."""
    return {
        "node_feat": torch.randn(B, N_conf, N_atoms, F),
        "adj": torch.eye(N_atoms).unsqueeze(0).unsqueeze(0).expand(B, N_conf, -1, -1),
        "dist": torch.rand(B, N_conf, N_atoms, N_atoms),
        "atom_mask": torch.ones(B, N_atoms, dtype=torch.bool),
        "target": torch.randn(B, 1),
    }


def _make_egnn_batch(B=2, N_conf=3, N_atoms=6, F=25):
    """Build a minimal synthetic EGNN-format batch dict."""
    return {
        "node_feat": torch.randn(B, N_conf, N_atoms, F),
        "coords": torch.randn(B, N_conf, N_atoms, 3),
        "target": torch.randn(B, 1),
    }


def _move_batch_to_device(batch: dict, device: torch.device) -> dict:
    """Move all tensor values in a batch dict onto the requested device."""
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_cycloformer_cpmp_forward_shape(pooling, cuda_device):
    from src.networks.cycloformer_model import CycloFormerModule

    d_atom = 25
    d_gnn = 32
    d_model = 32

    module = CycloFormerModule(
        gnn_type="cpmp",
        d_atom=d_atom,
        d_gnn=d_gnn,
        d_model=d_model,
        n_tf_heads=2,
        n_tf_layers=1,
        dropout=0.0,
        pooling=pooling,
        max_conformers=8,
        device=cuda_device,
        local_rank=0,
        N=1,
        h=2,
        N_dense=1,
    )
    module.model.to(cuda_device)

    batch = _move_batch_to_device(_make_cpmp_batch(B=2, N_conf=3, N_atoms=6, F=d_atom), cuda_device)
    pred = module.forward(batch)["pred"]
    assert pred.shape == (2, 1), f"Expected (2,1) got {pred.shape}"


def test_cycloformer_cpmp_gradient_flow(cuda_device):
    from src.networks.cycloformer_model import CycloFormerModule

    d_atom = 25
    module = CycloFormerModule(
        gnn_type="cpmp",
        d_atom=d_atom,
        d_gnn=32,
        d_model=32,
        n_tf_heads=2,
        n_tf_layers=1,
        dropout=0.0,
        pooling="cls",
        max_conformers=8,
        device=cuda_device,
        local_rank=0,
        N=1,
        h=2,
        N_dense=1,
    )
    module.model.to(cuda_device)

    batch = _move_batch_to_device(_make_cpmp_batch(B=2, N_conf=2, N_atoms=5, F=d_atom), cuda_device)
    target = batch["target"]
    pred = module.forward(batch)["pred"]
    loss = torch.nn.functional.mse_loss(pred, target)
    loss.backward()

    # Check that at least one model parameter has a gradient
    has_grad = any(p.grad is not None for p in module.model.parameters())
    assert has_grad, "No gradients found after backward pass"
