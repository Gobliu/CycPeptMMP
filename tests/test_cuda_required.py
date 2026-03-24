"""CUDA requirement checks for the test suite."""

import torch


def test_cuda_is_available():
    """The full test suite requires a visible CUDA device."""
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() >= 1
