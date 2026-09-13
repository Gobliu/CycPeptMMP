"""Pytest configuration for test runs."""

import pytest


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: reads the external data directory and takes tens of seconds; deselect with -m 'not slow'",
    )


@pytest.fixture(scope="session")
def cuda_device():
    """Primary CUDA device used across tests."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    return torch.device("cuda:0")

