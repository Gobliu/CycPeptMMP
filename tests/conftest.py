"""Pytest configuration for CUDA-required test runs."""

import pytest
import torch


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: reads the external data directory and takes tens of seconds; deselect with -m 'not slow'",
    )


def pytest_sessionstart(session) -> None:
    """Abort the full test session immediately if CUDA is unavailable."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this test suite, but torch.cuda.is_available() is False."
        )


@pytest.fixture(scope="session")
def cuda_device():
    """Primary CUDA device used across tests."""
    return torch.device("cuda:0")
