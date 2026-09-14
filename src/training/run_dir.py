"""Run-directory creation: version, clobber guard, resolved-config copy."""

from __future__ import annotations

import pathlib

import yaml

from src.utils import get_next_version


def create_run_dir(cfg: dict, repo_root: pathlib.Path) -> pathlib.Path:
    """Create ``<experiments_dir>/run_<version>/`` and save the resolved config.

    The version is ``training.version`` when that key is present (0 is a
    valid choice), otherwise the next free index under
    ``paths.experiments_dir``. Refuses to write into a run directory that
    already holds checkpoints: a finished run is a record, and writing over
    it would destroy the only copy of its config and weights.
    """
    log_base = repo_root / cfg["paths"]["experiments_dir"]
    training = cfg["training"]
    version = training["version"] if "version" in training else get_next_version(log_base)
    run_dir = log_base / f"run_{version}"

    if run_dir.exists() and any(run_dir.glob("*.pth")):
        raise FileExistsError(
            f"Run directory already contains checkpoints: {run_dir}\n"
            "Set training.version to a fresh value or remove the old run."
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    return run_dir
