"""Stream + file logging for a training run."""

from __future__ import annotations

import logging
import pathlib
import sys

import yaml


def setup_run_logging(run_dir: pathlib.Path, cfg: dict) -> None:
    """Log to stderr and to ``<run_dir>/train.log``; echo the CLI and config.

    The config echo is what makes a run reconstructable from its log alone,
    independently of the ``config.yaml`` copy beside it.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run_dir / "train.log"),
        ],
    )
    logging.info("CLI command: %s", " ".join(sys.argv))
    logging.info(
        "Resolved config:\n%s",
        yaml.dump(cfg, default_flow_style=False, sort_keys=False),
    )
