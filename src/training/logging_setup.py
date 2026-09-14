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

    ``force=True`` because ``basicConfig`` is a no-op once the root logger has
    any handler -- one attached by an imported library, or by an earlier run
    in the same process -- and ``train.log`` would then stay empty with no
    error. ``encoding="utf-8"`` because the log carries non-ASCII characters
    (the early-stopping dash, config strings); a ``FileHandler`` under a C or
    POSIX locale would otherwise fail on such a line, and logging reports a
    handler error to stderr and drops the line rather than raising.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run_dir / "train.log", encoding="utf-8"),
        ],
        force=True,
    )
    logging.info("CLI command: %s", " ".join(sys.argv))
    logging.info(
        "Resolved config:\n%s",
        yaml.dump(cfg, default_flow_style=False, sort_keys=False),
    )
