"""Per-epoch metrics CSV writer."""

from __future__ import annotations

import csv
import pathlib


class MetricsCsvLogger:
    """Append one row per epoch to a CSV, with columns fixed by the first row.

    The metric set depends on the loss objective (regression reports MAE/RMSE,
    direction reports BCE/accuracy), so the header cannot be declared up front.
    It is taken from the first row written and held fixed afterwards; later
    rows carrying extra keys have them dropped rather than corrupting the
    column alignment, and missing keys are written blank.
    """

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self._fieldnames: list[str] | None = None

    def write(self, metrics: dict, epoch: int) -> None:
        row = {
            **{k: float(v) if hasattr(v, "__float__") else v
               for k, v in metrics.items()},
            "epoch": int(epoch),
        }
        if self._fieldnames is None:
            self._fieldnames = ["epoch"] + sorted(k for k in row if k != "epoch")
            with self.path.open("w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._fieldnames).writeheader()
        with self.path.open("a", newline="") as f:
            csv.DictWriter(
                f, fieldnames=self._fieldnames, extrasaction="ignore",
            ).writerow(row)
