"""Per-epoch metrics CSV writer."""

from __future__ import annotations

import csv
import pathlib


class MetricsCsvLogger:
    """Append one row per epoch to a CSV, with columns fixed by the first row.

    The metric set depends on the loss objective, so the header cannot be
    declared up front; it is taken from the first row written. Every later
    row must carry exactly the same keys. A new or missing key means the
    metric schema changed in the middle of a run, which is an error to
    surface, not something to paper over with a dropped column or a blank.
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
        else:
            extra = sorted(set(row) - set(self._fieldnames))
            missing = sorted(set(self._fieldnames) - set(row))
            if extra or missing:
                raise ValueError(
                    f"MetricsCsvLogger: epoch {epoch} changed the metric columns "
                    f"fixed at epoch 0; new keys {extra}, missing keys {missing}"
                )
        with self.path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=self._fieldnames).writerow(row)
