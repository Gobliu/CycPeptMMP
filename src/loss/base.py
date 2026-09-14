"""Base objective interface for both Single and Pair training modes.

This class is what lets ``src/training/epoch_loop.py`` be mode-agnostic. The
training loop never asks whether it is running Single or Pair; it only calls
the five members below, and the concrete objective supplies the mode-specific
behaviour. Adding a mode or a loss means writing one subclass, not branching
inside the loop.

The five members, in the order one epoch touches them:

    assert_sources_valid   once at startup, before any data is loaded
    training_loss          per batch -- the tensor that gets .backward()
    train_metric           per batch -- a readable diagnostic, optional
    train_metric_name      names that diagnostic, and switches it on/off
    evaluate               once per validation pool at the end of the epoch
    val_metric_key         names the number early stopping watches

Loss versus metric is the distinction worth being clear about, because they
are computed on the same batch and look redundant. ``training_loss`` is
optimised: it must be differentiable, and its units are whatever the loss
happens to be (censored MSE is a squared error). ``train_metric`` is only
read: it is detached, returns a plain float, and exists so the training log
carries a number in the target's own units. For ``censored_mse`` the pair is
literally the same censoring rule applied twice -- ``censored_mse`` for the
loss, ``censored_mae`` for the metric -- so the log shows ``train/loss``
next to an interpretable ``train/MAE``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import torch


class BaseObjective(ABC):
    """Abstract contract for training and validation objectives.

    Encapsulates:
      - training loss computation & train diagnostic metric
      - validation evaluation
      - tracked early stopping metric key
      - dataset compatibility validation
    """

    #: Key into the metrics dict that early stopping tracks, e.g. ``"val/MAE"``
    #: (Single) or ``"R2_val/MAE"`` (Pair). Both train scripts pass it to
    #: ``EarlyStopping(metric_key=...)``, and ``evaluate`` below must actually
    #: emit it -- a key that is never produced means the stopper sees nothing
    #: to improve on. ``_log_epoch`` prints the same metric for every eval
    #: regime, keyed ``<regime>/<metric name after the slash>``.
    val_metric_key: str

    #: Name of the per-epoch training diagnostic, e.g. ``"train/MAE"``, and the
    #: column it lands in in ``training_log.csv``. Doubles as the on/off
    #: switch: ``train_one_epoch`` calls ``train_metric`` only when this is not
    #: None, so an objective with no natural companion metric leaves it None
    #: and never implements the method. Set this and ``train_metric`` together
    #: or not at all.
    train_metric_name: str | None = None

    @abstractmethod
    def training_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_upper: torch.Tensor | None = None,
        is_lower: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Scalar loss for one batch -- the value that gets ``.backward()``.

        Must stay attached to the graph. ``is_upper`` / ``is_lower`` mark
        targets sitting at a censoring bound, where the true value is only
        bounded rather than known, so the residual is taken one-sidedly. Pair
        mode derives them from the edge's two ``PAMPA_norm`` endpoints; Single
        mode derives them from the target itself. Both default to None, in
        which case the objective works them out on its own. Concrete objectives
        may accept additional kwargs (e.g. pampa_i/pampa_j in pair mode).
        """
        pass

    def train_metric(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_upper: torch.Tensor | None = None,
        is_lower: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> float:
        """Readable per-batch diagnostic, in the target's units. Not optimised.

        Called on detached predictions and returns a plain float, which
        ``train_one_epoch`` accumulates batch-size-weighted and averages over
        the epoch before logging it under ``train_metric_name``. It exists
        because the loss itself is often not interpretable -- for
        ``censored_mse`` this is the same censoring rule reported as MAE
        instead of squared error, so a training log line reads in PAMPA units.

        Not abstract, because it is optional. The default raises: reaching it
        means a subclass set ``train_metric_name`` without implementing this,
        which is the one way those two can be out of step.
        """
        raise NotImplementedError("train_metric is not implemented for this objective.")

    @abstractmethod
    def evaluate(
        self,
        model: torch.nn.Module,
        data_pool: Any,
        loader: Any,
        device: torch.device,
        regime_name: str,
        batch_size: int,
    ) -> dict[str, float]:
        """Run the model over one validation pool and return its metrics.

        Unlike ``train_metric``, this owns the whole forward pass: it batches
        ``data_pool`` itself, runs the model under ``no_grad``, and returns a
        dict. ``run_training`` calls it once per pool per epoch and merges the
        results, so every key must be prefixed with ``regime_name`` -- the same
        objective is called with ``"R2_val"`` and ``"R3_val"`` in one epoch and
        the two sets of numbers must not collide.

        ``data_pool`` is a list of peptide ids in Single mode and an edge
        DataFrame in Pair mode; each objective knows which it expects.
        """
        pass

    def assert_sources_valid(self, data_cfg: dict) -> None:
        """Reject a ``data`` config this objective cannot be trained on.

        Called once by the train scripts immediately after construction, before
        any graph or peptide is read, so a mismatch fails in a second rather
        than after featurization. ``PairCensoredMseObjective`` uses it to
        require ``clamp_min_absdiff``, without which censored edges that carry
        no usable direction reach the loss.

        The default accepts everything. Concrete objectives override this if their
        data sources must satisfy specific invariants (e.g.
        ``PairCensoredMseObjective`` requires ``clamp_min_absdiff``). Single-mode
        target invariants are validated separately via ``assert_targets_censored``
        once the loader exists.
        """
        pass
