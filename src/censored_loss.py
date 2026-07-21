"""Censored regression losses for detection-limit-floored permeability targets.

The label ``PAMPA_norm = clip(0.5*PAMPA + 3, -1, 1)`` is left/right *censored*
at the clip bounds. A peptide recorded at the lower bound (``y == censor_lo``)
has a true value at or below that bound — the assay could not resolve it, so the
recorded number is a bound, not a measurement (WuXi re-measurement moves every
raw ``-10`` floor peptide to a finite value). Likewise ``y == censor_hi`` marks a
value at or above the upper bound. Plain MSE treats those bounds as exact targets
and pulls predictions onto the bound, biasing the model toward the floor.

These losses treat a bound as a one-sided constraint instead:

  * left-censored  (y == censor_lo): penalize only predictions ABOVE the bound
    (``pred > y``). A prediction at or below the bound is consistent with
    "true <= censor_lo" and costs nothing.
  * right-censored (y == censor_hi): penalize only predictions BELOW the bound
    (``pred < y``).
  * uncensored (censor_lo < y < censor_hi): the ordinary residual ``pred - y``.

``censored_mse`` is the squared (L2) training loss — a drop-in for ``mse_loss``
that degrades to exactly MSE when no target sits on a bound (e.g. the noclip
pool). ``censored_mae`` is the L1 analog used as the early-stopping / eval
metric, mirroring the train-MSE / early-stop-MAE split in the single trainer.
"""

from __future__ import annotations

import torch


def censored_mse(
    pred: torch.Tensor,
    y: torch.Tensor,
    censor_lo: float,
    censor_hi: float,
) -> torch.Tensor:
    """Mean squared censored residual. See the module docstring for the rule."""
    resid = _censored_residual(pred, y, censor_lo, censor_hi)
    return (resid ** 2).mean()


def censored_mae(
    pred: torch.Tensor,
    y: torch.Tensor,
    censor_lo: float,
    censor_hi: float,
) -> torch.Tensor:
    """Mean absolute censored residual — eval / early-stopping metric."""
    resid = _censored_residual(pred, y, censor_lo, censor_hi)
    return resid.abs().mean()


def _censored_residual(
    pred: torch.Tensor,
    y: torch.Tensor,
    censor_lo: float,
    censor_hi: float,
) -> torch.Tensor:
    """``pred - y`` with the bound-consistent side zeroed.

    For a target on the lower (upper) bound the residual is set to zero
    whenever the prediction sits past the bound, so predicting further into
    the censored region costs nothing; predicting back across the bound is
    penalized like an ordinary residual.
    """
    if censor_lo >= censor_hi:
        raise ValueError(
            f"censor_lo must be < censor_hi; got lo={censor_lo}, hi={censor_hi}"
        )
    if pred.shape != y.shape:
        raise ValueError(
            f"shape mismatch: pred {tuple(pred.shape)} vs y {tuple(y.shape)}"
        )
    resid = pred - y
    left = y <= censor_lo    # true value at or below the lower bound
    right = y >= censor_hi   # true value at or above the upper bound
    bound_consistent = (left & (resid < 0)) | (right & (resid > 0))
    return torch.where(bound_consistent, torch.zeros_like(resid), resid)


if __name__ == "__main__":
    # Smoke tests (project style: run `python src/censored_loss.py`).
    LO, HI = -1.0, 1.0

    # 1. No censored targets -> censored_mse == plain MSE, censored_mae == plain MAE.
    pred = torch.tensor([-0.5, 0.0, 0.3, 0.7])
    y    = torch.tensor([-0.4, 0.1, 0.2, 0.5])
    plain_mse = torch.nn.functional.mse_loss(pred, y).item()
    plain_mae = (pred - y).abs().mean().item()
    assert abs(censored_mse(pred, y, LO, HI).item() - plain_mse) < 1e-7
    assert abs(censored_mae(pred, y, LO, HI).item() - plain_mae) < 1e-7
    print(f"uncensored: censored_mse={plain_mse:.4f} == mse, censored_mae={plain_mae:.4f} == mae  OK")

    # 2. Left-censored point (y == -1): predicting BELOW the bound is free.
    #    pred=-1.5 on y=-1 -> consistent with true<=-1 -> zero loss.
    y_cens  = torch.tensor([-1.0])
    below   = torch.tensor([-1.5])
    above   = torch.tensor([-0.6])
    assert censored_mse(below, y_cens, LO, HI).item() < 1e-7, "below-floor must be free"
    # predicting ABOVE the bound is penalized like a normal residual (0.4^2).
    assert abs(censored_mse(above, y_cens, LO, HI).item() - 0.4 ** 2) < 1e-6
    print(f"left-censored: below-floor loss={censored_mse(below, y_cens, LO, HI).item():.2e} (~0), "
          f"above-floor loss={censored_mse(above, y_cens, LO, HI).item():.4f} (=0.16)  OK")

    # 3. Right-censored point (y == +1): predicting ABOVE the bound is free.
    y_hi   = torch.tensor([1.0])
    over   = torch.tensor([1.7])
    under  = torch.tensor([0.6])
    assert censored_mse(over, y_hi, LO, HI).item() < 1e-7
    assert abs(censored_mse(under, y_hi, LO, HI).item() - 0.4 ** 2) < 1e-6
    print(f"right-censored: over-ceiling loss={censored_mse(over, y_hi, LO, HI).item():.2e} (~0), "
          f"under-ceiling loss={censored_mse(under, y_hi, LO, HI).item():.4f} (=0.16)  OK")

    # 4. Perfect prediction -> zero.
    assert censored_mse(y, y, LO, HI).item() < 1e-7
    assert censored_mae(y, y, LO, HI).item() < 1e-7

    # 5. Mixed batch: one uncensored (resid 0.2), one left-censored below floor (free).
    p = torch.tensor([0.2, -2.0]); t = torch.tensor([0.0, -1.0])
    # expected mse = mean(0.2^2, 0.0) = 0.02
    assert abs(censored_mse(p, t, LO, HI).item() - (0.2 ** 2) / 2) < 1e-6
    print(f"mixed batch: censored_mse={censored_mse(p, t, LO, HI).item():.4f} (=0.02)  OK")

    # 6. Validation: bad bounds, shape mismatch.
    for bad in (lambda: censored_mse(pred, y, 1.0, -1.0),
                lambda: censored_mse(pred, y[:2], LO, HI)):
        try:
            bad(); raise AssertionError("expected ValueError")
        except ValueError as e:
            print(f"OK (rejected): {e}")

    print("\nAll censored_loss checks passed.")
