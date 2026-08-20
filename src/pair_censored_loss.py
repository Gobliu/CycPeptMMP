"""Censored regression loss for pair ``Delta_y`` targets.

``Delta_obs = y_i - y_j`` is censored whenever exactly one endpoint sits on a
PAMPA_norm clip bound: clipping truncates the endpoint toward the interior, so
the recorded difference is a BOUND on the true difference, not a measurement.
Which side the bound falls on depends on which endpoint is clamped and in which
direction:

  * i at the lower floor (``pampa_i == -1``) OR j at the upper ceiling
    (``pampa_j == +1``) -> the true ``Delta`` is at most the recorded one
    (``true <= Delta_obs``): an UPPER bound. Penalize only predictions ABOVE
    ``Delta_obs``; predicting further below is consistent with the bound and
    costs nothing.
  * the mirror cases (j at the floor, or i at the ceiling) give a LOWER bound.
  * neither endpoint clamped -> the ordinary residual ``pred - Delta_obs``.
  * both endpoints clamped -> ``Delta_obs`` carries no direction at all and
    must be dropped upstream by the loader's ``clamp_min_absdiff`` filter.

Why this cannot reuse ``src/censored_loss.py``: that module decides censoring
by comparing ``y`` against fixed bounds, which works for a single peptide whose
label IS the clipped quantity. A ``Delta`` is not clipped at any fixed value —
it is censored because one of its two *inputs* was — so the direction has to
come from ``pampa_i`` / ``pampa_j``, not from ``Delta_obs``.

On noclip pair graphs no edge has a clamped endpoint, so every residual here is
the ordinary one and ``pair_censored_mse`` is exactly ``mse``. That is what
makes ``censored_mse`` a safe default for both graph flavours.

``delta_bound_direction`` is shared with ``src.pair_significance_loss``, which
applies the same censoring rule on the sigmoid scale.
"""

from __future__ import annotations

import torch

_CLAMP = 1.0


def pair_censored_mse(
    pred: torch.Tensor,
    delta_obs: torch.Tensor,
    pampa_i: torch.Tensor,
    pampa_j: torch.Tensor,
    assert_no_both_clamped: bool,
) -> torch.Tensor:
    """Mean squared censored residual on Delta_y — the pair training loss."""
    resid = censored_delta_residual(
        pred, delta_obs, pampa_i, pampa_j, assert_no_both_clamped,
    )
    return (resid ** 2).mean()


def pair_censored_mae(
    pred: torch.Tensor,
    delta_obs: torch.Tensor,
    pampa_i: torch.Tensor,
    pampa_j: torch.Tensor,
    assert_no_both_clamped: bool,
) -> torch.Tensor:
    """Mean absolute censored residual — the eval / early-stopping metric."""
    resid = censored_delta_residual(
        pred, delta_obs, pampa_i, pampa_j, assert_no_both_clamped,
    )
    return resid.abs().mean()


def censored_delta_residual(
    pred: torch.Tensor,
    delta_obs: torch.Tensor,
    pampa_i: torch.Tensor,
    pampa_j: torch.Tensor,
    assert_no_both_clamped: bool,
) -> torch.Tensor:
    """``pred - Delta_obs`` with the bound-consistent side zeroed.

    See the module docstring for the rule. Returns a per-edge (unreduced)
    residual so callers can square it, take its absolute value, or inspect it.
    """
    if pred.shape != delta_obs.shape:
        raise ValueError(
            f"shape mismatch: pred {tuple(pred.shape)} vs "
            f"delta_obs {tuple(delta_obs.shape)}"
        )
    upper, lower = delta_bound_direction(
        pampa_i, pampa_j, assert_no_both_clamped=assert_no_both_clamped,
    )
    resid = pred - delta_obs
    # Upper bound (true <= Delta_obs): predicting BELOW is free.
    # Lower bound (true >= Delta_obs): predicting ABOVE is free.
    bound_consistent = (upper & (resid < 0)) | (lower & (resid > 0))
    return torch.where(bound_consistent, torch.zeros_like(resid), resid)


def delta_bound_direction(
    pampa_i: torch.Tensor,
    pampa_j: torch.Tensor,
    assert_no_both_clamped: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Which side ``Delta_obs`` bounds the truth on, per edge.

    Returns ``(upper, lower)`` boolean masks. ``upper`` marks edges where the
    true Delta is at most the recorded one; ``lower`` marks the mirror. Edges
    with neither endpoint clamped are False in both — their Delta is an
    ordinary measurement.

    ``assert_no_both_clamped``: when True, fast-fail if any edge has BOTH
    endpoints clamped. Such an edge carries no reliable direction and is
    dropped by the load-time ``clamp_min_absdiff`` filter, so during training
    none can occur — passing True turns that invariant into a loud error
    instead of silently scoring a meaningless Delta as uncensored. Callers that
    deliberately score unfiltered edges pass False.
    """
    ci = pampa_i.abs() == _CLAMP
    cj = pampa_j.abs() == _CLAMP
    if assert_no_both_clamped:
        both = ci & cj
        if bool(both.any()):
            raise ValueError(
                f"delta_bound_direction: {int(both.sum())} edge(s) have BOTH "
                "endpoints clamped (|PAMPA_norm| == 1). Their Delta carries no "
                "reliable direction and must be dropped upstream by the "
                "load-time clamp_min_absdiff filter (load_edge_pools). Their "
                "presence means the filter was not applied — check "
                "data.clamp_min_absdiff."
            )
    one_clamped = ci ^ cj
    upper = one_clamped & ((ci & (pampa_i < 0)) | (cj & (pampa_j > 0)))
    lower = one_clamped & ~upper
    return upper, lower


if __name__ == "__main__":
    # Smoke tests. Run as a module — `python -m src.pair_censored_loss` — so the
    # repo root is importable; src.pair_significance_loss imports from here and
    # needs the same invocation.
    INTERIOR_I, INTERIOR_J = torch.tensor([-0.4]), torch.tensor([-0.5])

    # 1. No clamped endpoint -> plain MSE / MAE.
    pred = torch.tensor([0.30, -0.20, 0.50])
    dobs = torch.tensor([0.10, -0.40, 0.55])
    pi = torch.tensor([-0.4, 0.2, 0.7]); pj = torch.tensor([-0.5, 0.6, 0.1])
    plain_mse = torch.nn.functional.mse_loss(pred, dobs).item()
    plain_mae = (pred - dobs).abs().mean().item()
    got_mse = pair_censored_mse(pred, dobs, pi, pj, assert_no_both_clamped=True).item()
    got_mae = pair_censored_mae(pred, dobs, pi, pj, assert_no_both_clamped=True).item()
    assert abs(got_mse - plain_mse) < 1e-7, (got_mse, plain_mse)
    assert abs(got_mae - plain_mae) < 1e-7, (got_mae, plain_mae)
    print(f"uncensored: mse={got_mse:.4f} == plain, mae={got_mae:.4f} == plain  OK")

    # 2. i at the LOWER floor -> Delta_obs is an UPPER bound (true <= obs).
    #    Predicting below obs is free; predicting above is penalized.
    pi_c, pj_c = torch.tensor([-1.0]), torch.tensor([-0.3])
    d_c = torch.tensor([-0.7])                     # -1 - (-0.3)
    below = torch.tensor([-1.2])                   # more extreme -> free
    above = torch.tensor([-0.3])                   # back across the bound -> 0.4^2
    assert pair_censored_mse(below, d_c, pi_c, pj_c, assert_no_both_clamped=True).item() < 1e-9
    assert abs(pair_censored_mse(above, d_c, pi_c, pj_c, assert_no_both_clamped=True).item()
               - 0.4 ** 2) < 1e-6
    print("lower-floor i: below-bound free, above-bound penalized (0.16)  OK")

    # 3. j at the UPPER ceiling -> also an UPPER bound (true <= obs).
    pi_u, pj_u = torch.tensor([0.2]), torch.tensor([1.0])
    d_u = torch.tensor([-0.8])
    up, lo = delta_bound_direction(pi_u, pj_u, assert_no_both_clamped=True)
    assert bool(up.item()) and not bool(lo.item()), (up, lo)
    print("upper-ceiling j: classified as an UPPER bound  OK")

    # 4. Mirror case: j at the lower floor -> LOWER bound (true >= obs).
    pi_m, pj_m = torch.tensor([-0.3]), torch.tensor([-1.0])
    up_m, lo_m = delta_bound_direction(pi_m, pj_m, assert_no_both_clamped=True)
    assert bool(lo_m.item()) and not bool(up_m.item()), (up_m, lo_m)
    d_m = torch.tensor([0.7])
    free_side = torch.tensor([1.2])                # further above -> free
    assert pair_censored_mse(free_side, d_m, pi_m, pj_m, assert_no_both_clamped=True).item() < 1e-9
    print("lower-floor j: mirror LOWER bound, above-bound free  OK")

    # 5. Swap consistency: relabel (i,j)->(j,i). Delta and pred both negate,
    #    the clamp roles exchange; the loss must be unchanged.
    l_ij = pair_censored_mse(above,  d_c, pi_c, pj_c, assert_no_both_clamped=True)
    l_ji = pair_censored_mse(-above, -d_c, pj_c, pi_c, assert_no_both_clamped=True)
    assert l_ij.item() > 0.1, l_ij          # guard: a free-side pred would be vacuous
    assert torch.allclose(l_ij, l_ji), (l_ij, l_ji)
    print(f"swap consistency: loss(i,j)={l_ij.item():.4f} == loss(j,i)={l_ji.item():.4f}  OK")

    # 6. Both-clamped guard fires when on, falls back to uncensored when off.
    pi_b, pj_b = torch.tensor([-1.0]), torch.tensor([1.0])
    try:
        delta_bound_direction(pi_b, pj_b, assert_no_both_clamped=True)
        raise AssertionError("expected ValueError on a both-clamped edge")
    except ValueError as e:
        assert "both-clamped" in str(e).lower() or "BOTH" in str(e), str(e)
    up_b, lo_b = delta_bound_direction(pi_b, pj_b, assert_no_both_clamped=False)
    assert not bool(up_b.item()) and not bool(lo_b.item())
    print("both-clamped guard: fires when on, uncensored fallback when off  OK")

    # 7. Shape mismatch is rejected.
    try:
        pair_censored_mse(pred[:2], dobs, pi, pj, assert_no_both_clamped=True)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        print(f"OK (rejected): {e}")

    print("\nAll pair_censored_loss checks passed.")
