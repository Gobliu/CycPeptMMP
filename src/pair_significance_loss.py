"""Directional-significance loss for pair training (replaces Delta_y regression).

The pair head no longer predicts Delta_y. It emits an unbounded scalar **logit**
z; the significance is s = sigmoid(z) = P(A is more permeable than B). One pair
yields TWO logits (swap augmentation):

    z_fwd = head(f_A, f_B)  -> s_fwd = P(A > B)
    z_swp = head(f_B, f_A)  -> s_swp = P(B > A)      (ideally s_swp = 1 - s_fwd)

Training uses a **soft** label built from the noise floor, not a hard 1[Delta>0]:

    t = Phi(Delta_obs / SE_diff),   SE_diff = 0.13 (scaled pampa_diff units)

A within-noise Delta pulls t toward 0.5 (we genuinely don't know the direction);
a decisive Delta pushes t toward 0 / 1. The label already carries the noise
model, so BCE on it is the proper (calibrated) fit -- see
docs/design/matched-molecular-pair-validation.md and noise-floor-derivation.md.
Loss is BCE-with-logits (no vanishing gradient at the confident tails, unlike
MSE+sigmoid), swap-augmented against t (fwd) and 1 - t (swp).

Out-range (clamp-vs-interior) censoring
---------------------------------------
For an edge with exactly one endpoint clamped (|PAMPA_norm| == 1) the recorded
Delta_obs is truncated toward 0, so the TRUE Delta is more extreme -> the soft
label is a one-sided BOUND on s, and clamping is monotone through the sigmoid so
a bound on Delta is the same-side bound on s:

  - A at the lower floor (pampa_i == -1) OR B at the upper ceiling (pampa_j == +1)
    -> A less permeable / B more permeable than recorded -> P(A>B) can only be
    LOWER: **upper bound** on s_fwd (true s_fwd <= t). Penalize only when the model
    predicts ABOVE the bound (s_pred > t); predicting even lower is free.
  - the mirror cases give a **lower bound** (penalize only below t).

Because the loader keeps clamp-vs-interior edges only when |Delta_obs| > 0.21
(clamp_min_absdiff), t already sits near the extreme; the free side is the model
being *even more* confident in the clamp direction -- the exact signal single
mode cannot produce (single cannot say a clamped peptide is beyond the floor).
In-range edges (neither clamped) get the full two-sided BCE. Both-clamped edges
are filtered upstream; if one slips through it is treated as in-range (its Delta
is meaningless but it won't appear in practice).

This mirrors the eval-time one-sided hinge in scripts/analyze_delta_censored.py,
carried onto the significance / BCE scale.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_CLAMP = 1.0
_SQRT2 = math.sqrt(2.0)


def soft_significance_label(
    delta_obs: torch.Tensor,
    se_diff: float,
    label_eps: float,
) -> torch.Tensor:
    """t = Phi(delta_obs / se_diff), clamped to [label_eps, 1 - label_eps].

    Phi is the standard-normal CDF. The clamp keeps the near-extreme labels off
    exactly 0 / 1 so BCE logits stay bounded (label smoothing).
    """
    t = 0.5 * (1.0 + torch.erf(delta_obs / (se_diff * _SQRT2)))
    return t.clamp(label_eps, 1.0 - label_eps)


def significance_bce_residual(
    logit: torch.Tensor,
    delta_obs: torch.Tensor,
    pampa_i: torch.Tensor,
    pampa_j: torch.Tensor,
    se_diff: float,
    label_eps: float,
    assert_no_both_clamped: bool,
) -> torch.Tensor:
    """Per-edge BCE-with-logits toward the soft label, one-sided for clamp edges.

    ``logit`` is the head's raw scalar for the (i, j) ordering; s = sigmoid(logit)
    is read as P(i more permeable than j). Returns a per-edge (unreduced) loss.

    ``assert_no_both_clamped``: when True, fast-fail if any edge has BOTH endpoints
    clamped (|PAMPA_norm| == 1). A both-clamped edge carries no reliable direction
    and is dropped by the load-time ``clamp_min_absdiff`` filter, so during training
    none can occur — passing True turns that invariant into a loud error instead of
    the silent two-sided fallback below (a both-clamped edge is not ``one_clamped``,
    so it would be scored as an in-range edge on a meaningless delta). Callers that
    deliberately score unfiltered edges pass False.
    """
    t = soft_significance_label(delta_obs, se_diff, label_eps)
    bce = F.binary_cross_entropy_with_logits(logit, t, reduction="none")

    ci = pampa_i.abs() == _CLAMP
    cj = pampa_j.abs() == _CLAMP
    if assert_no_both_clamped:
        both_clamped = ci & cj
        if bool(both_clamped.any()):
            raise ValueError(
                f"significance_bce_residual: {int(both_clamped.sum())} both-clamped "
                "edge(s) reached the loss (both endpoints |PAMPA_norm| == 1). These "
                "carry no reliable direction and must be dropped upstream by the "
                "load-time clamp_min_absdiff filter (load_edge_pools). Their presence "
                "means the filter was not applied — check data.clamp_min_absdiff."
            )
    one_clamped = ci ^ cj
    # upper bound on s (true s <= t): i at the lower floor, or j at the upper ceiling.
    upper = one_clamped & ((ci & (pampa_i < 0)) | (cj & (pampa_j > 0)))
    lower = one_clamped & ~upper

    s = torch.sigmoid(logit)
    resid = s - t
    # Bound-consistent side is free: for an upper bound predicting BELOW t is
    # free; for a lower bound predicting ABOVE t is free.
    free = (upper & (resid < 0)) | (lower & (resid > 0))
    return torch.where(free, torch.zeros_like(bce), bce)


def pair_significance_loss(
    logit_fwd: torch.Tensor,
    logit_swp: torch.Tensor,
    delta_obs: torch.Tensor,
    pampa_i: torch.Tensor,
    pampa_j: torch.Tensor,
    se_diff: float,
    label_eps: float,
    assert_no_both_clamped: bool,
) -> torch.Tensor:
    """Swap-augmented mean directional-significance BCE.

    fwd is scored against t = Phi(delta_obs / se_diff); swp against 1 - t, which
    is exactly Phi(-delta_obs / se_diff) with the endpoints swapped -- so the swap
    residual passes (-delta_obs, pampa_j, pampa_i). Clamp roles swap with the
    endpoints, keeping the censoring swap-consistent.

    ``assert_no_both_clamped`` is forwarded to both residual calls; see
    ``significance_bce_residual``. The training loop passes True (the loader's
    clamp_min_absdiff filter guarantees no both-clamped edge reaches here).
    """
    r_fwd = significance_bce_residual(
        logit_fwd, delta_obs, pampa_i, pampa_j, se_diff, label_eps,
        assert_no_both_clamped=assert_no_both_clamped,
    )
    r_swp = significance_bce_residual(
        logit_swp, -delta_obs, pampa_j, pampa_i, se_diff, label_eps,
        assert_no_both_clamped=assert_no_both_clamped,
    )
    return 0.5 * (r_fwd.mean() + r_swp.mean())


def combined_confidence(
    logit_fwd: torch.Tensor,
    logit_swp: torch.Tensor,
) -> torch.Tensor:
    """Eval-time P(A more permeable than B), symmetrized over the two orderings.

    Averages the forward score with the complement of the swap score to cancel
    the concat-head's input-order bias: s = 0.5 * (sigmoid(z_fwd) + (1 - sigmoid(z_swp))).
    """
    return 0.5 * (torch.sigmoid(logit_fwd) + (1.0 - torch.sigmoid(logit_swp)))


if __name__ == "__main__":
    SE = 0.13
    EPS = 0.02

    # 1. In-range edge (neither clamped) -> plain two-sided soft-label BCE.
    #    Delta_obs = 0.10 -> t = Phi(0.10/0.13) = Phi(0.769) ~ 0.779.
    logit = torch.tensor([0.4])
    d = torch.tensor([0.10])
    pi, pj = torch.tensor([-0.4]), torch.tensor([-0.5])  # neither at +/-1
    t = soft_significance_label(d, SE, EPS)
    got = significance_bce_residual(logit, d, pi, pj, SE, EPS, assert_no_both_clamped=True)
    want = F.binary_cross_entropy_with_logits(logit, t, reduction="none")
    assert torch.allclose(got, want), (got, want)
    print(f"in-range: t={t.item():.3f}  bce={got.item():.4f} == plain BCE  OK")

    # 2. Lower-clamped i (pampa_i = -1), B interior. |Delta_obs| > 0.21 (filtered).
    #    Delta_obs = -1 - (-0.3) = -0.7 -> t = Phi(-5.38) ~ 0 -> clamped to EPS.
    #    upper bound on s (true s <= t): predicting BELOW t is free, ABOVE penalized.
    pi, pj = torch.tensor([-1.0]), torch.tensor([-0.3])
    d = torch.tensor([-0.7])
    t = soft_significance_label(d, SE, EPS)  # ~ EPS
    z_lower = torch.tensor([-6.0])   # s ~ 0.0025 < t=0.02 -> even more sure A<B -> FREE
    z_higher = torch.tensor([2.0])   # s ~ 0.88 > t -> wrong side -> penalized
    r_lo = significance_bce_residual(z_lower,  d, pi, pj, SE, EPS, assert_no_both_clamped=True)
    r_hi = significance_bce_residual(z_higher, d, pi, pj, SE, EPS, assert_no_both_clamped=True)
    assert r_lo.item() < 1e-9, r_lo
    assert r_hi.item() > 1.0, r_hi
    print(f"lower-clamp: t={t.item():.3f}  below-bound free ({r_lo.item():.2e}), "
          f"above-bound penalized ({r_hi.item():.3f})  OK")

    # 3. Swap symmetry: relabel (A,B)->(B,A). fwd/swp exchange and Delta flips;
    #    the total loss must be identical.
    zf, zs = torch.tensor([-6.0]), torch.tensor([5.0])
    l_ab = pair_significance_loss(zf, zs,  d,        pi, pj, SE, EPS, assert_no_both_clamped=True)
    l_ba = pair_significance_loss(zs, zf, -d,        pj, pi, SE, EPS, assert_no_both_clamped=True)
    assert torch.allclose(l_ab, l_ba), (l_ab, l_ba)
    print(f"swap symmetry: loss(A,B)={l_ab.item():.4f} == loss(B,A)={l_ba.item():.4f}  OK")

    # 4. Combined confidence: consistent logits -> ~ sigmoid(z_fwd).
    zf, zs = torch.tensor([1.5]), torch.tensor([-1.5])   # s_fwd~0.818, s_swp~0.182
    c = combined_confidence(zf, zs)
    assert abs(c.item() - torch.sigmoid(zf).item()) < 1e-6, c
    print(f"combined confidence: {c.item():.4f} (symmetric pair)  OK")

    # 5. Both-clamped guard: an edge with both endpoints at +/-1 must never reach
    #    the loss (the load-time clamp_min_absdiff filter drops it). With the guard
    #    on it fast-fails; with it off it silently falls back to two-sided BCE.
    pi_bc, pj_bc = torch.tensor([-1.0, 1.0]), torch.tensor([-1.0, -1.0])
    z_bc, d_bc = torch.tensor([0.0, 0.0]), torch.tensor([0.0, 2.0])
    try:
        significance_bce_residual(z_bc, d_bc, pi_bc, pj_bc, SE, EPS,
                                  assert_no_both_clamped=True)
        raise AssertionError("expected ValueError on a both-clamped edge")
    except ValueError as e:
        assert "both-clamped" in str(e), str(e)
    r_bc = significance_bce_residual(z_bc, d_bc, pi_bc, pj_bc, SE, EPS,
                                     assert_no_both_clamped=False)
    assert r_bc.shape == z_bc.shape, r_bc.shape   # fallback returns per-edge residual
    print("both-clamped guard: fires when on, two-sided fallback when off  OK")

    print("All pair_significance_loss checks passed.")
