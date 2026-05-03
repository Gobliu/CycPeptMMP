"""MMP-aware loss components.

- ``PairConfidenceBCE``: BCE on ``P_improve = Φ(Δ_pred / sigma)``. Val-only
  reporting; not used for selection. See
  ``docs/design/matched-molecular-pair-validation.md``.
- ``mmp_train_loss``: per-batch combined ``L_pair + λ·L_pep_mse`` for backprop.
- ``mae_train_loss``: per-batch plain MAE, for comparison runs against
  ``mmp_train_loss``.
- ``mmp_eval_loss``: whole-val-pass per-source + prevalence-aggregate metrics
  (calls ``PairConfidenceBCE``). Used for **both** MMP and MAE training paths
  so comparison metrics are identical.
"""

import math
import pathlib
import sys

# Allow direct execution: `python src/mmp_loss.py`.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import torch

from src.mmp_loader import SOURCE_NAMES


class PairConfidenceBCE:
    """BCE calibration on the pair-direction confidence call.

    For each within-source pair ``(A, B)`` the model's confidence that B is
    more permeable than A is

        ``P_improve = Φ(Δ_pred / sigma)``,    Δ_pred = ŷ_B − ŷ_A.

    Comparing to the ground-truth indicator ``z = 1[Δ_true > 0]`` yields a
    binary cross-entropy that measures sign-and-confidence agreement.

    Parameters
    ----------
    sigma : float
        Scale factor in ``Φ(Δ / sigma)``. Match the units of the predictions:
        - ``sigma = 0.26`` for raw PAMPA log-units (validation doc).
        - ``sigma = 0.13`` for ``[-1, 1]``-scaled targets (the scaled range
          is half the raw ``[-8, -4]`` range, so ``0.26 / 2``).

    Notes
    -----
    Uses ``torch.erf`` for the Gaussian CDF via the identity
    ``Φ(x) = 0.5 (1 + erf(x / √2))``. Probabilities are clamped to
    ``[EPS, 1 − EPS]`` before ``log`` to avoid ``−inf`` at saturation.
    """

    EPS = 1e-7

    def __init__(self, sigma: float):
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}.")
        self._sigma = float(sigma)
        self._sqrt2 = math.sqrt(2.0)

    def __call__(
        self,
        delta_pred: torch.Tensor,
        delta_true: torch.Tensor,
    ) -> torch.Tensor:
        """Mean BCE over a flat tensor of pair residuals.

        Parameters
        ----------
        delta_pred : (P,) FloatTensor — predicted pair differences ŷ_B − ŷ_A.
        delta_true : (P,) FloatTensor — true pair differences y_B − y_A.

        Returns
        -------
        scalar Tensor — mean BCE.
        """
        if delta_pred.shape != delta_true.shape:
            raise ValueError(
                f"shape mismatch: delta_pred {tuple(delta_pred.shape)} vs "
                f"delta_true {tuple(delta_true.shape)}"
            )
        if delta_pred.numel() == 0:
            raise ValueError("delta_pred is empty; need at least one pair.")
        p_improve = 0.5 * (1.0 + torch.erf(delta_pred / (self._sigma * self._sqrt2)))
        p_improve = p_improve.clamp(self.EPS, 1.0 - self.EPS)
        z = (delta_true > 0).to(delta_pred.dtype)
        return -(z * p_improve.log() + (1.0 - z) * (1.0 - p_improve).log()).mean()

    @property
    def sigma(self) -> float:
        return self._sigma


# -----------------------------------------------------------------------------
# Train-time losses (per-batch, returns dict for backprop + logging)
# -----------------------------------------------------------------------------

def mmp_train_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    source: list[str],
    loss_weight: torch.Tensor,
    lambda_pep_mse: float,
) -> dict[str, torch.Tensor]:
    """Combined MMP train loss for one batch.

    ``L = L_pair + lambda_pep_mse · L_pep_mse`` where

    - ``L_pair`` is the mean over within-source within-batch pairs of
      ``(Δ_pred − Δ_true)²``.
    - ``L_pep_mse`` is the prevalence-weighted mean of ``(pred − target)²`` using
      the per-peptide ``loss_weight`` set at loader init.

    Parameters
    ----------
    pred : (B,) or (B, 1) Tensor — model outputs in scaled label space.
    target : same shape — ground-truth labels (also scaled).
    source : list of length B — per-peptide source name (e.g. ``"Townsend"``).
    loss_weight : (B,) Tensor — per-peptide weight ``w_i`` for ``L_pep_mse``.
    lambda_pep_mse : scalar — weight on ``L_pep_mse`` in the combined loss.

    Returns
    -------
    {"loss": scalar (for backprop), "l_pair": scalar, "l_pep_mse": scalar}
    """
    pred = pred.flatten()
    target = target.flatten()
    loss_weight = loss_weight.flatten()
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs target {target.shape}")
    if pred.shape[0] != len(source):
        raise ValueError(
            f"length mismatch: {pred.shape[0]} preds vs {len(source)} sources"
        )
    if pred.shape != loss_weight.shape:
        raise ValueError(
            f"shape mismatch: pred {pred.shape} vs loss_weight {loss_weight.shape}"
        )

    # L_pair: same-source mask, upper triangular (i < j).
    src_to_idx = {s: i for i, s in enumerate(SOURCE_NAMES)}
    src_idx = torch.tensor(
        [src_to_idx[s] for s in source], device=pred.device, dtype=torch.long,
    )
    same_source = src_idx[:, None] == src_idx[None, :]
    upper_tri = torch.triu(
        torch.ones_like(same_source, dtype=torch.bool), diagonal=1,
    )
    pair_mask = same_source & upper_tri
    if not pair_mask.any():
        raise ValueError(
            "No same-source pairs in batch — check sampler config and source labels."
        )
    delta_pred = pred[:, None] - pred[None, :]
    delta_true = target[:, None] - target[None, :]
    l_pair = ((delta_pred - delta_true) ** 2)[pair_mask].mean()

    # L_pep_mse: prevalence-weighted mean of squared residuals.
    l_pep_mse = (loss_weight * (pred - target).pow(2)).sum() / loss_weight.sum()

    loss = l_pair + lambda_pep_mse * l_pep_mse
    return {"loss": loss, "l_pair": l_pair, "l_pep_mse": l_pep_mse}


def mae_train_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Plain MAE per-batch loss for comparison runs.

    ``L = mean(|pred − target|)``

    Ignores ``source`` and ``loss_weight``; every peptide contributes equally.
    Returned dict matches ``mmp_train_loss`` shape so the trainer can
    dispatch on a config flag without changing logging glue.
    """
    pred = pred.flatten()
    target = target.flatten()
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs target {target.shape}")
    loss = (pred - target).abs().mean()
    return {"loss": loss}


# -----------------------------------------------------------------------------
# Eval loss (whole val/test pass, per-source + prevalence-aggregate)
# -----------------------------------------------------------------------------

def mmp_eval_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    sources: list[str],
    n_s_val: dict[str, int],
    bce: PairConfidenceBCE,
) -> dict:
    """Whole-pass MMP evaluation metrics.

    Used for both MMP-trained and MAE-trained models so comparison numbers
    are computed identically.

    Parameters
    ----------
    preds : (N,) Tensor — predictions accumulated over the full val/test pass.
    targets : (N,) Tensor — corresponding ground-truth labels.
    sources : list of length N — per-peptide source name.
    n_s_val : dict[source -> count] — per-source val/test sizes (from loader).
    bce : ``PairConfidenceBCE`` — pre-constructed with the right sigma.

    Returns
    -------
    {
        "l_pair_per_src": {source: float},
        "l_pep_mse_per_src":  {source: float},
        "bce_per_src":    {source: float},
        "l_pair_agg":     prevalence-weighted scalar,
        "l_pep_mse_agg":      prevalence-weighted scalar,
        "bce_agg":        prevalence-weighted scalar,
    }
    """
    preds = preds.flatten().detach().cpu()
    targets = targets.flatten().detach().cpu()
    if preds.shape != targets.shape:
        raise ValueError(f"shape mismatch: preds {preds.shape} vs targets {targets.shape}")
    if preds.shape[0] != len(sources):
        raise ValueError(
            f"length mismatch: {preds.shape[0]} preds vs {len(sources)} sources"
        )

    l_pair_per_src: dict[str, float] = {}
    l_pep_mse_per_src:  dict[str, float] = {}
    bce_per_src:    dict[str, float] = {}

    # Sources with zero peptides in the eval pool (e.g. eval_sources
    # filter excluded them) are silently skipped. Raise only when a
    # source has 1 peptide — that's an undersized pool, not a filter.
    for s in SOURCE_NAMES:
        idx = [i for i, sr in enumerate(sources) if sr == s]
        if len(idx) == 0:
            continue
        if len(idx) == 1:
            raise ValueError(
                f"Source '{s}' has 1 peptide in pool; need 0 (filtered) or ≥ 2 (pairable)."
            )
        idx_t = torch.tensor(idx)
        p = preds[idx_t]
        y = targets[idx_t]

        l_pep_mse_per_src[s] = ((p - y) ** 2).mean().item()

        delta_p = p[:, None] - p[None, :]
        delta_y = y[:, None] - y[None, :]
        triu = torch.triu(torch.ones_like(delta_p, dtype=torch.bool), diagonal=1)
        delta_p_pairs = delta_p[triu]
        delta_y_pairs = delta_y[triu]
        l_pair_per_src[s] = ((delta_p_pairs - delta_y_pairs) ** 2).mean().item()
        bce_per_src[s] = bce(delta_p_pairs, delta_y_pairs).item()

    present_sources = list(l_pair_per_src.keys())
    n_total = sum(n_s_val[s] for s in present_sources)
    if n_total == 0:
        raise ValueError("No eval peptides in any source.")
    def _aggregate(per_src: dict[str, float]) -> float:
        return sum((n_s_val[s] / n_total) * per_src[s] for s in present_sources)

    return {
        "l_pair_per_src": l_pair_per_src,
        "l_pep_mse_per_src":  l_pep_mse_per_src,
        "bce_per_src":    bce_per_src,
        "l_pair_agg":     _aggregate(l_pair_per_src),
        "l_pep_mse_agg":      _aggregate(l_pep_mse_per_src),
        "bce_agg":        _aggregate(bce_per_src),
    }


if __name__ == "__main__":
    # Smoke tests
    bce = PairConfidenceBCE(sigma=0.13)
    print(f"sigma = {bce.sigma}")

    # 1. Perfect prediction (Δ_pred = Δ_true): BCE should be small.
    delta = torch.tensor([1.0, -1.0, 0.5, -0.5, 0.05, -0.05])
    bce_perfect = bce(delta, delta).item()
    print(f"BCE(perfect prediction): {bce_perfect:.4f}")

    # 2. Wrong sign on every pair: BCE should be much higher.
    bce_wrong = bce(delta, -delta).item()
    print(f"BCE(opposite direction):  {bce_wrong:.4f}")
    assert bce_wrong > bce_perfect, "Wrong predictions should give higher BCE."

    # 3. Uninformative prediction (Δ_pred = 0 → P_improve = 0.5).
    #    BCE should be ≈ log(2) regardless of true labels.
    flat  = torch.zeros(100)
    truth = torch.tensor([1.0] * 50 + [-1.0] * 50)
    bce_uninformative = bce(flat, truth).item()
    print(f"BCE(Δ_pred = 0, mixed truth): {bce_uninformative:.4f} "
          f"(expected ≈ {math.log(2):.4f})")
    assert abs(bce_uninformative - math.log(2)) < 1e-3

    # 4. Sigma validation
    try:
        PairConfidenceBCE(sigma=0.0)
    except ValueError as e:
        print(f"OK (rejects sigma=0): {e}")

    # 5. Empty input rejection
    try:
        bce(torch.tensor([]), torch.tensor([]))
    except ValueError as e:
        print(f"OK (rejects empty input): {e}")

    print("\nAll PairConfidenceBCE checks passed.")

    # ---------------------------------------------------------------- mmp_train_loss
    print("\n--- mmp_train_loss ---")
    torch.manual_seed(0)
    B = 28
    sources = (["Townsend"] * 8 + ["Kelly"] * 8 + ["Furukawa"] * 8 + ["Wang"] * 4)
    pred = torch.randn(B)
    target = torch.randn(B)
    loss_weight = torch.tensor(
        [296.0] * 8 + [139.5] * 8 + [69.0] * 8 + [24.0] * 4, dtype=torch.float32,
    )
    out = mmp_train_loss(pred, target, sources, loss_weight, lambda_pep_mse=0.05)
    print(f"loss = {out['loss'].item():.4f}, "
          f"l_pair = {out['l_pair'].item():.4f}, "
          f"l_pep_mse = {out['l_pep_mse'].item():.4f}")
    # combined = l_pair + λ·l_pep_mse
    expected = out["l_pair"].item() + 0.05 * out["l_pep_mse"].item()
    assert abs(out["loss"].item() - expected) < 1e-5

    # Perfect predictions (pred = target): both terms zero.
    out_perfect = mmp_train_loss(target, target, sources, loss_weight, lambda_pep_mse=0.05)
    assert out_perfect["loss"].item() < 1e-7
    print(f"loss(perfect) = {out_perfect['loss'].item():.2e} (≈ 0)")

    # Constant offset (pred = target + c): l_pair = 0, l_pep_mse = c² (independent of c sign).
    c = 0.3
    out_offset = mmp_train_loss(target + c, target, sources, loss_weight, lambda_pep_mse=0.05)
    assert out_offset["l_pair"].item() < 1e-7
    assert abs(out_offset["l_pep_mse"].item() - c * c) < 1e-5
    print(f"loss(uniform offset c={c}): l_pair={out_offset['l_pair'].item():.2e} (≈ 0), "
          f"l_pep_mse={out_offset['l_pep_mse'].item():.4f} (= c² = {c*c})")

    # ---------------------------------------------------------------- mae_train_loss
    print("\n--- mae_train_loss ---")
    out_mae = mae_train_loss(pred, target)
    expected_mae = (pred - target).abs().mean().item()
    assert abs(out_mae["loss"].item() - expected_mae) < 1e-7
    print(f"loss = {out_mae['loss'].item():.4f}")

    # ---------------------------------------------------------------- mmp_eval_loss
    print("\n--- mmp_eval_loss ---")
    n_s_val = {"Townsend": 296, "Kelly": 140, "Furukawa": 68, "Wang": 7, "Naylor": 5}
    val_sources: list[str] = []
    for s, n in n_s_val.items():
        val_sources.extend([s] * n)
    val_targets = torch.randn(sum(n_s_val.values()))
    val_preds = val_targets + 0.1 * torch.randn_like(val_targets)
    metrics = mmp_eval_loss(val_preds, val_targets, val_sources, n_s_val, bce)
    print(f"l_pair_per_src: { {s: round(v, 4) for s, v in metrics['l_pair_per_src'].items()} }")
    print(f"l_pep_mse_per_src:  { {s: round(v, 4) for s, v in metrics['l_pep_mse_per_src'].items()} }")
    print(f"bce_per_src:    { {s: round(v, 4) for s, v in metrics['bce_per_src'].items()} }")
    print(f"l_pair_agg = {metrics['l_pair_agg']:.4f}, "
          f"l_pep_mse_agg = {metrics['l_pep_mse_agg']:.4f}, "
          f"bce_agg = {metrics['bce_agg']:.4f}")

    # Aggregate must equal sum_s (n_s/N) * per_src[s].
    n_total = sum(n_s_val.values())
    expected_l_pair_agg = sum(
        (n_s_val[s] / n_total) * metrics["l_pair_per_src"][s] for s in SOURCE_NAMES
    )
    assert abs(metrics["l_pair_agg"] - expected_l_pair_agg) < 1e-7

    # Perfect predictions: all per-source l_pair, l_pep_mse are 0; bce small but nonzero
    # because Δ_pred = Δ_true = 0 for some pairs and clamps may apply.
    metrics_perfect = mmp_eval_loss(val_targets, val_targets, val_sources, n_s_val, bce)
    assert all(v < 1e-7 for v in metrics_perfect["l_pair_per_src"].values())
    assert all(v < 1e-7 for v in metrics_perfect["l_pep_mse_per_src"].values())
    print(f"l_pair_agg(perfect) = {metrics_perfect['l_pair_agg']:.2e}, "
          f"l_pep_mse_agg(perfect) = {metrics_perfect['l_pep_mse_agg']:.2e}")

    print("\nAll loss-function checks passed.")
