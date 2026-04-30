# Matched-molecular-pair validation

Validation strategy for the multi-task pair training defined in
[`matched-molecular-pair-design.md`](matched-molecular-pair-design.md).
Two distinct jobs — model selection (early stopping) and reporting —
are kept separate.

## Early stopping

Use the **same combined loss as training**:

    L_val = L_pair_val + lambda * L_pep_mse_val

Same per-source quotas, same same-source pair mask, same `lambda` as
training; only the data differs (val peptides instead of train
peptides). Selecting on the same loss you optimize gives the cleanest
signal of optimization progress, a fair train-vs-val comparison for
spotting overfitting, and avoids miscalibration from mixing
objectives.

Do not select on a different metric (e.g. BCE on confidence). The
chosen checkpoint will disagree with what the model is actually being
trained to do.

## Reporting

Three numbers, computed on the val set but **not** used for selection.

### `L_pair` (val)

    L_pair_val = mean over (i,j) in P_val of (delta_pred - delta_true)^2

Pair-difference MSE on the same-source val pair mask. Tells you how
accurately the model predicts edit effects.

### `L_pep_mse` (val)

    L_pep_mse_val = mean over i in V of (y_hat_i - y_i)^2

Absolute MSE over val peptides. Tells you whether absolute PAMPA
values are in the right neighbourhood.

### BCE on confidence

    BCE_val = -mean[ z * log(P_improve) + (1 - z) * log(1 - P_improve) ]
    where  P_improve = Phi(delta_pred / 0.26)
           z = 1 if delta_true > 0 else 0

The `0.26` is the standard error of a single pair difference under
replicate-measurement statistics (`sigma_diff = sigma_meas * sqrt(2)`);
see [`noise-floor-derivation.md`](noise-floor-derivation.md) for the
math and the conversion from replicate `E[|D|]` to `sigma_diff`.

Calibration of the chemist-facing direction call. Answers: *"when the
model says molecule B is more permeable than A, how well-calibrated
is that probability?"*

### Why three separate numbers, not the combined loss

The combined loss for early stopping mixes pair and absolute terms by
`lambda`. Reporting them separately shows where the model spends capacity
across an epoch. If `L_pair^val` plateaus while `L_pep_mse^val` keeps
falling (or vice versa), the model is shifting between the two
sub-tasks at a rate the combined number hides.

BCE complements `L_pair` with a calibration view: `L_pair` measures
magnitude error on pair differences; BCE measures sign-and-confidence
agreement. They can diverge — a model that under-predicts magnitudes
(common with MSE training under noisy labels) keeps `L_pair` low but
gets the confidence shape wrong.

### Why BCE is not used for selection

Two issues:

1. **Saturation at large effects.** `delta = 1.0` and `delta = 2.0` both
   give `P ~ 1`, so BCE under-weights exactly the cases where the model
   is most useful.
2. **Drift between selection criterion and training objective.** The
   model is trained on `L_val`, not BCE; using BCE for selection
   introduces a quiet bias between what's optimized and what's
   monitored.

Use BCE as a *report-only* signal that complements the loss numbers.

## Implementation sketch

```python
# Used for selection
val_loss = val_pair_mse + lambda_pep_mse * val_pep_mse

# Reported only — three separate numbers
val_metrics = {
    "L_pair": val_pair_mse,
    "L_pep_mse":  val_pep_mse,
    "BCE":    binary_cross_entropy(p_improve, (delta_true > 0).float()),
}
```

`val_pair_mse` is built with the same same-source within-batch mask as
training (see [`matched-molecular-pair-design.md`](matched-molecular-pair-design.md)
§ Dataloader).

## See also

- [`matched-molecular-pair-design.md`](matched-molecular-pair-design.md) — training loss, gradient, batch composition
- [`source-aware-training-and-eval.md`](source-aware-training-and-eval.md) — per-source reporting and LOSO generalization tests (eval-time, not val-time)
