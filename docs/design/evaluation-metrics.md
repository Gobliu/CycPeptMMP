# Evaluation metrics for permeability prediction

Two parallel metric suites — one for per-peptide y (PAMPA_norm) and one
for pair-level Delta_y — using the **same three metrics** in both:
MAE, Spearman, PR-AUC. F1 is intentionally dropped, see §4 for why.

The metrics live in `src/performance_metrics.py` and are imported from
notebooks. The y-level suite is used for both Single predictions
(direct from `main_infer_single.py` outputs) and Pair-derived per-peptide
predictions (after running `delta_y_to_y` on the saved pair predictions).

---

## 1. The three metrics

```
MAE       --  absolute magnitude error                  (threshold-free)
Spearman  --  rank correlation between pred and truth   (threshold-free)
PR-AUC    --  precision-recall area, top-K minority-class quality
              (uses one cutoff for positive-class definition; integrates
              over all score thresholds)
```

When to read each:

```
MAE       :  "if I trust the model's predicted number, how off will I be?"
              Drug-discovery use: estimating absolute permeability (y) or
              absolute permeability change (Delta_y) after a modification.

Spearman  :  "if I rank candidates by score, is the ordering right?"
              Drug-discovery use: prioritising top-K modifications to
              synthesise. Threshold-free.

PR-AUC    :  "if I pick the top-K predicted positives, what fraction are
              truly positive?"
              Drug-discovery use: minimising wasted synthesis on
              false-positive picks. PR-AUC is the right ranking metric
              for the minority (positive) class.
```

---

## 2. y-level (per-peptide) protocol

Inputs: `y_pred`, `y_true` per peptide.

```
MAE        =  mean( | y_pred - y_true | )
Spearman   =  spearmanr(y_pred, y_true)
PR-AUC     :  label = (y_true > 0)          -- high-permeability class
              score = y_pred                -- signed, no transform
              AP    = average_precision_score(label, score)
```

The cutoff is **0 on PAMPA_norm**. PAMPA_norm is centered such that
0 splits low- from high-permeability peptides, so `y_true > 0` is a
natural definition of the positive (high-permeability) class.

No re-orientation is applied: the score `y_pred` keeps its native sign.
A peptide with predicted y = -1.5 (low confidence in being high-perm)
ranks at the bottom of the precision-recall sweep, which is correct.

---

## 3. Delta_y-level (pair) protocol

Inputs: `Delta_pred`, `Delta_true` per pair edge.

```
MAE        =  mean( | Delta_pred - Delta_true | )
Spearman   =  spearmanr(Delta_pred, Delta_true)        # signed, no abs
PR-AUC     :  step 1 -- re-orient: flip every row with Delta_true < 0
                        (negate both Delta_pred and Delta_true). After
                        this step all directional pairs sit on the +-side.
              step 2 -- label = ( Delta_true_corrected > tau )
                                              -- directional class
              step 3 -- score = Delta_pred_corrected
              step 4 -- AP    = average_precision_score(label, score)
```

The cutoff is `tau = 0.43` log10 P_app (see §5).

**Why re-orient.** With signed Delta_pred as the score, sign errors
(predicting POS where true is NEG or vice versa) land below zero and
rank at the bottom of the AP sweep — they're correctly penalised. Using
|Delta_pred| as the score (an obvious-looking alternative) would rank
sign-flipped predictions just as high as sign-correct ones — wrong, for
a directional-detection task.

Under perfect swap-symmetry (which the model is trained for via swap
augmentation), the PR-AUC computed on the canonical-orientation rows is
representative; doubling the edge set by adding (j, i) reverse rows
gives the same number in expectation.

---

## 4. Why F1 is dropped

F1 evaluates classification at a single score threshold. In the older
F1 formulation the score was `|Delta_pred|` and the cut was at tau.

Drawbacks:

1. **Pinned to one threshold.** Small magnitude shifts in `|Delta_pred|`
   (e.g. a systematic -0.03 under-prediction) can flip many borderline
   predictions across the tau boundary, sharply changing F1 without
   reflecting a real ranking-quality change.

2. **Subsumed by PR-AUC.** The precision-recall curve sweeps across
   all score thresholds and integrates the area; F1 picks one point on
   that curve. PR-AUC captures the same information with less threshold
   brittleness.

3. **F1 conflates two failure modes**: bad ranking AND bad calibration.
   PR-AUC + MAE separates them — PR-AUC measures ranking, MAE measures
   calibration.

PR-AUC also handles the sign-error case correctly (§3), while F1 on
`|Delta_pred|` does not.

We don't report F1 in the new pipeline. Historical experiment docs
contain F1 columns as sanity-check side metrics next to ranking
metrics; new sweeps don't.

---

## 5. Why R² is not reported

R² (coefficient of determination) is a common regression metric we
deliberately do not include in the suite. Reasons:

1. **Redundant with MAE + Spearman.** R² mixes two failure modes that
   the suite already separates: calibration error (captured by MAE,
   in the target's native units) and ranking error (captured by
   Spearman, threshold-free). A single R² number can drop either
   because the model's predictions are biased OR because their ordering
   is wrong; you can't tell which from R² alone.

2. **Fragile under censored labels.** R² is computed from squared
   residuals against the total variance of `y_true`. PAMPA_norm has
   floor- and ceiling-clipped peptides at the assay detection limits,
   which inflate the residual term and pull R² around. MAE is linear
   in error magnitude and Spearman uses ranks; both degrade gracefully
   on the clipped tails.

3. **Pearson r² confusion.** "R²" gets used in two different senses:
   the coefficient of determination (range `(-∞, 1]`, can be negative
   when the model is worse than the mean predictor) and Pearson r²
   (range `[0, 1]`). Papers don't always say which; the same column
   header can mean different numbers. Avoiding R² avoids the ambiguity.

4. **Not invariant to monotone transforms.** A model that predicts
   `y_pred = a * y_true + b` (perfect ranking, miscalibrated) gets
   Spearman = 1.0 but a poor R². For drug-discovery prioritisation —
   "which candidate next?" — ranking is what matters, and Spearman is
   the right scalar.

If a reviewer specifically asks for R², it's a one-line addition via
``sklearn.metrics.r2_score(true, pred)`` and the existing
``compute_metrics_y`` / ``compute_metrics_delta`` bundles can be
extended without affecting the rest of the pipeline.

---

## 6. How tau is chosen (Delta_y only)

`tau = 0.43 log10 P_app`

Calibrated from the empirical distribution of measured `Delta_y_meas`
under "no real effect" conditions:

```
sigma_Delta = 0.336 log10 P_app   (standard deviation of Delta_y_meas
                                   across Kelly's no-effect pair
                                   distribution)

tau   = 1.28 * sigma_Delta         (one-sided 90% CI cut-off, z = 1.28)
      ~= 0.43
```

So a measured `Delta_y` that exceeds +-tau in absolute magnitude is
statistically distinguishable from zero at 90% confidence under the
Kelly measurement-noise model. Anything within `[-tau, +tau]` is HARD
(indistinguishable from no effect).

Principled single-shot calibration, not a tunable hyperparameter.
PR-AUC's dependence on tau is therefore confined to a defensible
analytical choice rather than a free knob.

---

## 7. How the cutoff is chosen for y

`cutoff = 0` on `PAMPA_norm`.

PAMPA_norm is centred so that 0 separates "low-permeability" from
"high-permeability" peptides; values above 0 are membrane-permeable
candidates in the drug-discovery sense. The cutoff is a property of
the target column normalisation (set during CSV preprocessing), not a
tunable knob.

---

## 8. Per-peptide y from Pair predictions

For an Pair-trained model the natural output is `Delta_y` per edge, not
`y` per peptide. To compare Pair against Single on the y-level suite, the
analysis script reconstructs per-peptide `y_pred` via
`src.performance_metrics.delta_y_to_y`:

```
For each query peptide q in val (or test):
  1. Find every train neighbor t with an edge (q, t) in the pair graph
     (the pkl already filtered to dis <= pair_dist_cutoff).
  2. For each neighbor: y_pred(q | t) = y_true(t) + signed_delta(q from t)
     (sign chosen by canonical edge orientation).
  3. y_pred(q) = mean of the per-neighbor estimates.
Peptides with zero train neighbors get y_pred = NaN.
```

The round-trip `y -> Delta -> y` is exact for perfectly-predicted
Delta_y (verified in
`tests/test_performance_metrics.py::test_round_trip_y_to_delta_to_y_is_exact`).
Real-world noise in Delta_pred propagates through linearly; the more
train neighbors a query has, the lower the per-peptide reconstruction
variance.

---

## 9. Cross-references

- `src/performance_metrics.py` -- implementation of all three metrics
  + `y_to_delta_y` / `delta_y_to_y` reconstruction helpers.
- `tests/test_performance_metrics.py` -- 15 pytest cases including
  the y -> Delta -> y round-trip and the sign-flip ranking sanity check.
- `docs/experiment/pampa-clipping-effect-on-pair-graph-training.md`
  -- example of F1 underestimating a ranking improvement that PR-AUC
  catches.
- `docs/publication-readiness-pair-graph.md` -- broader eval protocol
  context.
