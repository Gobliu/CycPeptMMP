# Evaluation metrics for pair-graph permeability prediction

Three metrics, three angles. F1 is intentionally dropped — superseded by
PR-AUC which carries the same information more robustly.

---

## 1. The three metrics

```
MAE       --  absolute magnitude error                       (threshold-free)
Spearman  --  rank correlation between |Delta_y_pred| and |Delta_y_true|  (threshold-free)
PR-AUC    --  precision-recall area, top-K minority-class quality
              (uses tau for positive-class definition; integrates score thresholds)
```

### When to read each

```
MAE       :  "if I trust the model's predicted Delta_y number, how off will I be?"
              Drug-discovery use: estimating absolute permeability change
              after a modification.

Spearman  :  "if I rank candidate modifications by score, is the ordering right?"
              Drug-discovery use: prioritising top-K modifications to synthesise.
              No tau needed.

PR-AUC    :  "if I pick the top-K predicted-directional modifications, what
              fraction are truly directional?"
              Drug-discovery use: minimising wasted synthesis on false-positive
              picks. PR-AUC is the right ranking metric for the minority
              (directional) class.
```

---

## 2. Why F1 is dropped

F1 evaluates classification at a single score threshold. In our setup the
score is |Delta_y_pred| and the classification is "directional vs HARD" at
score >= tau.

Drawbacks:

1. **Pinned to one threshold.** Small magnitude shifts in the model's
   |Delta_y_pred| (e.g. a systematic -0.03 under-prediction) can flip many
   borderline predictions across the tau boundary, sharply changing F1
   without reflecting a real ranking quality change.

2. **Subsumed by PR-AUC.** The precision-recall curve sweeps across all
   score thresholds and integrates the area; F1 picks one point on that
   curve. PR-AUC captures the same information (positive-class ranking
   under a fixed tau for class definition) with less threshold brittleness.

3. **F1 conflates two failure modes**: bad ranking AND bad calibration.
   PR-AUC + MAE separates them: PR-AUC measures ranking, MAE measures
   calibration.

We report F1 only as a sanity-check side metric when comparing to prior
work that used it (the old fair-sweep doc). It is not used as a primary
decision metric.

---

## 3. How tau is chosen

`tau = 0.43 log10 P_app`

This is **not** an arbitrary choice. It comes from the empirical
distribution of measured pair Delta_y under "no real effect" conditions:

```
sigma_Delta = 0.336 log10 P_app   (standard deviation of Delta_y_meas across Kelly's
                            no-effect pair distribution)

tau   = 1.28 * sigma_Delta          (one-sided 90% CI cut-off, z = 1.28)
    ~= 0.43
```

So a measured Delta_y that exceeds ±tau in absolute magnitude is statistically
distinguishable from zero at 90% confidence under the Kelly measurement-
noise model. Anything within [-tau, +tau] is called HARD (indistinguishable
from no effect).

This is a **principled, single-shot calibration**, not a hyperparameter
to tune. PR-AUC's dependence on tau is therefore confined to a defensible
analytical choice rather than a free knob.

Source for the sigma_Delta calibration:
`docs/experiment/mmp-graph-vs-chemprop-fair-hf128-kelly-10splits.md` §3.

---

## 4. Practical reading example (from
   docs/experiment/pampa-clipping-effect-on-pair-graph-training.md)

When we compared chemprop2d pg trained with and without clipping
contamination on splits 0+1, the metric profile across methods looked
like this:

```
                       MAE       Spearman    PR-AUC      F1
cp + anchor            0.128     0.710       0.847       0.753
pg with-clip           0.129     0.721       0.810       0.747
pg noclip              0.118     0.745       0.860       0.765
```

Readings each metric tells:

- **MAE**: noclip wins by ~0.010 — magnitudes are most accurate.
- **Spearman**: noclip wins by ~0.025-0.035 — best ranking quality.
- **PR-AUC**: noclip wins by ~0.013-0.050 — best top-K screening.
- **F1**: noclip wins by ~0.012, but the gap is much smaller than the
  underlying ranking improvement (Spearman / PR-AUC). F1 misses ~20% of
  the noclip advantage because the systematic magnitude under-shift
  (bias = -0.04) pushes some true-directional predictions across the
  tau=0.43 boundary into false negatives. PR-AUC isn't fooled because it
  integrates across the score threshold.

This pattern -- F1 underestimating the improvement that ranking metrics
catch -- is exactly why we treat MAE, Spearman, PR-AUC as the primary
trio.

---

## 5. Cross-references

- `docs/experiment/mmp-graph-vs-chemprop-fair-hf128-kelly-10splits.md`
  -- where sigma_Delta = 0.336 is calibrated for the tau choice
- `docs/experiment/pampa-clipping-effect-on-pair-graph-training.md`
  -- example of F1 underestimating a real ranking improvement
- `docs/publication-readiness-pair-graph.md` §3.4 (Calibration and
  residual analysis) -- broader eval protocol context
