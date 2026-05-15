# PAMPA clipping contamination of pair-graph training

How the PAMPA_norm clipping rule affects pair-graph (pg) vs single-peptide
chemprop (cp) training in opposite ways. Detected empirically as a
magnitude under-prediction bias in pg's Delta_y predictions that scales with
the source's clipping rate.

Run date: 2026-05-13.

---

## 1. The clipping rule

```
PAMPA_norm = clip(0.5 * PAMPA + 3, -1, 1)

  PAMPA_norm = -1  when  raw PAMPA <= -8   (lower clip)
  PAMPA_norm = +1  when  raw PAMPA >= -4   (upper clip)
```

In raw PAMPA (log10 P_app), the active uncapped range is [-8, -4]. Any
peptide measured below -8 (very low permeability) gets censored at -1 in
PAMPA_norm space; anything above -4 (very high permeability) gets censored
at +1. In CycPeptMPDB the lower clip dominates -- ceiling-clipped peptides
are rare.

Per-source clipping rates in the post-WuXi 5-source pool:

```
Source            n       clip @ -1   clip @ +1   total clip%
2015_Wang         62          16          0         25.8%
2020_Townsend   2960         198         15          7.2%
2016_Furukawa    670          47          0          7.0%
2021_Kelly      1396          15          0          1.1%
2018_Naylor       54           0          0          0.0%
```

---

## 2. How clipping affects training -- different mechanism for cp vs pg

### cp (single-peptide regression)

Each peptide contributes one (chemistry, PAMPA_norm) training example.

For a clipped peptide (PAMPA_norm = -1):

```
target y_true = -1   (the value below the true raw PAMPA, censored)
loss          = |y_pred(chemistry) - (-1)|^2
model learns  : chemistry C => -1
```

This trains a correct categorisation: the model learns "chemistry C falls
in the low-permeability bin". The censoring saturates the output but does
not corrupt the loss target for non-clipped peptides. Generalisation to
similar low-permeability chemistry at inference is to predict -1, which is
the correct answer in normed-clipped space.

**Training signal contamination for cp: minimal.** Clipped peptides
contribute correct binned targets.

### pg (pair-graph siamese, predicting Delta_y)

Each pair contributes one (chem_A, chem_B, Delta_y_true) training example.
Delta_y_true is computed from the *already-clipped* PAMPA_norm values.

Three regimes:

```
neither clipped:
  Delta_y_true = y_A - y_B   (correct magnitude, correct sign)

one clipped (say A at -1, B uncapped):
  Delta_y_true = -1 - y_B   (truncated magnitude -- TRUE Delta_y is larger because
                        y_A's raw value is <= -8, but model sees -1)

both clipped (A = B = -1):
  Delta_y_true = 0  (FALSE EQUIVALENCE -- the model is told these two
                chemically distinct peptides have the same permeability,
                even though their raw PAMPAs could differ by 4+ log units
                below the clipping floor)
```

The two pathological regimes inject misleading supervision:

```
both-clipped pairs:   model learns "chemistry A == chemistry B"
one-clipped pairs:    model learns truncated |Delta_y|, biased low

In the multi-source pool:
   neither clipped:  ~88%   <- correct supervision
   one clipped:      ~11.5% <- truncated-magnitude supervision
   both clipped:     ~0.7%  <- false-equivalence supervision
```

**Training signal contamination for pg: substantial.** ~12% of pair edges
have biased Delta_y targets. The model learns to associate "low-permeability
features" with small or zero Delta_y, an artefact that does not match
unclipped truth.

---

## 3. Predicted empirical signature

If clipping during training biases pg's learned Delta_y function downward, the
empirical signature at inference (regardless of where the test peptides
fall) should be:

```
|Delta_y_pred|.mean() < |Delta_y_true|.mean()    (model under-predicts magnitudes)

and this gap should be larger for sources whose training pool was
more affected by clipping (high within-source clipping rate).
```

The mean Delta direction (sign of mean) is a weaker signal -- it depends on
whether clipping is asymmetric (e.g., mostly lower-clip), but the
absolute-magnitude gap is the cleaner diagnostic.

---

## 4. Empirical evidence -- per-source magnitude bias

Source: chemprop2d pg node_uniform on multi-source pool (5 sources,
cutoff=3, 10 splits aggregated). Per-source within-source R2_test pair
predictions.

```
┌──────────────┬──────────┬────────┬───────────────────┬───────────────────┬──────────┐
│ source        │ n pairs  │ clip%  │ |Delta_y_pred| mean    │ |Delta_y_true| mean    │ bias     │
│ (within-src   │ (R2_test)│        │ (model's average  │ (truth's average  │ (|p|-|t|)│
│  R2_test)     │          │        │  abs prediction)  │  abs target)      │          │
├──────────────┼──────────┼────────┼───────────────────┼───────────────────┼──────────┤
│ 2015_Wang     │      242 │ 25.8%  │      0.2222       │      0.3440       │ -0.1218  │
│ 2020_Townsend │  241,851 │  7.2%  │      0.2828       │      0.3327       │ -0.0499  │
│ 2016_Furukawa │  166,624 │  7.0%  │      0.4791       │      0.5284       │ -0.0492  │
│ 2021_Kelly    │   95,691 │  1.1%  │      0.2314       │      0.2767       │ -0.0452  │
│ 2018_Naylor   │    1,086 │  0.0%  │      0.3170       │      0.3703       │ -0.0534  │
└──────────────┴──────────┴────────┴───────────────────┴───────────────────┴──────────┘
```

**Reading the bias column:**

- Every source has a negative bias (-0.045 to -0.053): a baseline
  "regression-to-mean" effect from the pg pooled-training architecture.
  This is not specific to clipping.
- **Wang's bias of -0.122 is 2.4x larger than the next-most-affected
  source** (-0.049). With 26% of Wang peptides clipped, the pg model has
  trained on a much higher fraction of biased-supervision pairs within
  Wang, and the learned Delta_y function under-predicts the magnitude by an
  additional ~0.07 over the baseline.
- Sources with clipping rates 0% to 7% all cluster at -0.045 to -0.053.
  Below ~10% clipping, the contamination is washed out by the bulk of
  correctly-supervised pairs.

The Wang outlier is the empirical fingerprint of the "short delta" /
"false equivalence" training mechanism.

---

## 5. Why cp does not show this bias

For comparison, cp + anchor-truth substitution on the same pool shows
slightly higher MAE on clipped pairs than pg (cp +0.012 to +0.118 MAE on
clipped buckets), but the failure mode is different:

- cp's clipping is per-peptide. The training target is well-defined
  (chemistry => clipped value), and inference at a clipped chemistry
  returns the correct -1.
- pg's clipping is per-pair. The pair-level Delta_y supervision encodes a
  false claim about two chemistries' relative permeability. This false
  claim is what biases the learned function.

cp's pair-MAE at inference suffers because absolute-prediction-then-
subtract accumulates censoring noise across two endpoints, NOT because
training was contaminated.

---

## 6. Implications

1. **For pg target deployment on heavily-clipped sources** (e.g., Wang at
   26%): the model's |Delta_y| predictions are systematically smaller than
   truth. Applications that decide based on Delta_y magnitude (e.g., "did the
   modification increase permeability enough?") will under-detect strong
   modifications.

2. **For sources at typical clipping rates (<= 10%)**: the bias is below
   detection threshold and not a practical concern.

3. **For paper headline claims**: when reporting pg vs cp on a heavily-
   clipped target, the pg side will look worse on uncapped test peptides
   than on clipped ones, because the trained model has internalised the
   clipping-induced "short delta" prior.

---

## 7. Mitigations (untested)

```
A. Filter both-clipped training pairs from pg's R1 pool. Removes the
   most-damaging zero-Delta_y supervision. Pair count loss is small (~0.7%);
   training signal quality on the rest is unchanged.
B. Censored regression loss (Tobit). For clipped endpoints, replace MSE
   with a censored likelihood that treats y = -1 as "y <= -1". Requires
   loss-function modification in both cp and pg trainers; bigger code
   change but addresses the root cause for both.
C. Filter both-clipped + one-clipped pairs entirely. More aggressive;
   loses ~12% of training pairs but removes all clipping-contaminated
   supervision.
```

Option A is the cheapest experiment to validate the mechanism. Expected
effect: pg's per-source bias on Wang drops toward the baseline -0.05.

---

## 8. 10-split validation -- noclip filter (Mitigation A) on multi-source pool

Tests Mitigation A from §7: drop all training pairs where at least one
endpoint is clipped. This removes both the false-equivalence pairs
(both-clipped) and the truncated-magnitude pairs (one-clipped) from pg's
R1 training pool. Per-source drop rates: kelly 2.2%, townsend 13.8%,
furukawa 16.3%, wang 21.3%, naylor 0%. Aggregate drop ~12.5%.

Configuration: chemprop2d backbone, hf=128, node_uniform sampler,
cutoff=3, 500 max epochs, otherwise identical hp to the clip baseline.
Same 10 splits, same R2_test / R3_test pair pools (within-source,
neither_clipped subset only) for a like-for-like evaluation.

Evaluation metrics follow `docs/design/evaluation-metrics.md`: MAE,
Spearman, PR-AUC (tau = 0.43 log10 P_app for PR-AUC positive-class
definition).

**Protocol note — these numbers predate the 2026-05-15 metric refactor.**
The Spearman and PR-AUC columns below are computed on `|Delta_y_pred|`,
not on the signed value used by the current
`src/performance_metrics.py`. To compare against any post-refactor
results, re-run the doc's predictions through the current
`compute_metrics_delta(reorient=True, cutoff=tau)` / signed-Δ Spearman;
the historical values here are kept verbatim as the original record.

### 8.1 Mean +/- std across 10 splits (within-source neither_clipped pairs)

```
R2_test (one endpoint held out)
┌──────────────────┬─────────────────┬─────────────────┬─────────────────┐
│ method            │ MAE              │ Spearman         │ PR-AUC           │
├──────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ cp + anchor-truth │ 0.1278 +/-0.0048 │ 0.6840 +/-0.0151 │ 0.8334 +/-0.0103 │
│ pg chem2d clip    │ 0.1287 +/-0.0033 │ 0.6936 +/-0.0125 │ 0.7945 +/-0.0094 │
│ pg chem2d noclip  │ 0.1146 +/-0.0036 │ 0.7288 +/-0.0098 │ 0.8696 +/-0.0094 │
└──────────────────┴─────────────────┴─────────────────┴─────────────────┘

R3_test (both endpoints held out)
┌──────────────────┬─────────────────┬─────────────────┬─────────────────┐
│ method            │ MAE              │ Spearman         │ PR-AUC           │
├──────────────────┼─────────────────┼─────────────────┼─────────────────┤
│ cp + anchor-truth │ 0.1592 +/-0.0090 │ 0.5853 +/-0.0260 │ 0.7549 +/-0.0203 │
│ pg chem2d clip    │ 0.1578 +/-0.0066 │ 0.6144 +/-0.0173 │ 0.7038 +/-0.0224 │
│ pg chem2d noclip  │ 0.1364 +/-0.0080 │ 0.6571 +/-0.0254 │ 0.8255 +/-0.0224 │
└──────────────────┴─────────────────┴─────────────────┴─────────────────┘
```

pg noclip beats both baselines on the mean of every metric in both
regimes. The cp+anchor vs pg-clip comparison itself flips by metric
(cp+anchor better PR-AUC, pg-clip better Spearman, similar MAE) -- the
clipping contamination on pg-clip is large enough to mask its inherent
ranking advantage. Removing the contamination uncovers it.

### 8.2 Per-split 3-way wins (best method per split-metric-regime cell)

```
                          R2_test                            R3_test
                  ┌────┬────────┬───────┐         ┌────┬────────┬───────┐
                  │MAE │Spearman│PR-AUC │         │MAE │Spearman│PR-AUC │
┌────────────────┼────┼────────┼───────┤         ┼────┼────────┼───────┤
│ cp + anchor     │  0 │   0    │   0   │         │  0 │   0    │   0   │
│ pg chem2d clip  │  0 │   0    │   0   │         │  0 │   0    │   0   │
│ pg chem2d noclip│ 10 │  10    │  10   │         │ 10 │  10    │  10   │
└────────────────┴────┴────────┴───────┘         ┴────┴────────┴───────┘

Per-split totals across both regimes and all three metrics:
  cp + anchor      0 / 60
  pg chem2d clip   0 / 60
  pg chem2d noclip 60 / 60
```

pg noclip wins every split-metric-regime cell. Including the 6 mean
cells from §8.1, the headline is 66/66 for pg noclip in the 3-way
comparison.

### 8.3 Paired t-test (noclip vs each baseline, n=10 splits)

```
R2_test                        diff (noclip - base)     t          p
─────────────────────────────────────────────────────────────────────
MAE,       noclip vs cp+a        -0.0132              -7.13    5.46e-05
MAE,       noclip vs clip        -0.0141             -11.13    1.46e-06
Spearman,  noclip vs cp+a        +0.0448              +7.01    6.27e-05
Spearman,  noclip vs clip        +0.0352              +8.21    1.80e-05
PR-AUC,    noclip vs cp+a        +0.0362             +11.54    1.08e-06
PR-AUC,    noclip vs clip        +0.0751             +13.59    2.65e-07

R3_test                        diff (noclip - base)     t          p
─────────────────────────────────────────────────────────────────────
MAE,       noclip vs cp+a        -0.0228              -9.03    8.34e-06
MAE,       noclip vs clip        -0.0214             -10.02    3.51e-06
Spearman,  noclip vs cp+a        +0.0718              +8.58    1.26e-05
Spearman,  noclip vs clip        +0.0427              +6.15    1.68e-04
PR-AUC,    noclip vs cp+a        +0.0706              +9.29    6.60e-06
PR-AUC,    noclip vs clip        +0.1217             +12.20    6.70e-07
```

All 12 paired comparisons are significant at p < 1e-3. The 60/60
per-split win pattern is already conclusive without a t-test; the
p-values just quantify how far from chance that pattern is.

### 8.4 What this confirms about the clipping mechanism

The §4 evidence was correlational: Wang's |Delta_y| bias was 2.4x larger
than other sources, consistent with its 26% clipping rate. The 10-split
noclip experiment is the causal counterfactual: under identical
chemistry, hyperparameters, sampler, and evaluation pools, removing
clipping-contaminated training pairs improves pg on every metric in
every split.

The improvements span MAE (magnitude calibration -- the under-prediction
bias from §3 is reduced), Spearman (ranking quality), and PR-AUC (top-K
screening on the directional minority class). These are not redundant:
they confirm the contamination was hurting both calibration and
ranking, not just one. The cp baseline is unaffected by clipping in
this regime (cp's clipping is per-peptide and trains correct binned
targets, §2 / §5), which is why cp+anchor sits closer to pg-clip than
to pg-noclip on Spearman: cp lacks the clipping-contamination handicap
but also lacks pg's pair-level ranking inductive bias.

---

## 9. Cross-references

- `docs/data-analysis/csv-prep-pipeline.md` -- PAMPA_norm definition (line 28)
- `docs/data-analysis/length6-sources-summary.md` -- per-source clipping
- `docs/design/evaluation-metrics.md` -- MAE / Spearman / PR-AUC protocol
  and tau = 0.43 derivation used in §8
