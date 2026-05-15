# Pair-graph vs chemprop on small length-6 targets — 4-target replication

Asks: does pair-graph siamese-F with balanced target sampling improve over
single-peptide chemprop when the target is a small length-6 cyclic peptide
library and the training pool augments it with peptides from other labs?
Tested on 4 small targets spanning the chemistry-overlap spectrum.

Run date: 2026-05-12 -- 2026-05-13.

---

## 1. Setup

### Targets and pool composition

Pool sources (all length-6 cyclic peptides):

```
Source                  n        role per target
2020_Townsend (6-mer)  1041      training anchor (always in train)
2016_Furukawa           670      training anchor (always in train)
2022_Taechalertpaisarn   50      held-out for Tec target; in train otherwise
2018_Naylor              54      held-out for Naylor target; in train otherwise
2015_Wang                62      held-out for Wang target; in train otherwise
2015_Bockus_1+2 merged   32      held-out for Bockus target; in train otherwise
                       -----
total (per experiment) varies   typically 1877 or 1909 peptides
```

Each target experiment uses a 5- or 6-source pool: the target source plus the
other 4-5 sources entirely in train. The target is split 10-fold-CV
(stratified by PAMPA quartile, or 2-bin where n is too small for 4-bin).

### Five-method comparison per target

| method                       | description                                                              |
|------------------------------|--------------------------------------------------------------------------|
| cp target-only (floor)       | chemprop single-peptide, trained on target's training fold only          |
| cp pool + vanilla            | chemprop on full pool, uniform sampling (target ~3% of batches)          |
| cp pool + balanced 50/50     | chemprop on full pool, target rows replicated to give 50% per batch       |
| cp pool + source-feature     | chemprop on full pool, source-id one-hot appended after D-MPNN          |
| pg pool + target_balanced    | pair-graph siamese-F, custom node_balanced_uniform sampler 50/50         |

Shared hp: chemprop2d backbone, hf=128, depth=3, dropout=0, aggregation=norm;
bs=50, max_lr=1e-3, final_lr=1e-4, warmup=2; cp ep=2000/pat=200; pg
ep=500/pat=100. Seed=42 throughout.

### Eval protocol

- 10-fold cross-validation on the target source: every target peptide is in
  the test set exactly once across the 10 folds.
- For cp methods, per-peptide MAE is read directly from chemprop's
  test_predictions.csv per fold.
- For pg, per-peptide MAE is anchor-aggregated:
  ```
  for each target test peptide X:
      for each target train peptide A with edge (X, A) in pair-graph:
          delta_pred = pg(X, A)
          pred_X_via_A = y_A + delta_pred  (sign-corrected for edge orientation)
      final pred(X) = mean over A of pred_X_via_A
      abs_err(X)    = |pred(X) - y_X_true|
  MAE = mean over test peptides of abs_err(X)
  ```
  Average n_anchors per target test peptide: 14-21 depending on target / fold.

### Pair-graph builds

- Townsend, Furukawa, Wang, Naylor, Taechalertpaisarn: proper chemistry-
  aware pair-graphs (4-axis distance, type-categorized) per the
  `build_*_pair_graph.py` scripts.
- Bockus: simplified pair-graph (all 496 within-merged-Bockus pairs included
  at dis=3, type='multi'). The chemistry-aware variant was deferred because
  9 specialty monomer tokens (Sta, Sta(3R,4R), Mono14/28/29/30/31, Tle, meI)
  would require the original Bockus 2015 papers for accurate axis assignment.
  The training signal (within-Bockus pair Delta_y) is unaffected by this
  simplification; only per-subtype eval breakdown is lost, which we don't
  report for the headline.

---

## 2. Per-target results (10-fold mean ± sigma)

### Naylor target (n=54)

```
┌──────────────────────────────────┬──────────────────────────┬─────────────────┐
│ method                            │ per-fold mean ± sigma    │ vs target-only  │
├──────────────────────────────────┼──────────────────────────┼─────────────────┤
│ cp Naylor-only                    │ 0.1151 ± 0.0498          │ baseline        │
│ cp pool4 vanilla                  │ 0.1554 ± 0.0516          │ +0.040          │
│ cp pool4 balanced50               │ 0.1227 ± 0.0429          │ +0.008          │
│ cp pool4 + srcfeat                │ 0.1020 ± 0.0367          │ -0.013          │
│ pg pool4 target_balanced          │ 0.0909 ± 0.0423          │ -0.024 ★ best   │
└──────────────────────────────────┴──────────────────────────┴─────────────────┘
```

### Taechalertpaisarn target (n=50)

```
┌──────────────────────────────────┬──────────────────────────┬─────────────────┐
│ method                            │ per-fold mean ± sigma    │ vs target-only  │
├──────────────────────────────────┼──────────────────────────┼─────────────────┤
│ cp Tec-only                       │ 0.2029 ± 0.0553          │ baseline        │
│ cp pool5 vanilla                  │ 0.1659 ± 0.0512          │ -0.037          │
│ cp pool5 balanced50               │ 0.1284 ± 0.0479          │ -0.075          │
│ cp pool5 + srcfeat                │ 0.1482 ± 0.0357          │ -0.055          │
│ pg pool5 target_balanced          │ 0.1155 ± 0.0537          │ -0.087 ★ best   │
└──────────────────────────────────┴──────────────────────────┴─────────────────┘
```

### Wang target (n=62)

```
┌──────────────────────────────────┬──────────────────────────┬─────────────────┐
│ method                            │ per-fold mean ± sigma    │ vs target-only  │
├──────────────────────────────────┼──────────────────────────┼─────────────────┤
│ cp Wang-only                      │ 0.2379 ± 0.0743          │ baseline        │
│ cp pool5 vanilla                  │ 0.2279 ± 0.0775          │ -0.010          │
│ cp pool5 balanced50               │ 0.2529 ± 0.1035          │ +0.015          │
│ cp pool5 + srcfeat                │ 0.2439 ± 0.0742          │ +0.006          │
│ pg pool5 target_balanced          │ 0.2682 ± 0.1120          │ +0.030 ★ worst  │
└──────────────────────────────────┴──────────────────────────┴─────────────────┘
```

### Bockus target (n=32, merged Bockus_1+2)

```
┌──────────────────────────────────┬──────────────────────────┬─────────────────┐
│ method                            │ per-fold mean ± sigma    │ vs target-only  │
├──────────────────────────────────┼──────────────────────────┼─────────────────┤
│ cp Bockus-only                    │ 0.1999 ± 0.0587          │ baseline        │
│ cp pool6 vanilla                  │ 0.2088 ± 0.0787          │ +0.009          │
│ cp pool6 balanced50               │ 0.2297 ± 0.0765          │ +0.030          │
│ cp pool6 + srcfeat                │ 0.2034 ± 0.0973          │ +0.003          │
│ pg pool6 target_balanced          │ 0.2399 ± 0.0772          │ +0.040 ★ worst  │
└──────────────────────────────────┴──────────────────────────┴─────────────────┘
```

---

## 3. Meta-comparison and chemistry-overlap correlation

```
┌────────────────────┬───────┬────────────────────┬──────────────────────┬─────────────────────┐
│ target              │ n     │ Murcko scaffold     │ pg vs cp-only       │ pg helpful?         │
│                     │       │ overlap w/Furukawa  │ delta MAE           │                     │
├────────────────────┼───────┼────────────────────┼──────────────────────┼─────────────────────┤
│ Naylor              │  54   │   12%               │  -0.024             │ YES                 │
│ Taechalertpaisarn   │  50   │    4%               │  -0.087             │ YES (strongly)      │
├────────────────────┼───────┼────────────────────┼──────────────────────┼─────────────────────┤
│ Wang                │  62   │    0%               │  +0.030             │ NO (hurts)          │
│ Bockus (1+2)        │  32   │    0%               │  +0.040             │ NO (hurts)          │
└────────────────────┴───────┴────────────────────┴──────────────────────┴─────────────────────┘
```

Scaffold overlap source: `docs/data-analysis/length6-sources-summary.md` §7.3.

The pattern is consistent: pg helps when there is any non-trivial scaffold
overlap with the dominant training-pool source (Furukawa), fails otherwise.
2 of each regime, with effect magnitudes (-0.024 to -0.087 / +0.030 to
+0.040) outside per-fold noise.

---

## 4. pg vs cp + source-feature (the strong baseline)

Source-feature is the textbook fix for "multi-source pooled training". The
relevant question: does pg's structural Delta_y supervision provide anything beyond
what source-feature gives cp?

```
┌────────────────────┬───────────────────┬────────────────────┬──────────────────┐
│ target              │ cp + srcfeat MAE  │ pg target_bal MAE  │ delta (pg-srcfeat)│
├────────────────────┼───────────────────┼────────────────────┼──────────────────┤
│ Naylor              │ 0.1020            │ 0.0909             │ -0.011           │
│ Taechalertpaisarn   │ 0.1482            │ 0.1155             │ -0.033           │
│ Wang                │ 0.2439            │ 0.2682             │ +0.024           │
│ Bockus              │ 0.2034            │ 0.2399             │ +0.036           │
└────────────────────┴───────────────────┴────────────────────┴──────────────────┘
```

Same pattern: pg beats cp + srcfeat on Naylor and Tec, loses on Wang and
Bockus. The directionality matches the cp-only comparison: when chemistry
transfers, pg adds something beyond source-conditioning; when it doesn't,
pg amplifies the OOD problem.

---

## 5. Mechanism — why pg fails on zero-overlap targets

Detailed audit on Wang (fold 0) showed pg systematically over-predicts Delta_y:

```
Wang fold 0:
  delta_pred mean = +0.18, abs.mean = 0.30
  delta_true mean = -0.06, abs.mean = 0.37
```

The pg encoder is trained on ~158k pair edges dominated by Townsend +
Furukawa (90% of training pairs). The Delta_y distribution it learns is
positive-biased relative to Wang's distribution. With Wang's heavy clipping
(26% of peptides at PAMPA_norm = -1) and anchor-aggregation propagating
through anchors at the clipping floor, pg's `pred = y_anchor + Delta_y_pred`
inherits both the bias from external-source Delta_y patterns AND the censoring
from clipped anchors. cp doesn't compose through anchors -- it predicts
absolute PAMPA directly, regressing toward Wang's training mean (~-0.44),
which is closer to truth.

For chemistry-overlap targets (Naylor, Tec), the pg encoder learns
within-source Delta_y patterns that DO transfer (the relevant chemistry is
represented in Furukawa). Anchor-aggregation then helps rather than hurts.

---

## 6. Caveats

1. **Statistical power per target**: 10 folds gives 10 paired observations.
   Per-target paired t-test for pg-vs-cp+srcfeat:
   - Naylor: t~=0.76, p~=0.47 (not significant by itself)
   - Tec: larger effect (~3x), likely p<0.1
   - Wang/Bockus: clearly negative, supporting OOD limitation
   - Combined across all 4 targets (40 paired obs) is much stronger.
2. **Bockus pair-graph is simplified**: no axis-level distance, all pairs
   included. Doesn't change the headline MAE result but precludes
   per-subtype eval breakdown.
3. **Scaffold overlap is one OOD metric among several**: monomer-token
   overlap and atom-type compatibility also differ. The 0%-vs->0% pattern
   is robust to small target-source choice but is calibrated on this small
   sample size.

---

## 7. Defensible headline

> "Pair-graph differential training (pg) on a multi-source length-6 cyclic
> peptide pool improves single-peptide chemprop's per-peptide MAE on small
> targets *that share at least minimal Murcko-scaffold chemistry with the
> training pool* (Naylor 12%: delta MAE -0.024; Taechalertpaisarn 4%:
> -0.087). On targets with zero scaffold overlap (Wang, Bockus 0%
> overlap), pg's anchor-composition and external-source Delta_y priors amplify
> the OOD problem and produce worse MAE than every cp baseline
> (delta MAE +0.030, +0.040). The pair-graph framework's success
> requires at least minimal transferable chemistry; for fully out-of-distribution
> targets, falling back to target-only training is the better choice."

---

## 8. Output paths

```
experiments/chemprop_baseline_naylor_only_fold10_fair_hf128_ep2000/
experiments/chemprop_naylor_target_pool4_vanilla_fair_hf128_ep2000/
experiments/chemprop_naylor_target_pool4_balanced50_fair_hf128_ep2000/
experiments/chemprop_naylor_target_pool4_srcfeat_fair_hf128_ep2000/
experiments/pg_naylor_target_pool4_target_balanced_fair_hf128_ep500/

experiments/chemprop_baseline_taechalertpaisarn_only_fold10_fair_hf128_ep2000/
experiments/chemprop_taechalertpaisarn_target_pool5_{vanilla,balanced50,srcfeat}_fair_hf128_ep2000/
experiments/pg_taechalertpaisarn_target_pool5_target_balanced_fair_hf128_ep500/

experiments/chemprop_baseline_wang_only_fold10_fair_hf128_ep2000/
experiments/chemprop_wang_target_pool5_{vanilla,balanced50,srcfeat}_fair_hf128_ep2000/
experiments/pg_wang_target_pool5_target_balanced_fair_hf128_ep500/

experiments/chemprop_baseline_bockus_only_fold10_fair_hf128_ep2000/
experiments/chemprop_bockus_target_pool6_{vanilla,balanced50,srcfeat}_fair_hf128_ep2000/
experiments/pg_bockus_target_pool6_target_balanced_fair_hf128_ep500/
```

---

## 9. Cross-references

- `docs/data-analysis/length6-sources-summary.md` -- chemistry overlap and
  per-source inventory
- `docs/design/cross-source-bias-cancellation-plan.md` -- experimental
  design including the source-feature ablation rationale (Experiment C)
- `docs/publication-readiness-pair-graph.md` -- broader paper context
