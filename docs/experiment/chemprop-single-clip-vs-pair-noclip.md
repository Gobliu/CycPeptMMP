# chemprop Single-clip vs Pair-noclip — paired performance comparison

Two chemprop2d runs over the same 10 stratified splits:

| run dir                              | mode | clip state | head        |
|--------------------------------------|------|------------|-------------|
| `experiments/single_chemprop_clip/`      | Single   | clip       | ScalarHead  |
| `experiments/pair_chemprop_noclip/`   | Pair  | noclip     | PairHead    |

(Pair must train on noclip — `_assert_noclip_sources_for_pair` in `scripts/main_train_pair.py`. Single is on clip to mirror the historical chemprop-baseline protocol.)

Heads are siblings: both are 3-linear MLPs with `h = 2 * in_dim`
(`ScalarHead` in `src/single_model.py:25`, `PairHead` in `src/pair_model.py`).
Only the input width differs: Single feeds one peptide feature; Pair feeds
the concat of two.

## Protocol

Evaluation universe is **the noclip pair graphs over all 5 sources**,
identical for both runs. Per-run metrics are written by
`scripts/main_perf.py` to `<run>/perf_metrics.csv`. Comparison is the
paired difference (Pair − Single) per (split × level × regime/group × source ×
subset) cell, summarized as mean ± std over the 10 splits.

Metrics (from `src/performance_metrics.py`):

- **MAE** — mean |pred − true|. Lower is better, so ΔMAE < 0 favors Pair.
- **Spearman** — rank correlation between signed pred and true. Higher is better.
- **PR-AUC** — re-oriented signed-Δ (delta level, τ = 0.43) / signed y (y level, cutoff = 0).
  Higher is better.

For Single-Δ, predictions come from `y_to_delta_y` with R2 anchor-truth
substitution (the train-side endpoint uses ground truth `PAMPA_norm`).
For Pair-y, predictions come from `delta_y_to_y` averaging over R2
train-neighbour edges.

## Δ-level results

### [1] Top-line: source=all, subset=all

```
┌─────────┬────────────────────┬────────────────────┬────────────────────┐
│ cell    │        Δmae        │     Δspearman      │      Δpr_auc       │
├─────────┼────────────────────┼────────────────────┼────────────────────┤
│ R2_val  │  -0.0124 ± 0.0050  │  +0.0179 ± 0.0066  │  +0.0349 ± 0.0100  │
│ R2_test │  -0.0146 ± 0.0049  │  +0.0214 ± 0.0089  │  +0.0411 ± 0.0149  │
│ R3_val  │  -0.0275 ± 0.0081  │  +0.0490 ± 0.0165  │  +0.0641 ± 0.0238  │
│ R3_test │  -0.0295 ± 0.0090  │  +0.0566 ± 0.0173  │  +0.0758 ± 0.0311  │
└─────────┴────────────────────┴────────────────────┴────────────────────┘
```

Pair wins all 3 metrics on every regime. R3 gains are roughly **2x** R2 —
the harder regime (both endpoints unseen) gets the bigger Pair edge.

### [2] Per-source @ R2_test (subset=all)

```
┌──────────┬────────────────────┬────────────────────┬────────────────────┐
│ cell     │        Δmae        │     Δspearman      │      Δpr_auc       │
├──────────┼────────────────────┼────────────────────┼────────────────────┤
│ all      │  -0.0146 ± 0.0049  │  +0.0214 ± 0.0089  │  +0.0411 ± 0.0149  │
│ kelly    │  -0.0086 ± 0.0102  │  +0.0176 ± 0.0230  │  +0.0292 ± 0.0309  │
│ townsend │  -0.0173 ± 0.0086  │  +0.0331 ± 0.0217  │  +0.0940 ± 0.0462  │
│ furukawa │  -0.0148 ± 0.0098  │  +0.0090 ± 0.0056  │  +0.0110 ± 0.0083  │
│ naylor   │  +0.0058 ± 0.0489  │  -0.0015 ± 0.0651  │  +0.0017 ± 0.0936  │
│ wang     │  -0.0628 ± 0.1014  │  +0.0517 ± 0.2533  │  +0.0870 ± 0.3189  │
└──────────┴────────────────────┴────────────────────┴────────────────────┘
```

### [3] Per-source @ R3_test (subset=all)

```
┌──────────┬────────────────────┬────────────────────┬────────────────────┐
│ cell     │        Δmae        │     Δspearman      │      Δpr_auc       │
├──────────┼────────────────────┼────────────────────┼────────────────────┤
│ all      │  -0.0295 ± 0.0090  │  +0.0566 ± 0.0173  │  +0.0758 ± 0.0311  │
│ kelly    │  -0.0154 ± 0.0117  │  +0.0547 ± 0.0466  │  +0.0512 ± 0.0437  │
│ townsend │  -0.0352 ± 0.0176  │  +0.0818 ± 0.0488  │  +0.0917 ± 0.0685  │
│ furukawa │  -0.0306 ± 0.0143  │  +0.0219 ± 0.0097  │  +0.0237 ± 0.0160  │
│ naylor   │  -0.0024 ± 0.1221  │  -0.0044 ± 0.4686  │  +0.0333 ± 0.0745  │
│ wang     │  +0.0758 ± 0.3538  │   +2.0000 ± nan    │         n/a        │
└──────────┴────────────────────┴────────────────────┴────────────────────┘
```

kelly / townsend / furukawa: consistent Pair wins, low std. naylor (n ≈ 120
edges) and wang (n ≈ 23 at R2_test, <10 at R3_test) are dominated by
sample noise. The `+2.0000 ± nan` cell in wang R3_test means only one
of the 10 splits had enough edges for Spearman at all, and on that
single split Single scored ρ = −1 while Pair scored ρ = +1.

### [4] Per-subset @ R2_test source=all (modification axis at dist=1)

```
┌────────────────────┬────────────────────┬────────────────────┬────────────────────┐
│ cell               │        Δmae        │     Δspearman      │      Δpr_auc       │
├────────────────────┼────────────────────┼────────────────────┼────────────────────┤
│ all                │  -0.0146 ± 0.0049  │  +0.0214 ± 0.0089  │  +0.0411 ± 0.0149  │
│ dist=1             │  -0.0166 ± 0.0046  │  +0.0322 ± 0.0120  │  +0.0447 ± 0.0192  │
│ dist=1,methyl      │  -0.0160 ± 0.0066  │  +0.0427 ± 0.0210  │  +0.0609 ± 0.0561  │
│ dist=1,stereo      │  -0.0146 ± 0.0048  │  +0.0407 ± 0.0270  │  +0.0649 ± 0.0479  │
│ dist=1,side_chain  │  -0.0204 ± 0.0078  │  +0.0139 ± 0.0056  │  +0.0173 ± 0.0111  │
│ dist=1,family_swap │  -0.0234 ± 0.0264  │  +0.0935 ± 0.1204  │  -0.1976 ± 0.2816  │
└────────────────────┴────────────────────┴────────────────────┴────────────────────┘
```

methyl / stereo: biggest Pair gains in Spearman and PR-AUC.
side_chain: Pair wins on MAE; Spearman/PR-AUC effectively tied (already
near 0.97 — both models nail this subset). family_swap: too small per
split (n ≈ 37) for the variance to settle.

## y-level results

### [5] Per-source @ group=val

```
┌──────────┬────────────────────┬────────────────────┬────────────────────┐
│ cell     │        Δmae        │     Δspearman      │      Δpr_auc       │
├──────────┼────────────────────┼────────────────────┼────────────────────┤
│ all      │  -0.0197 ± 0.0037  │  +0.0373 ± 0.0096  │  +0.0096 ± 0.0064  │
│ kelly    │  -0.0210 ± 0.0087  │  +0.0632 ± 0.0308  │  +0.0168 ± 0.0134  │
│ townsend │  -0.0190 ± 0.0067  │  +0.0248 ± 0.0221  │  +0.0061 ± 0.0091  │
│ furukawa │  -0.0210 ± 0.0082  │  +0.0237 ± 0.0151  │  +0.0075 ± 0.0082  │
│ naylor   │  +0.0012 ± 0.0807  │  -0.0500 ± 0.2014  │  +0.0083 ± 0.0615  │
│ wang     │  -0.0348 ± 0.0825  │  +0.0344 ± 0.1754  │  +0.0417 ± 0.0900  │
└──────────┴────────────────────┴────────────────────┴────────────────────┘
```

### [6] Per-source @ group=test

```
┌──────────┬────────────────────┬────────────────────┬────────────────────┐
│ cell     │        Δmae        │     Δspearman      │      Δpr_auc       │
├──────────┼────────────────────┼────────────────────┼────────────────────┤
│ all      │  -0.0214 ± 0.0055  │  +0.0469 ± 0.0191  │  +0.0139 ± 0.0059  │
│ kelly    │  -0.0148 ± 0.0110  │  +0.0446 ± 0.0310  │  +0.0166 ± 0.0188  │
│ townsend │  -0.0252 ± 0.0086  │  +0.0566 ± 0.0276  │  +0.0130 ± 0.0088  │
│ furukawa │  -0.0220 ± 0.0085  │  +0.0232 ± 0.0094  │  +0.0050 ± 0.0100  │
│ naylor   │  -0.0073 ± 0.0574  │  -0.1543 ± 0.4121  │  -0.0067 ± 0.0141  │
│ wang     │  +0.0052 ± 0.1056  │  -0.1400 ± 0.4452  │  +0.3571 ± 0.2623  │
└──────────┴────────────────────┴────────────────────┴────────────────────┘
```

Same pattern as Δ-level: Pair wins on the three high-n sources, naylor
and wang are too small per split for the paired-diff stats to settle.
