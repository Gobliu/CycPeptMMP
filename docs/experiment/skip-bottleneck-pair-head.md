# A skip-wrapped bottleneck in the pair head does not beat the plain body

**Date:** 2026-09-16 · **Mode:** Pair · **Backbone:** chemprop2d at D = 300 · **Splits:** 0 to 7

## One-line result

Replacing the middle layer of the pair head with a bottleneck branch and an
identity skip, `1200 -> 1200 -> [600 -> 1200 + skip] -> 1`, at the same
parameter count as the plain `1200 -> 1200 -> 1200 -> 1` body, is behind on
every magnitude metric over eight splits, significantly so on R3, and level on
ranking. Depth is not the lever. The body was rolled back and the code archived
in `archive/three_linear_skip_mlp.py`.

## Why it was tried

The width sweep at D = 300 saturated at a 1,200-wide readout and the
block-diagonal experiment showed the first layer's cross-block mixing is where
the pair combination happens. The remaining structural question was whether a
second nonlinear stage on the pair representation adds anything. A skip
around a bottleneck is the safe way to ask: with the branch's output layer
zero-initialized the head starts exactly as the plain body, and it can return
to it by zeroing the branch, so any loss is optimization or regularization,
not expressivity.

## Setup

Chemprop at hidden 300, depth 3, no backbone dropout, `norm` aggregation;
`concat_diff_hadamard` head with hidden 1,200 and dropout 0.2 in both bodies;
`clamp_min_absdiff` 0.21, censored MSE with alpha 0.1, batch 50, max_lr 1e-3,
warmup 2, cosine to epoch 1000 then hold, patience 100, cap 5000. Evaluation
as in `scripts/main_perf.py` and the tie-averaged Top-K of
`scripts/analysis/build_4_backbones_metrics.py`.

| body | middle of the stack | head params | config |
|---|---|---|---|
| plain | `Linear(1200, 1200)` | 2,883,601 | `config/sweeps/pair_2d_chemprop_d300_h1200.yaml` |
| skip | `x + Linear(600, 1200)(dropout(relu(Linear(1200, 600)(x))))` | 2,884,201 | as above plus `head.body: three_linear_skip`, `head.bottleneck_dim: 600` (config deleted) |

The plan was three splits with a stop rule of 0.005 either way; the result sat
at the edge of that rule, so the run went on to eight splits and stopped there.

## Result, splits 0 to 7, paired per split

| metric | plain | skip | difference | skip better in | Wilcoxon p |
|---|---|---|---|---|---|
| R2 in-range MAE | 0.128 ± 0.005 | 0.132 ± 0.008 | +0.005 | 2 of 8 | 0.15 |
| R2 Spearman | 0.876 ± 0.008 | 0.871 ± 0.014 | −0.006 | 4 of 8 | 0.46 |
| R2 direction accuracy | 0.961 | 0.959 | −0.002 | 4 of 8 | 0.74 |
| R3 in-range MAE | 0.179 ± 0.009 | 0.187 ± 0.011 | +0.008 | 2 of 8 | 0.039 |
| R3 Spearman | 0.770 ± 0.025 | 0.765 ± 0.026 | −0.005 | 2 of 8 | 0.46 |
| out-range censored MAE | 0.232 ± 0.039 | 0.227 ± 0.042 | −0.005 | 3 of 8 | 0.95 |
| y-level MAE | 0.135 ± 0.006 | 0.138 ± 0.007 | +0.003 | 2 of 8 | 0.11 |
| y-level Spearman | 0.823 ± 0.015 | 0.819 ± 0.020 | −0.004 | 3 of 8 | 0.46 |
| hit@3 / hit@5, % | 61.4 / 72.2 | 60.8 / 71.4 | | | within noise |
| within-series Spearman | 0.718 | 0.715 | | | |

Per-split R2 MAE difference, skip minus plain: 0.000, +0.005, +0.003,
+0.007, −0.007, +0.008, +0.022, 0.000. Best epochs, plain: 473, 828, 656,
659, 413, 810, 675, 673; skip: 627, 505, 548, 685, 555, 387, 387, 659.

## Reading

- **No metric favours the skip body** beyond one split's out-range number.
  The R3 loss is consistent, 6 of 8 splits in the same direction, and reaches
  significance; R2 and the y level lean the same way.
- **Split 6 is the diagnostic case.** The skip head stopped at epoch 387 with
  a validation MAE of 0.144 against the plain head's 0.129 at epoch 675, and
  lost 0.022 on R2 and 0.026 on R3. A branch that starts as the identity can
  still steer the optimization into an earlier, worse minimum.
- **Together with the block result**, the head is characterized: the
  first layer's mixing across `f_A`, `f_B`, their difference and their product
  is where the work happens; readout width past 1,200 does not help; a second
  nonlinear stage does not help.

## Decision

`three_linear_skip_mlp`, `BottleneckSkip`, the `head_body` dispatcher and the
`head.body` / `head.bottleneck_dim` keys removed from `src/`; the heads call
`three_linear_mlp` directly again. Code in `archive/three_linear_skip_mlp.py`
with an entry in `archive/README.md`. The `_skip600` sweep config was deleted;
its contents are the row above. The eight experiment directories under
`experiments/pair_chemprop2d_7sources_d300_h1200_skip600` remain on disk,
untracked as always.

## Reproduce

```bash
# in mmp-unified; the skip runs need archive/three_linear_skip_mlp.py wired back into the heads
python scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_d300_h1200.yaml --splits 0 1 2 3 4 5 6 7
```
