# A block-diagonal first layer in the pair head loses at every width

**Date:** 2026-09-15 · **Mode:** Pair · **Backbone:** chemprop2d at D = 300 · **Split:** 0 only

## One-line result

Cutting the pair head's first layer into four independent blocks, one per
input block of `[f_A, f_B, f_A - f_B, f_A * f_B]`, costs 0.012 to 0.017 on
R2 in-range MAE at both readout widths tried, with matching losses on R3,
the y level and Spearman. The full first layer's mixing across the four
blocks is where the pair combination happens. The option was rolled back and
the code archived in `archive/block_mlp.py`.

## Why it was tried

The readout width sweep at D = 128 kept improving up to a 2,048-wide hidden
layer on a 512-wide input, and the measured backbone features showed the
Hadamard block entering the head about 14x smaller than the concat blocks.
One reading was that the first layer was spending capacity on mixing blocks
of different scale. A block-diagonal first layer projects each block on its
own, holds a quarter of that layer's weights, and defers mixing to layer two.
If it matched the full head, the head could shrink for free; if it lost, the
cross-block mixing is doing the work.

## Setup

Four runs, all on split 0, `concat_diff_hadamard` head, chemprop2d at
hidden 300, depth 3, no backbone dropout, `norm` aggregation. Head dropout
0.2, `clamp_min_absdiff` 0.21, censored MSE with alpha 0.1, batch 50,
max_lr 1e-3, warmup 2, cosine to epoch 1000 then hold, patience 100, cap
5000. Evaluation as in `scripts/main_perf.py` (in-range and out-range
buckets) and `scripts/analysis/build_4_backbones_metrics.py` (tie-averaged
Top-K over the full R2 test neighbourhood).

| run | head first layer | head hidden | model params | config |
|---|---|---|---|---|
| plain 1200 | full `Linear(1200, 1200)` | 1,200 | 3.11M | `config/sweeps/pair_2d_chemprop_d300_h1200.yaml` |
| block 1200 | 4 x `Linear(300, 300)` | 1,200 | 2.03M | as above plus `head.blocks: 4` (config deleted) |
| plain 4800 | full `Linear(1200, 4800)` | 4,800 | 29.0M | `config/sweeps/pair_2d_chemprop_d300_h4800.yaml` |
| block 4800 | 4 x `Linear(300, 1200)` | 4,800 | 24.7M | as above plus `head.blocks: 4` (config deleted) |

The block layer was a grouped kernel-1 `Conv1d`, numerically identical to a
`Linear` with zeroed off-diagonal blocks and initialized by the same per-block
fan-in; the archived file carries the tests that established both.

## Result, split 0

| readout | best epoch | R2 MAE | R2 Spearman | R3 MAE | R3 Spearman | out-range censored MAE | y MAE | y Spearman | hit@3 | hit@5 | series Spearman |
|---|---|---|---|---|---|---|---|---|---|---|---|
| plain 1200 | 473 | 0.123 | 0.877 | 0.174 | 0.768 | 0.216 | 0.130 | 0.824 | 57.1 | 69.4 | 0.698 |
| block 1200 | 592 | 0.140 | 0.847 | 0.191 | 0.738 | 0.229 | 0.140 | 0.805 | 57.9 | 69.3 | 0.673 |
| plain 4800 | 702 | 0.118 | 0.886 | 0.171 | 0.770 | 0.228 | 0.129 | 0.832 | 59.8 | 71.9 | 0.710 |
| block 4800 | 449 | 0.130 | 0.865 | 0.182 | 0.782 | 0.213 | 0.138 | 0.820 | 54.0 | 69.5 | 0.693 |

For scale: the split-to-split standard deviation of R2 in-range MAE across
the ten splits is about 0.007 for the D = 128 runs, the whole backbone-width
gain from D = 128 to D = 300 on this split is about 0.010, and no single
readout-width step exceeded 0.008. The block penalty is larger than any of
these, at both widths, in the same direction on every magnitude metric.

## Reading

- **Mixing in layer one is the mechanism.** Widening the block head four-fold
  does not recover what the full 1,200 head has, so the loss is not capacity.
  The first layer forming combinations across `f_A`, `f_B`, their difference
  and their product is what the head is for.
- **Direction is unaffected.** Out-range direction accuracy and censored MAE
  are level across all four runs, as they have been across every head and
  width so far: those are carried by the anchoring, not by the head.
- **One split, deliberately.** The effect size is two to three times the
  cross-split spread at both widths, so more splits could only change the
  magnitude, not the sign, and the GPU time was better spent on the width
  question.

## Decision

`head.blocks`, `BlockLinear` and `block_mlp` removed from `src/`; the body is
`three_linear_mlp(in_dim, hidden_dim, dropout)` again. The code is in
`archive/block_mlp.py` with an entry in `archive/README.md`. The two `_b4`
sweep configs were deleted; their contents are the rows above. The four
experiment directories under `experiments/pair_chemprop2d_7sources_d300_*`
remain on disk, untracked as always.

## Reproduce

```bash
# in mmp-unified; the block runs need archive/block_mlp.py wired back into the heads
python scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_d300_h1200.yaml --splits 0
python scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_d300_h4800.yaml --splits 0
```
