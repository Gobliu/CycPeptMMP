# Chemprop at D = 300 with matched readouts: single versus pair

**Date:** 2026-09-16 · **Backbone:** chemprop2d · **Splits:** 10 unless stated · **Status:** the final pair run (patience 300) is on splits 0 to 4; splits 5 to 9 are training and this note will be updated when they land.

## One-line result

With the backbone at Chemprop's reference width of 300, both readouts derived
at 1,200 wide, and one stopping rule for both modes, single mode is ahead on
in-range magnitude in every split, pair mode is ahead on edges with a censored
endpoint in every split, and everything else, R3, the y-level reconstruction
and Top-K, is a tie. The pair advantage is real but confined to the assay
limits; it is not a better predictor of in-range permeability.

## Why this was run

Every model so far used a shared embedding width of 128, below the reference
defaults of Chemprop (300), GIN (300) and AttentiveFP (200). A readout-width
sweep at D = 128 kept improving up to a 2,048-wide pair head, four times its
input, which suggested the readout was compensating for a narrow backbone.
Two other things were not uniform: the pair readout was wider than the single
one, and patience was 100 for chemprop and attentivefp but 300 for GIN and
GraphGPS. All three are fixed here.

## Settings

Backbone: chemprop2d, hidden 300 (was 128), depth 3, no backbone dropout,
`norm` aggregation. Heads: `concat_diff_hadamard` for pair, `ScalarHead` for
single, both with the derived readout, pair input width 4·D = 1,200 and
hidden 1,200, single hidden 4·D = 1,200, dropout 0.2, no `hidden_dim` key.
Training: censored MSE, alpha 0.1, `clamp_min_absdiff` 0.21, batch 50,
max_lr 1e-3, warmup 2, cosine to epoch 1000 then hold, cap 5000. Patience
300 in every config from 2026-09-16 (see `config/sweeps/`); runs marked p100
predate that. Evaluation: `scripts/main_perf.py` in-range and out-range
buckets, tie-averaged Top-K over the full R2 test neighbourhood
(`scripts/analysis/build_4_backbones_metrics.py`). Paired Wilcoxon over
splits.

| run | config | experiments dir | patience |
|---|---|---|---|
| single D=128 | `single_2d_chemprop.yaml` (D=128 at the time) | `single_chemprop2d_7sources` | 100 |
| single D=128, h=2048 | `single_2d_chemprop_h2048.yaml` | `single_chemprop2d_7sources_h2048` | 100 |
| pair D=128, h=512 / 1024 / 2048 | `pair_2d_chemprop.yaml`, `_h1024`, `_h2048` | `pair_chemprop2d_7sources[_h1024|_h2048]` | 100 |
| pair D=300, h=1200 / 2400 / 4800 | `pair_2d_chemprop_d300_h{1200,2400,4800}.yaml` | `pair_chemprop2d_7sources_d300_h*` (`_p100` for the patience-100 h1200 run) | 100 |
| single D=300 | `single_2d_chemprop_d300.yaml` | `single_chemprop2d_7sources_d300` (`_p100` for the first run) | 100 and 300 |
| pair D=300, h=1200, final | `pair_2d_chemprop_d300_h1200.yaml` | `pair_chemprop2d_7sources_d300_h1200` | 300 |

Parameter counts: single D=300 2.03M, pair D=300 h=1200 3.11M, pair D=300
h=2400 8.87M, h=4800 29.0M; at D=128, single 0.38M, pair h=512 0.58M,
h=2048 5.30M.

## 1. Readout width at D = 128 (patience 100)

| run | R2 MAE | R2 Spearman | R3 MAE | out-range cMAE | y MAE | y Spearman | hit@3 | hit@5 |
|---|---|---|---|---|---|---|---|---|
| single h=512 | 0.129 ± 0.005 | 0.875 | 0.185 ± 0.007 | 0.275 | 0.143 | 0.797 | 58.8 | 69.2 |
| single h=2048 | 0.128 ± 0.008 | 0.875 | 0.182 ± 0.011 | 0.269 | 0.143 | 0.797 | 60.4 | 70.0 |
| pair h=512 | 0.137 ± 0.010 | 0.859 | 0.186 ± 0.014 | 0.236 | 0.138 | 0.814 | 59.9 | 70.6 |
| pair h=1024 | 0.133 ± 0.005 | 0.867 | 0.186 ± 0.011 | 0.224 | 0.139 | 0.816 | 60.4 | 71.5 |
| pair h=2048 | 0.129 ± 0.006 | 0.873 | 0.184 ± 0.010 | 0.229 | 0.137 | 0.815 | 62.5 | 72.3 |

Pair improves monotonically with readout width, 2,048 versus 512 significant
on R2 MAE (p 0.006); single is flat from 512 to 2,048. The width need is
specific to the pair combination.

## 2. Backbone width: D = 300 (patience 100)

Split 0 only, readouts 1,200 / 2,400 / 4,800: R2 MAE 0.123 / 0.125 / 0.118,
R3 MAE 0.174 / 0.182 / 0.171, every D=300 run ahead of every D=128 run.
Ten splits for 1,200 and 2,400:

| run | R2 MAE | R2 Spearman | R3 MAE | R3 Spearman | out-range cMAE | y MAE | y Spearman | hit@3 | hit@5 |
|---|---|---|---|---|---|---|---|---|---|
| pair D=128 h=2048 | 0.129 ± 0.006 | 0.873 | 0.184 ± 0.010 | 0.765 | 0.229 | 0.137 | 0.815 | 62.5 | 72.3 |
| pair D=300 h=1200 (p100) | 0.127 ± 0.006 | 0.878 | 0.179 ± 0.009 | 0.774 | 0.230 | 0.135 | 0.824 | 61.8 | 72.2 |
| pair D=300 h=2400 | 0.123 ± 0.007 | 0.881 | 0.176 ± 0.009 | 0.777 | 0.225 | 0.132 | 0.824 | 61.3 | 72.1 |

2,400 versus 1,200: R2 −0.004 (6 of 10, p 0.28), R3 −0.003 (p 0.49), y
−0.003 (p 0.16); consistent small edge, not significant. The derived 1,200
readout is the model; 2,400 is reported as the width ablation. 4,800 was run
on split 0 only and dropped: ten times the parameters for a difference inside
noise.

## 3. Single at D = 300 and the patience fix

| run | R2 MAE | R2 Spearman | R3 MAE | y MAE | y Spearman | hit@3 | hit@5 | best epochs |
|---|---|---|---|---|---|---|---|---|
| single D=128, p100 | 0.129 ± 0.005 | 0.875 | 0.185 ± 0.007 | 0.143 | 0.797 | 58.8 | 69.2 | 95 to 498 |
| single D=300, p100 | 0.124 ± 0.009 | 0.880 | 0.178 ± 0.012 | 0.137 | 0.806 | 60.0 | 70.9 | 53 to 570 |
| single D=300, p300 | 0.117 ± 0.005 | 0.891 | 0.169 ± 0.007 | 0.130 | 0.823 | 62.1 | 72.5 | 333 to 915 |

D=300 versus D=128 at patience 100: R2 −0.005 (p 0.027), R3 −0.007 (p
0.020). Patience 300 versus 100 at D=300: R2 −0.007, R3 −0.009, y −0.008,
all p 0.027. Under patience 100 three single splits stopped before epoch 200
and were the three worst; the correlation between best epoch and R2 MAE
across splits was −0.83. Single selects on about 540 validation peptides
against about 50,000 edges for pair, so its early-stopping signal is noisier
and patience 100 fired early. This is why patience is now 300 everywhere.

## 4. Matched comparison: pair versus single, D = 300, patience 300

Splits 0 to 4 (pair splits 5 to 9 pending):

| metric | single | pair | difference | pair better in | per-split difference |
|---|---|---|---|---|---|
| R2 in-range MAE | 0.119 | 0.126 | +0.007 | 0 of 5 | +0.009, +0.002, +0.003, +0.015, +0.004 |
| R2 Spearman | 0.889 | 0.879 | −0.010 | 0 of 5 | |
| R2 direction | 0.966 | 0.961 | −0.004 | 1 of 5 | |
| R3 in-range MAE | 0.171 | 0.178 | +0.007 | 0 of 5 | +0.004, +0.004, +0.001, +0.021, +0.004 |
| R3 Spearman | 0.779 | 0.771 | −0.008 | 1 of 5 | |
| out-range censored MAE | 0.268 | 0.225 | −0.043 | 5 of 5 | −0.057, −0.031, −0.041, −0.032, −0.056 |
| out-range direction | 0.927 | 0.935 | +0.007 | 5 of 5 | |
| y MAE | 0.131 | 0.135 | +0.004 | 2 of 5 | |
| y Spearman | 0.819 | 0.822 | +0.003 | 3 of 5 | |
| hit@3 / hit@5, % | 62.5 ± 4.5 / 73.1 ± 2.8 | 61.6 ± 3.9 / 72.8 ± 2.5 | | | tie |

Pair at patience 300 versus its own patience-100 run on the same five
splits: R2 −0.001, R3 +0.002, y +0.002, out-range −0.005, trajectory noise;
the pair runs were not stopping early under either setting.

For reference, the same comparison with pair at patience 100 on all ten
splits: R2 +0.010 (pair better in 0 of 10, p 0.002), R3 +0.010 (p 0.027),
out-range cMAE −0.036 (10 of 10, p 0.002), out-range direction +0.007 (p
0.020), y MAE +0.005 (p 0.064), y Spearman 0.000, Top-K tie.

## 4b. Where pair is better: the six libraries other than Townsend

Townsend is 277 of the 515 test peptides per split and 46% of the edges, a
single robotic screen on one scaffold family, and it sets every pooled
number. Pooling the other six sources instead, Furukawa, Kelly, Faris,
Naylor, Taechalertpaisarn and Wang, about 237 test peptides per split, gives
enough power to test the medicinal-chemistry libraries as a group. Weighted
by count, so MAE and accuracy pool exactly; paired Wilcoxon over splits.

| metric | single | pair (p100, 10 splits) | difference | pair better in | p | pair (p300, 5 splits) | pair better in |
|---|---|---|---|---|---|---|---|
| y-level MAE | 0.121 | 0.113 | −0.009 | 8 of 10 | 0.020 | 0.115 vs 0.124 | 5 of 5 |
| R2 in-range MAE | 0.098 | 0.100 | +0.002 | 4 of 10 | 0.70 | 0.099 vs 0.103 | 4 of 5 |
| R3 in-range MAE | 0.141 | 0.136 | −0.005 | 8 of 10 | 0.19 | 0.136 vs 0.148 | 5 of 5 |
| R2 out-range censored MAE | 0.096 | 0.079 | −0.017 | 8 of 10 | 0.010 | 0.068 vs 0.103 | 5 of 5 |
| R2 out-range direction | 0.982 | 0.985 | +0.004 | 8 of 10 | 0.11 | 0.991 vs 0.984 | 5 of 5 |

Top-K on non-Townsend anchors, ten splits: hit@3 66.6 ± 7.5 single against
67.2 ± 3.7 pair, hit@5 77.6 ± 4.6 against 78.4 ± 1.8, within-series Spearman
0.854 against 0.860; a tie in the mean, with pair's spread across splits half
of single's.

Reading: on the medicinal-chemistry libraries pair mode is the better model
on the y level, −7% MAE, and at the assay limits, −18% censored MAE, and
leans ahead on R3 in-range; R2 in-range is a tie. Townsend is where single
wins and why the whole-database pool says otherwise. The per-source picture
in the audit document was right in direction; this pooling is what gives it
statistical footing. Two things it does not yet show: that the advantage
holds for a laboratory the model has never seen, which needs the held-out-
source experiment, and why Townsend differs, which the same experiment run
with Townsend as the held-out source would start to answer. The five-split
matched-patience columns will become ten when the pair rerun finishes.

## 5. The original setting, for the record: D = 128, h = 512, patience 100

| metric | single | pair | difference | pair better in | p |
|---|---|---|---|---|---|
| R2 in-range MAE | 0.129 | 0.137 | +0.008 | 2 of 10 | 0.014 |
| R2 Spearman | 0.875 | 0.859 | −0.016 | 1 of 10 | 0.006 |
| R3 in-range MAE | 0.185 | 0.186 | +0.001 | 5 of 10 | 0.92 |
| out-range censored MAE | 0.275 | 0.236 | −0.039 | 9 of 10 | 0.004 |
| out-range direction | 0.923 | 0.938 | +0.015 | 9 of 10 | 0.010 |
| y MAE | 0.143 | 0.138 | −0.005 | 7 of 10 | 0.11 |
| y Spearman | 0.797 | 0.814 | +0.017 | 8 of 10 | 0.014 |
| hit@3 / hit@5, % | 58.8 / 69.2 | 59.9 / 70.6 | | | within noise |

## Reading

- **In-range magnitude has favoured single at every setting tried.** At D=128
  the gap was partly the narrow pair readout; at D=300 with matched readouts
  and stopping it is 0.007 on R2 and R3, single ahead in every split.
- **The out-range advantage is the stable finding.** −0.039 at D=128,
  −0.043 at D=300, pair ahead in 14 of 15 splits across the two settings.
  Anchoring to a measured value gives a direction and a bound at the assay
  limits that single cannot supply.
- **The middle ground did not survive.** Pair's y-level ranking edge and
  Top-K edge at D=128 came from single's narrow backbone and early stopping;
  with both fixed they are ties.
- **Readout width is a pair-only need and saturates by 1,200 at D=300.**
  Depth (see `skip-bottleneck-pair-head.md`) and a block-diagonal first
  layer (see `block-diagonal-pair-head-first-layer.md`) both lose.

## Decisions

D = 300 for chemprop; derived readouts, 1,200 wide in both modes, no
`hidden_dim` key; patience 300 in every config. The four-backbone rerun
should be framed around where pair helps, the censored edges, not as a better
in-range predictor. The other three backbones still run at their old 128
width and 100 or 300 patience until their D and the rerun are decided.

## Reproduce

```bash
# in mmp-unified
python scripts/run_sweep.py --config config/sweeps/single_2d_chemprop_d300.yaml
python scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_d300_h1200.yaml
python scripts/run_sweep.py --config config/sweeps/pair_2d_chemprop_d300_h2400.yaml
python scripts/analysis/build_4_backbones_metrics.py   # Top-K; edit _BACKBONES for the d300 dirs
```
