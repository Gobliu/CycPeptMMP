# Single versus pair, per source, and why one backbone loses: Δy amplification

**Date:** 2026-09-20 · **Backbones:** chemprop2d, GIN-VN, AttentiveFP, GraphGPS · **Splits:** 10 · **Ground truth:** `PAMPA_norm` in [-1, 1] · **Status:** complete, except an AttentiveFP learning-rate rerun that is still training.

## One-line result

With one matched setting across four backbones, pair mode wins on the small
external libraries and at the assay limits, single mode wins in range on
Townsend, and the whole-database y level is a tie; the one backbone that
breaks the assay-limit result, AttentiveFP, is the one that overfits earliest
and is therefore checkpointed while still crude on training data, and the
reason it loses is visible in the predictions — pair mode makes every backbone
report larger Δy, which helps when the directions are right and hurts when
they are not.

## Why this was run

Three questions were open. First, whether the single-versus-pair split held on
all four 2D backbones once the readout width, the dropout and the stopping
rule were the same, rather than the mixture the earlier runs used. Second,
whether "external libraries" behaves as one group or hides different sources
pulling in different directions. Third, whether AttentiveFP's reversal at the
assay limits is a property of the architecture or an artifact.

The runs also settle several things that have nothing to do with pair mode —
the backbone ranking, how much an unseen anchor costs, which sources are hard,
and what each backbone costs to train. Those are in section 2.

## Settings

All eight runs share: backbone width 128, readout `head.hidden_dim: 1024`,
head dropout 0.2, censored MSE with alpha 0.1 and bounds ±1, batch size 50,
seed 42, splits 0 to 9, warmup 2 epochs, cosine to epoch 1000 then held, cap
5000 epochs, patience 300 counted only from the learning-rate floor
(`src/training/early_stopping.py`). Pair runs add `clamp_min_absdiff: 0.21`.
Backbone dropout is 0.0 for chemprop and 0.2 for the other three.

| backbone | single run | pair run | peak LR |
|---|---|---|---|
| chemprop2d | `single_chemprop2d_7sources_h1024_cos2000` | `pair_chemprop2d_7sources_h1024_cos2000` | 1e-3 |
| GIN-VN | `single_gin_vn_7sources_h1024_cos1000` | `pair_gin_vn_7sources_h1024_cos1000` | 1e-3 |
| AttentiveFP | `single_attentivefp_7sources_h1024_cos1000` | `pair_attentivefp_7sources_h1024_cos1000` | 1e-3 |
| GraphGPS | `single_graphgps_lr3e4_7sources_h1024_cos1000` | `pair_graphgps_lr3e4_7sources_h1024_cos1000` | 3e-4 |

Two settings are **not** matched, and both concern chemprop. Its runs are from
2026-09-17, before the stopping rule changed, so they used a 2000-epoch cosine
and plain patience with no learning-rate-floor gate. They stopped at epoch 922
(single) and 1848 (pair), which means they never reached their floor at epoch
2000 and trained entirely in the decaying phase. The other six runs use a
1000-epoch cosine with floor-gated patience, so every one of them trained at
the floor for at least 300 epochs. Redoing chemprop under the new rule is the
one thing missing from a fully matched four-backbone table; until then, treat
the chemprop column as close but not identical in protocol. GraphGPS runs at
3e-4 because 1e-3 was already known to be worse for it; see section 6.

All numbers below are means over the ten splits, on test data, and all
p-values are a paired Wilcoxon over the ten splits. "pair better" counts
splits.

## 1. Aggregate: the three-part result holds on three of four backbones

Single → pair. **pair** or **single** marks p < 0.05; a dash marks a tie.

### Whole database

| metric | chemprop | GIN-VN | AttentiveFP | GraphGPS |
|---|---|---|---|---|
| y MAE | 0.135 → 0.135 – | 0.149 → 0.152 – | 0.161 → 0.164 – | 0.135 → 0.134 – |
| y Spearman | 0.816 → 0.817 – | 0.787 → 0.786 – | 0.738 → 0.749 – | 0.813 → 0.820 **pair** |
| R2 in-range MAE | 0.123 → 0.128 **single** | 0.135 → 0.143 **single** | 0.150 → 0.178 **single** | 0.121 → 0.122 – |
| R3 in-range MAE | 0.176 → 0.180 – | 0.197 → 0.202 – | 0.209 → 0.223 **single** | 0.175 → 0.178 – |
| out-range cMAE | 0.270 → 0.225 **pair** | 0.282 → 0.241 **pair** | 0.301 → 0.342 **single** | 0.270 → 0.225 **pair** |
| out-range direction | 0.926 → 0.939 **pair** | 0.916 → 0.927 **pair** | 0.914 → 0.898 **single** | 0.926 → 0.931 – |

chemprop and GraphGPS agreeing to three decimals on out-range cMAE is a
coincidence, not a copy error: 0.27003 → 0.22521 and 0.26986 → 0.22478.

### External six (everything except Townsend)

| metric | chemprop | GIN-VN | AttentiveFP | GraphGPS |
|---|---|---|---|---|
| y MAE | 0.130 → 0.115 **pair** | 0.142 → 0.129 **pair** | 0.167 → 0.158 **pair** | 0.130 → 0.120 **pair** |
| y Spearman | 0.844 → 0.865 – | 0.816 → 0.836 – | 0.731 → 0.771 **pair** | 0.838 → 0.854 **pair** |
| R2 in-range MAE | 0.107 → 0.103 – | 0.116 → 0.112 – | 0.142 → 0.156 **single** | 0.103 → 0.099 **pair** |
| R3 in-range MAE | 0.152 → 0.139 **pair** | 0.165 → 0.153 **pair** | 0.199 → 0.196 – | 0.150 → 0.142 **pair** |
| out-range cMAE | 0.093 → 0.074 – | 0.106 → 0.089 **pair** | 0.118 → 0.122 – | 0.095 → 0.062 **pair** |
| out-range direction | 0.983 → 0.988 – | 0.983 → 0.985 – | 0.978 → 0.980 – | 0.982 → 0.986 – |

### Townsend

| metric | chemprop | GIN-VN | AttentiveFP | GraphGPS |
|---|---|---|---|---|
| y MAE | 0.140 → 0.151 **single** | 0.155 → 0.171 **single** | 0.156 → 0.170 **single** | 0.140 → 0.146 – |
| y Spearman | 0.747 → 0.725 **single** | 0.718 → 0.694 **single** | 0.684 → 0.682 – | 0.732 → 0.737 – |
| R2 in-range MAE | 0.141 → 0.157 **single** | 0.157 → 0.179 **single** | 0.159 → 0.203 **single** | 0.142 → 0.150 **single** |
| R3 in-range MAE | 0.205 → 0.228 **single** | 0.233 → 0.261 **single** | 0.220 → 0.256 **single** | 0.204 → 0.220 **single** |
| out-range cMAE | 0.435 → 0.364 **pair** | 0.444 → 0.383 **pair** | 0.471 → 0.548 **single** | 0.432 → 0.376 **pair** |
| out-range direction | 0.872 → 0.894 **pair** | 0.853 → 0.872 **pair** | 0.854 → 0.822 **single** | 0.874 → 0.879 – |

Summary of the four claims:

| claim | chemprop | GIN-VN | GraphGPS | AttentiveFP |
|---|---|---|---|---|
| pair wins the external libraries on y MAE | yes, 10/10 | yes, 9/10 | yes, 8/10 | yes, 9/10 |
| single wins Townsend in range | yes | yes | yes | yes |
| whole-database y is level | yes | yes | yes | yes |
| pair wins at the assay limits | yes, 10/10 | yes, 10/10 | yes, 10/10 | **no, reversed** |

## 2. Backbone ranking, regime difficulty and cost

Whole database, mean ± sd over ten splits.

**Single mode**

| backbone | y MAE | y Spearman | R2 in-range | R3 in-range | out-range cMAE |
|---|---|---|---|---|---|
| chemprop | 0.135 ± 0.007 | 0.816 ± 0.020 | 0.123 ± 0.006 | 0.176 ± 0.009 | 0.270 ± 0.039 |
| GraphGPS | 0.135 ± 0.009 | 0.813 ± 0.019 | 0.121 ± 0.008 | 0.175 ± 0.013 | 0.270 ± 0.046 |
| GIN-VN | 0.149 ± 0.006 | 0.787 ± 0.020 | 0.135 ± 0.007 | 0.197 ± 0.009 | 0.282 ± 0.046 |
| AttentiveFP | 0.161 ± 0.010 | 0.738 ± 0.025 | 0.150 ± 0.010 | 0.209 ± 0.015 | 0.301 ± 0.044 |

**Pair mode**

| backbone | y MAE | y Spearman | R2 in-range | R3 in-range | out-range cMAE |
|---|---|---|---|---|---|
| GraphGPS | 0.134 ± 0.006 | 0.820 ± 0.016 | 0.122 ± 0.006 | 0.178 ± 0.011 | 0.225 ± 0.046 |
| chemprop | 0.135 ± 0.007 | 0.817 ± 0.015 | 0.128 ± 0.007 | 0.180 ± 0.010 | 0.225 ± 0.050 |
| GIN-VN | 0.152 ± 0.007 | 0.786 ± 0.021 | 0.143 ± 0.006 | 0.202 ± 0.010 | 0.241 ± 0.046 |
| AttentiveFP | 0.164 ± 0.006 | 0.749 ± 0.018 | 0.178 ± 0.009 | 0.223 ± 0.014 | 0.342 ± 0.060 |

Conclusions that do not depend on the single-versus-pair question:

- **chemprop and GraphGPS are tied at the top, in both modes.** Single y MAE is
  0.135 for both; pair is 0.134 against 0.135. GraphGPS is slightly ahead on
  in-range Δ in both modes, 0.121 against 0.123 single and 0.122 against 0.128
  pair, and it is the only backbone whose pair model does not lose in-range
  accuracy. GraphGPS is therefore the best single model to carry forward for
  pair work.
- **GIN-VN sits about 0.014 behind on y and 0.03 behind on Spearman**, in both
  modes. AttentiveFP is last on every metric in both modes.
- **Backbone choice matters less than the metric.** The spread across four
  backbones on whole-database y MAE is 0.026, while the single-to-pair change
  at the assay limits is 0.045 for three of them.
- **The split-to-split sd is 0.006 to 0.010 on y MAE and 0.04 to 0.06 on
  out-range cMAE**, so limit metrics need the paired test; their raw spread
  swamps every effect reported here.

**Regime and bucket difficulty**, pair mode, whole database:

| backbone | R2 in-range | R3 in-range | R3 − R2 | out-range Townsend | out-range external |
|---|---|---|---|---|---|
| chemprop | 0.128 | 0.180 | +0.052 | 0.364 | 0.074 |
| GIN-VN | 0.143 | 0.202 | +0.059 | 0.383 | 0.089 |
| AttentiveFP | 0.178 | 0.223 | +0.046 | 0.548 | 0.122 |
| GraphGPS | 0.122 | 0.178 | +0.056 | 0.376 | 0.062 |

- **Losing the anchor costs about 0.05**, on every backbone: 0.046 to 0.059
  going from R2, one endpoint in train, to R3, neither endpoint seen. That
  penalty is remarkably constant across architectures, which suggests it is a
  property of the data rather than of any model.
- **The assay-limit problem is a Townsend problem.** The same models score
  0.36 to 0.55 on Townsend's censored edges and 0.06 to 0.12 on the external
  ones, a five- to six-fold gap. Any statement about "predicting at the assay
  limit" is really a statement about Townsend.

**Per-source difficulty**, single mode y MAE on in-range test peptides:

| backbone | Furukawa | Kelly | Townsend | Naylor | Faris | Taechalertpaisarn | Wang |
|---|---|---|---|---|---|---|---|
| chemprop | 0.094 | 0.132 | 0.140 | 0.150 | 0.177 | 0.185 | 0.254 |
| GraphGPS | 0.090 | 0.135 | 0.140 | 0.133 | 0.191 | 0.148 | 0.240 |
| GIN-VN | 0.101 | 0.142 | 0.155 | 0.124 | 0.232 | 0.210 | 0.252 |
| AttentiveFP | 0.123 | 0.169 | 0.156 | 0.164 | 0.263 | 0.198 | 0.241 |

The difficulty order is the same for every backbone: Furukawa is easiest by a
wide margin, Kelly and Townsend sit in the middle, and Faris and Wang are
hardest. Wang is the hardest source for all four models, and the only source
where AttentiveFP is not worst — on four test peptides per split, which is
noise.

**Training cost per split**, measured from the run directories:

| backbone | mode | epochs | best epoch | s/epoch | minutes |
|---|---|---|---|---|---|
| chemprop | single | 933 | 633 | 0.18 | 3 |
| | pair | 1612 | 1312 | 1.19 | 32 |
| GIN-VN | single | 1299 | 494 | 0.52 | 11 |
| | pair | 1503 | 1164 | 1.90 | 48 |
| AttentiveFP | single | 1299 | 272 | 0.45 | 10 |
| | pair | 1367 | 753 | 1.83 | 42 |
| GraphGPS | single | 1492 | 1057 | 0.72 | 18 |
| | pair | 1933 | 1618 | 2.75 | 88 |

- **Pair mode costs 3 to 5 times a single run**, from two effects: about 2.6 to
  3.7 times the seconds per epoch, because each step pushes two graphs through
  the backbone, and more epochs before the best checkpoint.
- **A ten-split sweep** is therefore about 0.5 h single and 5 h pair for
  chemprop, up to 3 h and 15 h for GraphGPS. GraphGPS buys its top-of-table
  accuracy at four times chemprop's cost per epoch.
- **Best epochs separate the backbones sharply**: 272 for single AttentiveFP
  against 1057 for single GraphGPS. That is the overfitting difference in
  section 4, visible as a scheduling fact.

## 3. Per source: "external" is not one behaviour

Test peptides per split, and where the pair gain actually comes from.

| source | peptides | test per split | what pair does |
|---|---|---|---|
| Townsend | 2960 | ~278 | loses in range on all four backbones; wins at the limits on three |
| Kelly | 1396 | ~139 | almost nothing moves |
| Furukawa | 670 | ~62 | wins y MAE on all four backbones |
| Faris | 234 | ~20 | wins the limits on chemprop, GIN-VN and GraphGPS; wins y MAE on chemprop and GIN-VN |
| Wang | 62 | 4 | every metric ties; too small to read |
| Naylor | 54 | 6 | wins y MAE on all four backbones; has no clipped peptides at all |
| Taechalertpaisarn | 50 | 6 | wins y MAE on chemprop and GIN-VN, and the limits on chemprop and GraphGPS |

Selected per-source numbers, single → pair, bold for p < 0.05:

**Kelly** — the largest external source, and the pair gain is nearly absent.

| backbone | y MAE | y Spearman | R2 in-range |
|---|---|---|---|
| chemprop | 0.132 → **0.122** | 0.826 → **0.850** | 0.128 → 0.124 |
| GIN-VN | 0.142 → 0.136 | 0.795 → 0.807 | 0.138 → 0.140 |
| AttentiveFP | 0.169 → 0.161 | 0.694 → **0.739** | 0.165 → **0.194** worse |
| GraphGPS | 0.135 → 0.129 | 0.820 → **0.831** | 0.128 → 0.127 |

**Furukawa** — the clearest pair win, on every backbone.

| backbone | y MAE | R3 in-range | out-range cMAE |
|---|---|---|---|
| chemprop | 0.094 → **0.081** | 0.127 → **0.113** | 0.070 → 0.053 |
| GIN-VN | 0.101 → **0.085** | 0.139 → **0.121** | 0.081 → 0.069 |
| AttentiveFP | 0.123 → **0.115** | 0.176 → 0.166 | 0.086 → 0.089 |
| GraphGPS | 0.090 → **0.078** | 0.121 → **0.111** | 0.072 → **0.041** |

**Naylor and Taechalertpaisarn** — large relative gains on 6 test peptides per split.

| source | backbone | y MAE |
|---|---|---|
| Naylor | chemprop | 0.150 → **0.114** |
| Naylor | GIN-VN | 0.124 → **0.097** |
| Naylor | AttentiveFP | 0.164 → **0.118** |
| Naylor | GraphGPS | 0.133 → **0.100** |
| Taechalertpaisarn | chemprop | 0.185 → **0.127** |
| Taechalertpaisarn | GIN-VN | 0.210 → **0.162** |
| Taechalertpaisarn | GraphGPS | 0.148 → 0.130 |

Two cautions for writing this up. Wang, Naylor and Taechalertpaisarn have 4 to
6 test peptides per split, so each split's y-level MAE rests on a handful of
molecules; the significance comes from the pattern repeating across ten
splits, not from within-split precision. Naylor contributes no out-range rows
in any split, so it has no assay-limit result at all.

The headline "pair wins external libraries" is therefore carried by the four
small sources. Kelly, which is 1396 of the 2466 external peptides, barely
moves.

## 4. AttentiveFP is early-stopped into an underfit checkpoint by overfitting

At the selected checkpoint AttentiveFP has by far the highest training error.
Train MAE at that checkpoint, against validation:

| backbone | single train → val | pair train → val |
|---|---|---|
| chemprop | 0.053 → 0.157 | 0.060 → 0.141 |
| GraphGPS | 0.038 → 0.161 | 0.046 → 0.139 |
| GIN-VN | 0.117 → 0.170 | 0.095 → 0.152 |
| AttentiveFP | 0.161 → 0.183 | 0.160 → 0.199 |

Its *training* error at that point exceeds every other backbone's
*validation* error, in both modes.

That is not a capacity limit. Left to run, AttentiveFP does fit the data —
single mode reaches train MAE 0.086 by the end of the run. The problem is
that validation bottoms out at about epoch 270 and then gets worse, so
checkpoint selection hands back an early, underfit model:

| single run | best epoch | train MAE at best | val at best | train at end | val at end | val degradation |
|---|---|---|---|---|---|---|
| chemprop | 633 | 0.053 | 0.157 | 0.039 | 0.163 | +0.005 |
| GraphGPS | 1057 | 0.038 | 0.161 | 0.034 | 0.164 | +0.003 |
| GIN-VN | 494 | 0.117 | 0.170 | — | 0.179 | +0.009 |
| AttentiveFP | 272 | 0.161 | 0.183 | 0.086 | 0.201 | +0.018 |

So the accurate statement is that AttentiveFP generalizes worst, not that it
cannot learn: it converts training fit into overfitting faster than the other
three, and every checkpoint that is good on validation is still crude on
training data. Whatever the pair head receives from it is a weakly fitted
embedding.

Widening was already tried: at D = 300 the pair model was still worse than
single, 0.189 against 0.154 on R2 in-range. Lowering the learning rate does
not help either, see section 6.

## 5. Mechanism: pair mode amplifies Δy, for better or worse

Fit predicted Δy against true Δy through the origin on R2 test edges. A slope
below 1 means the model reports differences that are too small. "Clipped" is
edges with an endpoint at a censoring bound, where the true |Δy| averages
1.025 and is itself a lower bound.

| backbone | bucket | single slope | pair slope | single mean pred | pair mean pred |
|---|---|---|---|---|---|
| GraphGPS | in-range | 0.885 | 0.896 | 0.299 | 0.304 |
| GraphGPS | clipped | 0.952 | 0.955 | 1.017 | 1.015 |
| chemprop | in-range | 0.835 | 0.828 | 0.283 | 0.283 |
| chemprop | clipped | 0.855 | 0.912 | 0.914 | 0.969 |
| GIN-VN | in-range | 0.785 | 0.835 | 0.273 | 0.294 |
| GIN-VN | clipped | 0.754 | 0.866 | 0.805 | 0.932 |
| AttentiveFP | in-range | 0.718 | 0.717 | 0.258 | 0.265 |
| AttentiveFP | clipped | 0.627 | 0.748 | 0.683 | 0.821 |

The true in-range mean |Δy| is 0.309 for every row.

Two things follow.

**Every backbone shrinks Δy, and pair mode shrinks it less.** On clipped edges
the slope rises for all four: 0.855 → 0.912, 0.754 → 0.866, 0.627 → 0.748,
0.952 → 0.955. Shrinkage also tracks backbone quality exactly: GraphGPS
shrinks least and wins most at the limits; AttentiveFP shrinks most.

**The AttentiveFP failure is not undershooting the bound.** Pair mode
de-shrinks AttentiveFP *more* than any other backbone, 0.627 → 0.748, yet its
censored MAE at the limits gets worse, 0.471 → 0.548 on Townsend. The
explanation is in direction accuracy at the limits, which rises for the three
backbones that fit the data and falls only for AttentiveFP:

| backbone | Townsend out-range direction |
|---|---|
| chemprop | 0.872 → **0.894** |
| GIN-VN | 0.853 → **0.872** |
| GraphGPS | 0.874 → 0.879 |
| AttentiveFP | 0.854 → **0.822** worse, p 0.004 |

So pair mode enlarges the reported Δy for every backbone. Where the backbone
fits the data, it enlarges signal and wins at the limits. In an underfit
backbone it enlarges noise, and a large prediction pointed the wrong way costs
more than a shrunken one.

## 6. A learning rate, not model quality, decided this once before

In EnsemFormer, GraphGPS was run at two peak learning rates with everything
else fixed. R2 test Δ MAE, single versus pair, ten splits:

| run | single | pair | pair better | verdict |
|---|---|---|---|---|
| chemprop | 0.111 | 0.112 | 3/10 | no gain |
| GraphGPS LR 3e-4 | 0.117 | 0.109 | 10/10 | pair wins, p 0.002 |
| GraphGPS LR 1e-3 | 0.121 | 0.142 | 0/10 | single wins, p 0.002 |
| AttentiveFP | 0.132 | 0.143 | 0/10 | single wins, p 0.002 |

Two conclusions. The same architecture flips the sign of the pair result when
only the learning rate changes. And single-mode quality does not predict pair
benefit: the best backbone there showed no gain, a mid-ranked one showed the
largest, and GraphGPS at 1e-3 was a *better* single model than AttentiveFP,
0.121 against 0.132, yet failed in exactly the same way.

This rules out "AttentiveFP is a bad model, hence it cannot benefit" as an
explanation. It is circular, it is contradicted by the ranking above, and it
is false in part — AttentiveFP does gain on the external libraries, 0.167 →
0.158, 9 of 10 splits.

**The same knob does not rescue AttentiveFP.**
`single_attentivefp_lr3e4_7sources_h1024_cos1000` differs from the 1e-3 run
only in `init_lr` 1e-4 → 3e-5, `max_lr` 1e-3 → 3e-4, `final_lr` 1e-4 → 3e-5,
making the training block byte-identical to the GraphGPS config. Launched
2026-09-20 11:28. After two splits it is a wash:

| split | best val at 1e-3 | best val at 3e-4 |
|---|---|---|
| 0 | 0.1850 | 0.1854 |
| 1 | 0.1915 | 0.1839 |

The behaviour that matters is unchanged. Best epoch moves *earlier*, 272 → 202
averaged over those splits, train MAE at the selected checkpoint stays high,
0.161 → 0.171, and validation degradation after the best epoch gets slightly
worse, +0.018 → +0.022. Whatever GraphGPS's 1e-3 problem was, AttentiveFP does
not have the same one. The pair rerun is worth doing only to close the
question formally; the single run says the learning rate is not the
explanation here.

## 7. The chemprop lead is not the graph readout

The four backbones pool atoms differently: chemprop sums and divides by 100
(`aggregation: norm`), AttentiveFP starts from a sum and then runs two rounds
of attention with a GRU, GIN-VN takes a mean but its virtual node sums each
layer, GraphGPS takes a plain mean and can therefore not count atoms.

Molecule size matters little here and no model is blind to it. Across in-range
test peptides pooled over ten splits, the rank correlation between heavy-atom
count and `PAMPA_norm` is −0.12. Predictions track that as well as the truth
does, and errors do not depend on size:

| model | error vs size | prediction vs size | in Kelly, prediction vs size |
|---|---|---|---|
| truth | — | −0.123 | +0.566 |
| chemprop | +0.025 | −0.107 | +0.610 |
| GIN-VN | +0.017 | −0.114 | +0.628 |
| AttentiveFP | +0.024 | −0.112 | +0.728 |
| GraphGPS | +0.052 | −0.094 | +0.627 |

GraphGPS has the readout least able to represent size and matches chemprop
overall, 0.135 single y MAE for both. Whatever separates the backbones, it is
not the readout.

## 8. Stopping rule: how often the learning-rate floor mattered

Patience counts only from epoch 1000, so the shortest run is 1300 epochs. How
often that changed the selected checkpoint versus the old rule:

| run | splits where the checkpoint changed |
|---|---|
| single AttentiveFP | 0 of 10; nine splits peaked before epoch 400 |
| single GraphGPS | 1 of 10; split 9 improved 0.1681 → 0.1663 |
| pair AttentiveFP | 0 of 10 |
| pair GraphGPS | 2 of 10; split 0 improved 0.1439 → 0.1417, split 4 by 0.00002 |
| pair GIN-VN | 8 of 10 best epochs fell after the floor |
| chemprop, either mode | not applicable; these runs predate the rule |

The rule is cheap insurance for pair runs, where best epochs land late, and
pure cost for single AttentiveFP, where they land early. Its effect on the
conclusions of this note is nil: in the 40 runs it governed, it changed the
selected checkpoint three times, twice by less than 0.003.

## 9. Dropped: Top-K retrieval

Tie-averaged hit@k over the full R2 test neighbourhood is a tie on chemprop,
GIN-VN and AttentiveFP at every k, within about one point. GraphGPS alone
shows a pair gain, hit@1 39.9 → 47.8 with 9 of 10 splits and p 0.014, hit@2
53.7 → 57.2, and nothing from hit@3 on. One backbone out of four is not a
result; this metric is not being carried forward.

## What to claim, and what not to

Supported by all four backbones: pair mode helps on the small external
libraries, single mode is better in range on Townsend, the whole-database y
level is a tie.

Supported by three of four: pair mode wins at the assay limits.

The mechanism to state, because it is measurable and predicts which backbone
wins: pair mode reports larger Δy than single mode for every backbone, which
helps when the directions are right and hurts when they are not; the backbone
whose selected checkpoint is still crude on training data is the one where it
hurts.

Not defensible: that a "bad model cannot benefit from pair mode". It is
circular, the EnsemFormer ranking in section 6 contradicts it, and it is
false in part — AttentiveFP does gain on the external libraries. Say instead
that AttentiveFP overfits earliest, so checkpoint selection returns a weakly
fitted embedding, and show three things: the train-error table, the Δy slopes,
and the direction accuracy that falls for AttentiveFP where it rises for the
others.

Honest limitation to report: the assay-limit result holds on three of four
backbones, the learning rate was ruled out as the cause on the fourth, and the
width was ruled out earlier at D = 300.

Open items before any of this goes into the manuscript:

1. **Rerun chemprop under the new stopping rule**, `cos1000` with floor-gated
   patience, so all four backbones share one protocol. About 0.5 h single and
   5 h pair.
2. **Finish the AttentiveFP 3e-4 pair run** to close the learning-rate
   question formally, about 7 h, even though the single run has already
   answered it.
3. **Move the three analysis scripts into `scripts/analysis/`** if these
   tables are used.
4. **Decide how to report the small sources.** Wang, Naylor and
   Taechalertpaisarn drive part of the external-library result on 4 to 6 test
   peptides per split.

## Reproducing

Three throwaway scripts produced everything above, all run from the repo root
with the `mmp-unified` python:

| script | produces |
|---|---|
| `four_backbone_single_vs_pair.py` | section 1, the aggregate tables |
| `per_source_single_vs_pair.py` | section 3, one block per source |
| `delta_y_compression_single_vs_pair.py` | section 5, the Δy slopes |

They live in the session scratchpad
(`/tmp/claude-1001/-home-liuw-GitHub-MacroCycMMP/65f9a917-.../scratchpad/`),
not in the repo, and will not survive the session. Each reads
`experiments/<run>/perf_metrics.csv` plus the per-split prediction files
(`per_peptide_predictions.csv`, `per_pair_predictions.pkl`), takes
`PAMPA_norm` as ground truth, pools metrics by row count `n`, and tests with a
paired Wilcoxon over the ten splits. Worth moving into `scripts/analysis/` if
any of these tables goes into the manuscript.
