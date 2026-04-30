# D/L flip effect on PAMPA permeability — ground truth

Three-way categorisation of every pure D/L-flip pair across the
CycPeptMPDB-4D dataset by the sign of the D->L stereo flip's effect on
measured PAMPA permeability.

Inputs: `<source>_pairs.pkl[category=='D/L flip']` for the 5 sources.
Script: `scripts/data_analysis/dl_flip_effect_signs.py`.

## Sign convention

For each pair, `decode_monomer` identifies the D-stereo and L-stereo
peptide, then

```
delta_DL = pampa(L) - pampa(D)
```

so positive means L is more permeable than D — **D->L flip raises
PAMPA**. This is the negation of the Townsend SI Tables S4/S5 convention
(which uses L->D); we use D->L because that's the direction we care about
("does flipping a D residue to L help permeability?").

## Three-way bucketing (tau = 0.3)

tau = 0.3 ~ 1sigma for the difference of two independent Lokey-lab PAMPA
measurements. Pairs within +/-tau of zero are treated as within noise.

| bucket           | rule        | meaning                  |
| ---------------- | ----------- | ------------------------ |
| **positive**     | delta > +0.3    | D->L raises PAMPA         |
| **hard to tell** | \|delta\| <= 0.3 | within measurement noise |
| **negative**     | delta < -0.3    | D->L lowers PAMPA         |

## Aggregate (n = 7,268)

| bucket       | count |     % |
| ------------ | ----: | ----: |
| positive     | 1,761 | 24.2% |
| hard to tell | 3,878 | 53.4% |
| negative     | 1,629 | 22.4% |

`delta` distribution: mean **+0.024**, median **+0.010**, std **1.12**.

## By source

| source   | positive |  hard | negative | total |  %pos |  %neg | mean delta |
| -------- | -------: | ----: | -------: | ----: | ----: | ----: | -----: |
| Wang     |        2 |     0 |        2 |     4 | 50.0% | 50.0% | -0.422 |
| Naylor   |        — |     — |        — |     0 |     — |     — |      — |
| Furukawa |      128 |   257 |      101 |   486 | 26.3% | 20.8% | +0.083 |
| Kelly    |      461 | 1,237 |      510 | 2,208 | 20.9% | 23.1% | -0.015 |
| Townsend |    1,170 | 2,384 |    1,016 | 4,570 | 25.6% | 22.2% | +0.037 |

Wang has too few pairs to read. Naylor's library design fixes the D/L
state at every position, so pure D/L flips don't exist there.

## By residue family at the flipping position

| family  | positive |  hard | negative | total |  %pos |  %neg |     mean delta |
| ------- | -------: | ----: | -------: | ----: | ----: | ----: | ---------: |
| F (Phe) |       29 |    37 |       16 |    82 | 35.4% | 19.5% | **+0.226** |
| A (Ala) |      157 |   216 |       87 |   460 | 34.1% | 18.9% | **+0.144** |
| P (Pro) |      585 | 1,192 |      512 | 2,289 | 25.6% | 22.4% |     +0.064 |
| NMe-L   |      345 | 1,170 |      353 | 1,868 | 18.5% | 18.9% |     +0.029 |
| NMe-A   |      136 |   340 |      123 |   599 | 22.7% | 20.5% |     -0.003 |
| L (Leu) |      509 |   923 |      538 | 1,970 | 25.8% | 27.3% | **-0.056** |

## By (source, position) — positions with > 50 pairs

| source   |            position | total |      %pos |      %neg |     mean delta |
| -------- | ------------------: | ----: | --------: | --------: | ---------: |
| Furukawa |      1 (R¹ peptide) |   162 | **53.7%** |      9.9% | **+0.369** |
| Furukawa |            3 (Leu^3) |   162 |      6.8% | **34.0%** | **-0.162** |
| Furukawa |            5 (Pro⁵) |   162 |     18.5% |     18.5% |     +0.042 |
| Kelly    |     2 (Pro¹ sublib) |   305 |     25.9% |     15.1% |     +0.078 |
| Kelly    |   3 (MeLeu^2 sublib) |   291 |     18.6% |     21.6% |     -0.030 |
| Kelly    |    5 (variable Leu) |   296 |     14.2% | **36.1%** | **-0.193** |
| Kelly    |    6 (variable Leu) |   286 |     22.4% |     24.5% |     -0.001 |
| Kelly    |    7 (variable Leu) |   284 |     16.9% |     25.4% |     -0.088 |
| Kelly    |    8 (variable Ala) |   300 |     15.0% |     20.7% |     -0.014 |
| Kelly    |     9 (Leu⁸ sublib) |   220 | **32.7%** |     16.4% |     +0.112 |
| Kelly    |    10 (Pro⁹ sublib) |   226 |     25.2% |     23.9% |     +0.059 |
| Townsend | 1 (mostly Pro¹ hep) |   874 |     20.8% |     27.9% | **-0.149** |
| Townsend |                   2 |   744 |     25.8% |     21.1% |     +0.056 |
| Townsend |                   3 |   751 | **29.8%** |     19.7% | **+0.170** |
| Townsend |                   4 |   785 |     28.3% |     22.4% |     +0.091 |
| Townsend |     5 (mostly Pro⁵) |   898 |     27.1% |     18.8% | **+0.166** |
| Townsend |                   6 |   518 |     20.7% |     23.6% | **-0.176** |

Kelly position numbers count from sequence index 1 (`ac-`); scaffold
positions 1–9 correspond to sequence positions 2–10.

## Takeaways

1. **D->L flip is mostly neutral.** 53% of pairs sit within +/-0.3 log
   units (the ~1sigma noise floor); 24% positive vs 22% negative makes the
   tails roughly balanced. Mean delta ~ +0.02 across the whole dataset.
   Single D/L flips are not a reliable lever in either direction *at the
   dataset level*.

2. **Residue identity matters more than stereo sign in isolation.**
   Phe (+0.23) and Ala (+0.14) lean toward L being more permeable;
   unmethylated Leu (-0.06) is the only family where D is on average
   slightly preferred. All effect sizes are < 0.25 log units.

3. **N-methylation flattens the effect** (NMe-L +0.03, NMe-A -0.003 vs
   non-methylated L -0.06, A +0.14). Once the backbone NH is removed,
   the H-bond donor that drives stereo-dependent IMHB topology is gone,
   so stereo at that position barely matters for permeability.

4. **Position is more informative than residue.** Strongest direction
   effects, all > |0.15| log units:

   | direction  | source / position                | mean delta |    n |
   | ---------- | -------------------------------- | -----: | ---: |
   | D->L raises | Furukawa pos 1 (R¹ peptide)      |  +0.37 |  162 |
   | D->L raises | Townsend pos 3                   |  +0.17 |  751 |
   | D->L raises | Townsend pos 5                   |  +0.17 |  898 |
   | D->L lowers | Kelly pos 5 (variable Leu)       |  -0.19 |  296 |
   | D->L lowers | Townsend pos 6                   |  -0.18 |  518 |
   | D->L lowers | Furukawa pos 3 (Leu^3)            |  -0.16 |  162 |
   | D->L lowers | Townsend pos 1 (mostly hep Pro¹) |  -0.15 |  874 |

   Different positions in the same scaffold prefer opposite stereo,
   consistent with the standard cyclic peptide model: the permeable
   conformation needs specific stereo at specific sites to place
   beta-turns and intramolecular H-bonds correctly. Any single flip is
   good or bad depending on whether it aligns with the conformational
   preference at that site. The data is consistent with this framework
   but does not prove the mechanism for any specific position —
   scaffold-aware analysis (MD or NMR per molecule) would be needed for
   that.

## Files

| file                                                             | content                                  |
| ---------------------------------------------------------------- | ---------------------------------------- |
| `scripts/data_analysis/dl_flip_effect_signs.py`                                | analysis script (parameterised by `TAU`) |
| `/home/liuw/GitHub/Data/CycPeptMPDB_4D/dl_flip_effect_signs.log` | full tabular output                      |

## Model agreement (chemprop DMPNN baseline)

How often does the chemprop 2.x baseline (model card:
[`chemprop-dmpnn-baseline.md`](chemprop-dmpnn-baseline.md))
predict the same 3-way bucket as ground truth, on the same pairs?

**Setup.** For each pure D/L-flip pair where both peptides are in the
test set of the same stratified split (`cotest`), look up the chemprop
PAMPA_norm prediction for both, then bucket both true and predicted
delta in PAMPA_norm space. Threshold harmonisation: ground truth uses
tau_raw = 0.3; PAMPA_norm scales raw by 0.5 in the unclipped range, so
**tau_norm = 0.15** is the matched cutoff.

**Sample.** 765 (pair, split) observations across 4 sources
(732 unique pairs; ~10% of pairs are cotest in two splits and contribute
two rows). Naylor: 0 (no D/L flips by design). Wang: 1 (too few to
break out).

Distributions of delta (PAMPA_norm units):

|      |    mean |  median |   std |  \|mean\| |
| ---- | ------: | ------: | ----: | --------: |
| true | +0.0066 | +0.0050 | 0.345 | **0.213** |
| pred | +0.0063 | +0.0010 | 0.150 | **0.111** |

The model regresses toward zero: predicted \|delta\| is roughly half of true
\|delta\|. Means are equal — no systematic bias.

### Overall confusion matrix (n = 765)

|                     | pred = positive | pred = hard | pred = negative | total |
| ------------------- | --------------: | ----------: | --------------: | ----: |
| **true = positive** |          **62** |         116 |               1 |   179 |
| **true = hard**     |              44 |     **355** |              47 |   446 |
| **true = negative** |               9 |          92 |          **39** |   140 |
| **total**           |             115 |         563 |              87 |   765 |

Headline metrics:

- **3-way bucket accuracy**: 456 / 765 = **59.6 %**.
- **Sign accuracy when both committed**: 101 / 111 = **91.0 %**.

  This metric uses only the four corner cells of the confusion matrix —
  pairs where both sides committed to a non-hard bucket:

  |                     | pred = positive | pred = negative |
  | ------------------- | --------------: | --------------: |
  | **true = positive** |        **62** ✓ |             1 ✗ |
  | **true = negative** |             9 ✗ |        **39** ✓ |

  101 = 62 + 39 (directions agree); 111 = sum of the four cells.

  In words: **when chemprop commits to a direction (predicted \|delta\| >
  0.15) AND ground truth is clearly directional (true \|delta\| > 0.15),
  the model gets the sign right 91 % of the time.** This isolates "when
  both have a real opinion, do they agree?" from the noisier question
  "does the model speak up at all?"

  The 654 excluded pairs split:
  - **563** the model said "hard" (\|pred delta\| <= 0.15) — declined to
    commit. The largest category by far.
  - **91** the model committed but truth was hard (44 pred-positive +
    47 pred-negative against true=hard) — pred called a direction but
    the actual difference was within noise.

  The 10 disagreements skew 9-vs-1 toward false-positive (pred says
  D->L raises PAMPA, truth says it lowers) — a small over-confidence in
  the D->L-helps direction.
- **Pearson r on continuous delta**: +0.343.
- **MAE on delta**: 0.200 (PAMPA_norm units).

Most of the 3-way accuracy comes from agreeing that hard cases are hard
(355 / 446 = 80 % of true-hard cases get pred = hard). When truth is
positive, the model commits correctly only 35 % of the time (62 / 179);
when truth is negative, 28 % (39 / 140). The rest get parked in "hard"
because the model's predicted magnitude is too small to clear +/-0.15.

### By source

| source   |    n | unique pairs | 3-way acc | sign acc (both committed) | Pearson r |   MAE |
| -------- | ---: | -----------: | --------: | ------------------------: | --------: | ----: |
| Furukawa |   50 |           49 |     0.720 |         16/16 = **1.000** |    +0.708 | 0.124 |
| Kelly    |  222 |          211 |     0.635 |             31/34 = 0.912 |    +0.530 | 0.146 |
| Townsend |  492 |          471 |     0.567 |             54/61 = 0.885 |    +0.263 | 0.232 |
| Wang     |    1 |            1 |         — |                         — |         — |     — |

Furukawa is the cleanest — only one library scaffold, perfect sign
agreement on the 16 committed pairs. Townsend is the largest and the
hardest — most diverse vocabulary (peptoids, beta-homo-Phe), lowest
correlation, highest MAE.

### By residue family at the flipping position

| family  |    n | 3-way acc | sign acc (both committed) | Pearson r |   MAE |
| ------- | ---: | --------: | ------------------------: | --------: | ----: |
| A (Ala) |   53 |     0.679 |           6/6 = **1.000** |    +0.294 | 0.154 |
| NMe-A   |   75 |     0.693 |               7/8 = 0.875 |    +0.245 | 0.207 |
| L (Leu) |  190 |     0.605 |             43/46 = 0.935 |    +0.517 | 0.210 |
| NMe-L   |  198 |     0.596 |             16/17 = 0.941 |    +0.318 | 0.163 |
| P (Pro) |  244 |     0.545 |             27/32 = 0.844 |    +0.235 | 0.231 |

Pro flips are hardest — lowest 3-way accuracy and lowest sign accuracy.
Pro has no backbone NH donor, so its stereo effect on permeability is
small in magnitude (mean \|true delta\| ~ 0.06 in raw PAMPA from the
ground-truth section, the lowest of any family), and the model has the
least signal to work with.

### Takeaways for the model

1. **The model captures direction, not magnitude.** When chemprop
   commits to a direction (predicted \|delta\| > 0.15), it gets the sign
   right ~91 % of the time. But it commits on only 14 % of pairs (111 /
   765); the other 86 % get a "hard" prediction.
2. **Predicted magnitudes are systematically half of true magnitudes**
   (\|mean delta\|: 0.111 pred vs 0.213 true). Classic regression-to-mean
   for a model trained with MAE loss on a noisy target — the model
   under-commits to extreme values.
3. **Per-source pattern matches data difficulty.** Furukawa (one
   scaffold, fewest residue types) -> sign acc 100 %. Townsend (largest,
   most diverse vocabulary) -> sign acc 89 %, Pearson r 0.26. The
   regression-to-mean effect is uniform across sources.
4. **Pro flips are the model's weakest category** — small ground-truth
   signal, smallest committed predictions, lowest sign accuracy.
   N-methylation flattens the effect on both sides (Pro has no NH;
   NMe-Leu / NMe-Ala remove the donor) — these are also where the model
   has the least to learn.

## Out of scope (future sections)

- **Threshold sensitivity** (tau = 0.10 vs 0.20).
- **Decomposition by sub-library / library / position**.
- **Multi-property pairs** (D/L flip + methylation, D/L flip + residue
  substitution, etc.) — same 3-way analysis on the other 6 of the 7
  categories.
- **Other models** — once CycloFormer / EGNN / SE3T baselines are run
  on the same test sets, add their `dl_flip_pair_predictions.pkl`
  outputs and compare directly.
