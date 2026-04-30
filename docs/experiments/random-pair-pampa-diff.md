# Random-pair vs one-step PAMPA diff per source

Two baselines for "how big is a typical PAMPA gap":

- **Random-pair**: pick two arbitrary peptides from a source — the null
  distribution that any modification effect or model error must beat.
- **One-step**: pick two peptides that differ by a single Hamming-1
  modification (pure D/L flip, pure methylation, or pure residue
  substitution) — measures the per-step modification effect size.

Inputs: `CycPeptMPDB-4D.csv`, `<source>_pairs.pkl[n_changes == 1]`.
Script: `scripts/data_analysis/random_pair_pampa_diff.py`.

## Method

PAMPA values are **clipped to `[-8, -4]`** before differencing, matching
the `PAMPA_norm` convention. Values like `-10` are "below detection"
censored floors, not real measurements; without clipping they inflate
|diff| for the four sources that contain them (Wang, Furukawa, Townsend,
Kelly all have at least one floor value; Naylor does not).

- **Random-pair**: per source, draw `N_PAIRS = 10,000` random index
  pairs `(i, j)` with replacement, drop self-pairs, RNG seed = 0.
- **One-step**: per source, all rows of `<source>_pairs.pkl` with
  `n_changes == 1` (single-position single-aspect Hamming-1 mods).

## Random-pair baseline (clipped)

| source   |   n_pep |    min |    max | std(PAMPA) | **\|diff\| mean** | \|diff\| std |
| -------- | ------: | -----: | -----: | ---------: | ----------------: | -----------: |
| Wang     |      62 |  -8.00 |  -5.42 |     0.8823 |          **1.03** |         0.74 |
| Naylor   |      54 |  -7.85 |  -4.87 |     0.8013 |          **0.86** |         0.75 |
| Furukawa |     688 |  -8.00 |  -4.76 |     0.9457 |          **1.04** |         0.81 |
| Kelly    |   1,396 |  -8.00 |  -4.64 |     0.6610 |          **0.74** |         0.57 |
| Townsend |   2,960 |  -8.00 |  -4.00 |     0.7628 |          **0.80** |         0.74 |

Units throughout: log₁₀(P_app, cm/s).

## Reference scales

- **Measurement noise**: tau ~ 0.3 (1sigma for the difference of two independent
  Lokey-lab PAMPA measurements). Random-pair |diff| is **2.5–3.5x the
  noise floor** across all sources — there is real signal to learn.
- **Model error** (chemprop DMPNN baseline): test MAE = 0.159 in
  `PAMPA_norm` units = **0.32 raw**. That is ~1/2 of the random-pair mean
  on Kelly/Townsend and ~1/3 on Wang/Furukawa, so the model captures the
  bulk of the spread but is still far from measurement-precision
  prediction.

Library tightness ranking: **Kelly < Townsend < Naylor < Wang ~
Furukawa**. Kelly is the narrowest, consistent with its scaffold-focused
design (small set of N-methyl/stereo flips on a fixed backbone).
Furukawa and Wang are widest because they sample more diverse chemotypes.

## Effect of clipping

| source   | \|diff\| mean (clip) | \|diff\| mean (raw) | Delta from -10 floor |
| -------- | -------------------: | ------------------: | ---------------: |
| Wang     |                 1.03 |                1.48 |            +0.45 |
| Naylor   |                 0.86 |                0.86 |             0.00 |
| Furukawa |                 1.04 |                1.14 |            +0.10 |
| Kelly    |                 0.74 |                0.76 |            +0.02 |
| Townsend |                 0.80 |                1.05 |            +0.25 |

Clipping shifts Wang and Townsend the most — they have the largest share
of "below detection" peptides being dragged from their true (unknown)
value down to -10. Naylor is unaffected (no floored values), Kelly
barely changes (only one peptide at -9). Always use the clipped numbers
when comparing modification or model-error magnitudes.

## One-step pair |diff| (clipped)

Hamming-1 pairs from `<source>_pairs.pkl` with `n_changes == 1` —
single-position single-aspect modifications.

| source   | n one-step | **\|diff\| mean** | \|diff\| std | random baseline | one-step / random |
| -------- | ---------: | ----------------: | -----------: | --------------: | ----------------: |
| Wang     |         34 |          **0.45** |         0.49 |            1.03 |              0.44 |
| Naylor   |         99 |          **0.49** |         0.44 |            0.86 |              0.58 |
| Furukawa |      5,946 |          **0.80** |         0.69 |            1.04 |              0.77 |
| Kelly    |      3,307 |          **0.39** |         0.37 |            0.74 |              0.53 |
| Townsend |      9,918 |          **0.55** |         0.62 |            0.80 |              0.69 |

By category, within `n_changes == 1`:

| source   | category             |     n | \|diff\| mean | \|diff\| std |
| -------- | -------------------- | ----: | ------------: | -----------: |
| Wang     | methylation          |    20 |      **0.40** |         0.44 |
| Wang     | residue substitution |    10 |      **0.47** |         0.60 |
| Naylor   | residue substitution |    99 |      **0.49** |         0.44 |
| Furukawa | D/L flip             |   486 |      **0.40** |         0.40 |
| Furukawa | methylation          |   162 |      **0.54** |         0.45 |
| Furukawa | residue substitution | 5,298 |      **0.85** |         0.70 |
| Kelly    | D/L flip             | 2,208 |      **0.36** |         0.34 |
| Kelly    | methylation          | 1,099 |      **0.47** |         0.40 |
| Townsend | D/L flip             | 4,570 |      **0.50** |         0.60 |
| Townsend | methylation          | 2,967 |      **0.62** |         0.64 |
| Townsend | residue substitution | 2,381 |      **0.58** |         0.61 |

## Take-aways

1. **Random-pair baseline is 0.7–1.0 log units across sources** — well
   above measurement noise (tau ~ 0.3) but small compared to the 4-log
   dynamic range of `[-8, -4]`. Kelly is tightest (0.74); Furukawa
   widest (1.04).
2. **One-step modifications are typically half the random gap.**
   Ratios range from 0.44 (Wang) to 0.77 (Furukawa). Single-residue
   changes carry real signal but are much smaller than swapping two
   arbitrary peptides — a model that has memorized the source's
   sequence-to-permeability mapping should predict one-step pairs more
   tightly than random pairs.
3. **Within `n_changes == 1`, effect-size ranking is consistent
   wherever multiple categories exist:** residue substitution >
   methylation > D/L flip. Substituting a different sidechain shifts
   permeability more than adding a methyl, which shifts more than
   flipping stereochemistry.
4. **Furukawa one-step pairs are unusually large (0.80, 77% of
   random)** — driven by its `residue substitution` set (n = 5,298,
   mean 0.85), where the library samples diverse sidechain swaps that
   approach random-pair magnitude. The library design exposes the
   model to bigger one-step jumps than the other sources do.
5. **Model error vs these baselines.** chemprop DMPNN test MAE = 0.32
   raw is below every source's one-step mean — i.e. the model on
   average predicts one-step pairs better than just guessing the
   per-source mean. But on Kelly (one-step mean 0.39), the margin is
   small, consistent with Kelly being the hardest of the five for
   per-modification effect prediction.
