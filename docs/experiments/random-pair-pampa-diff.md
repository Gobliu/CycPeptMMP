# Random-pair PAMPA diff baseline per source

For each CycPeptMPDB-4D source, what is the typical PAMPA gap between
two **randomly chosen** peptides? This is the null distribution that
modification-pair effects (D/L flip, methylation, residue substitution)
and model errors should be benchmarked against — if a modification class
or a model's MAE is comparable to random-pair |diff|, it carries no
signal.

Inputs: `CycPeptMPDB-4D.csv`.
Script: `scripts/random_pair_pampa_diff.py`.

## Method

For each source, draw `N_PAIRS = 10,000` random index pairs `(i, j)` with
replacement, drop self-pairs, compute `|PAMPA_i - PAMPA_j|`, and report
the mean and std of the resulting absolute differences. RNG seed = 0.

PAMPA values are **clipped to `[-8, -4]`** before differencing, matching
the `PAMPA_norm` convention. Values like `-10` are "below detection"
censored floors, not real measurements; without clipping they inflate
|diff| for the four sources that contain them (Wang, Furukawa, Townsend,
Kelly all have at least one floor value; Naylor does not).

## Result (clipped to `[-8, -4]`, canonical)

| source   |   n_pep |    min |    max | std(PAMPA) | **\|diff\| mean** | \|diff\| std |
| -------- | ------: | -----: | -----: | ---------: | ----------------: | -----------: |
| Wang     |      62 |  -8.00 |  -5.42 |     0.8823 |          **1.03** |         0.74 |
| Naylor   |      54 |  -7.85 |  -4.87 |     0.8013 |          **0.86** |         0.75 |
| Furukawa |     688 |  -8.00 |  -4.76 |     0.9457 |          **1.04** |         0.81 |
| Kelly    |   1,396 |  -8.00 |  -4.64 |     0.6610 |          **0.74** |         0.57 |
| Townsend |   2,960 |  -8.00 |  -4.00 |     0.7628 |          **0.80** |         0.74 |

Units: log₁₀(P_app, cm/s).

## Reference scales

- **Measurement noise**: τ ≈ 0.3 (1σ for the difference of two independent
  Lokey-lab PAMPA measurements). Random-pair |diff| is **2.5–3.5× the
  noise floor** across all sources — there is real signal to learn.
- **Model error** (chemprop DMPNN baseline): test MAE = 0.159 in
  `PAMPA_norm` units = **0.32 raw**. That is ~½ of the random-pair mean
  on Kelly/Townsend and ~⅓ on Wang/Furukawa, so the model captures the
  bulk of the spread but is still far from measurement-precision
  prediction.

Library tightness ranking: **Kelly < Townsend < Naylor < Wang ≈
Furukawa**. Kelly is the narrowest, consistent with its scaffold-focused
design (small set of N-methyl/stereo flips on a fixed backbone).
Furukawa and Wang are widest because they sample more diverse chemotypes.

## Effect of clipping

| source   | \|diff\| mean (clip) | \|diff\| mean (raw) | Δ from -10 floor |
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

## Take-aways

1. Across sources, picking two random peptides gives an expected PAMPA
   gap of **0.7–1.0 log units** — well above measurement noise but
   small compared to the full 4-log dynamic range of `[-8, -4]`.
2. Kelly is the tightest library; its small |diff| mean (0.74) means
   modification effects need to be compared against a low bar but also
   means the model gets less "free" signal-to-noise than on wider
   sources like Wang or Furukawa.
3. **D/L-flip vs random comparison.** A D/L flip is a *single*-residue
   perturbation; if it produced random-magnitude effects, the library
   would not generalize. The ratio
   `mean |δ_DL| / mean |diff|_random` measures how much smaller a D/L
   flip is than a random swap:

   | source   | D/L-flip mean \|δ\| | random \|diff\| (clipped) | ratio |
   | -------- | ------------------: | ------------------------: | ----: |
   | Furukawa |                0.42 |                      1.04 |  0.40 |
   | Kelly    |                0.37 |                      0.74 |  0.50 |
   | Townsend |                0.70 |                      0.80 |  0.88 |
   | Wang     |        1.19 (n = 4) |                      1.03 |  1.16 |

   Furukawa and Kelly D/L flips are 40–50% the size of random pair
   swaps — single-residue stereo flips are a small perturbation on
   their backbones. Townsend is much closer to its random baseline
   (88%), suggesting D/L flips on Townsend's library produce larger
   relative effects, consistent with the wider distribution and
   higher fraction of pairs with `|δ| > τ` reported in
   `docs/experiments/dl-flip-effect.md`. Wang has too few D/L pairs
   (n = 4) to read.
