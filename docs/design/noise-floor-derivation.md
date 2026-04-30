# PAMPA pair-difference noise floor

How big a measured PAMPA difference between two cyclic peptides counts as
"real signal" rather than measurement noise? This doc derives the noise
floor from replicate-measurement statistics and converts it into a
decisive threshold for the 3-way direction call used in
[`mmp_category_report.py`](../../scripts/model_performance_analysis/mmp_category_report.py) and the
`P_improve` formula in
[`matched-molecular-pair-validation.md`](matched-molecular-pair-validation.md).

## Setup

Suppose we have a calibration dataset of `N` peptides, each measured
twice. Let `X_1, X_2` be the two replicate measurements for one peptide.
Assume both are i.i.d. with the same mean and the same single-measurement
SD `sigma`:

    X_1, X_2 ~ i.i.d. Normal(mu, sigma^2)

Inputs to the derivation: the empirical **mean of `|X_1 - X_2|`** across
peptides — call it `E[|D|]` — derived from the replicate data.

The goal is to convert `E[|D|]` into a **decisive threshold** `epsilon`
for the 3-way classification of a new pair of peptides:

- `delta_pred > +epsilon` -> peptide `B` is more permeable
- `delta_pred < -epsilon` -> peptide `B` is less permeable
- `|delta_pred| <= epsilon` -> "hard to tell" (within noise)

## Step 1 — single-measurement SD from replicate `|D|`

The replicate difference `D = X_1 - X_2` has

    E[D] = 0,    Var(D) = 2 * sigma^2,    SD(D) = sigma * sqrt(2).

`D` is normal around 0, so `|D|` follows a half-normal distribution.
Why: for any `y >= 0`, the event `{|D| <= y}` equals `{-y <= D <= y}`,
so by symmetry of `D` around 0 the density of `|D|` at `y` is just *twice*
the density of `D` at `y` — folding the negative tail onto the positive.
The scale parameter is preserved (folding doubles density but doesn't rescale),
so `|D|` is half-normal with the same scale `SD(D) = sigma * sqrt(2)`:

    f_|D|(y) = (2 / (SD(D) * sqrt(2 * pi))) * exp(-y^2 / (2 * SD(D)^2)),    y >= 0.

Mean of a half-normal with scale `s` is `s * sqrt(2 / pi)` (direct integration of `y * f`):

    E[|D|] = SD(D) * sqrt(2 / pi)
           = sigma * sqrt(2) * sqrt(2 / pi)
           = sigma * (2 / sqrt(pi))
           ~ 1.128 * sigma.

Solving for `sigma`:

    sigma = E[|D|] / (2 / sqrt(pi)) = E[|D|] * (sqrt(pi) / 2) ~ 0.886 * E[|D|]

**Interpretation note.** The factor `0.886` is correct *only if the input
is `E[|D|]`* (the mean absolute pair difference). If the source instead
reports `SD(D)` (the std of pair differences), then
`SD(D) = sigma * sqrt(2)` already and no half-normal correction
is needed. Conflating the two double-corrects and underestimates `sigma`
by ~13%. See the worked example below for which interpretation we use here.

## Step 2 — standard error of the difference of two single measurements

For two new peptides `A, B` each measured **once**, no averaging:

    SE_diff = sqrt(sigma^2 + sigma^2) = sigma * sqrt(2)

`delta_true = X_B - X_A` is normal with mean `mu_B - mu_A`
and SD `SE_diff`. If the *true* permeabilities are equal
(`mu_B = mu_A`), the observed `delta` is centred at 0 with this SD.

## Step 3 — decisive threshold (3-way direction call)

Setting symmetric thresholds `+/- epsilon` around 0, the
"hard to tell" zone covers

    P(|D| <= epsilon | mu_B = mu_A) = 2 * Phi(epsilon / SE_diff) - 1.

Choose a coverage `1 - alpha` (the desired false-positive rate `alpha`
on direction calls when the truth is zero):

    epsilon / SE_diff = Phi^{-1}(1 - alpha / 2)
    =>  epsilon = z_{1 - alpha/2} * SE_diff

This is the **two-sided** `z`-quantile because the 3-way framing tests
both tails simultaneously. Common values, in units of
`SE_diff`:

| coverage `1 - alpha` | `z_{1 - alpha/2}` |
| -------------------- | ----------------- |
| 50 %                 | 0.674             |
| 68 % (~ 1 sigma)     | 1.000             |
| 80 %                 | 1.282             |
| **90 %**             | **1.645**         |
| 95 %                 | 1.960             |
| 99 %                 | 2.576             |

## Worked example

The Furukawa 2016 SI Table 1 reports an intra-report PAMPA variability of
`0.206 +/- 0.191` on `N = 21` peptides (also listed in
[`source-aware-training-and-eval.md`](source-aware-training-and-eval.md)
as the only intra-report estimate available within 4D.csv).

We adopt `0.206` as `E[|D|]` (the mean absolute pair difference across
those 21 replicate pairs); the alternative reading — that `0.206` is the
`SD` of the pair differences — would skip the half-normal step
and yield `sigma_diff = 0.206` directly (i.e. `tau_90 ~ 0.34` raw / `0.17` scaled). The choice changes `tau` by ~20%; we use
the `E[|D|]` reading throughout the codebase.

Then:

- Step 1: `sigma ~ 0.206 * 0.886 ~ 0.183` raw.
- Step 2: `SE_diff ~ 0.183 * 1.414 ~ 0.259 ~ 0.26` raw.
- Step 3 at 90 % coverage: `epsilon = 1.645 * 0.26 ~ 0.43` raw.

So:
- A direction call `|delta_pred| > 0.43` has `< 10%` chance
  of arising from noise alone.
- A "hard to tell" call `|delta_pred| <= 0.43` covers
  `90%` of the noise distribution.

Equivalent in scaled `[-1, 1]` targets: divide by 2 (since
`scaled = (raw + 6) / 2` via
[`MMPLoader._transform_label`](../../src/mmp_loader.py)). At raw = 0.43,
scaled `~ 0.21`.

## Cross-checks against existing references

- [`matched-molecular-pair-validation.md`](matched-molecular-pair-validation.md)
  defines `P_improve = Phi(delta_pred / 0.26)`. The
  `0.26` here is exactly `SE_diff` from this
  derivation — i.e. it's the SD of the noise on a single pair difference.
  The formula reads: "what's the probability the sign is positive, given
  this `delta` and Gaussian noise of SD 0.26?"
- [`dl-flip-effect.md`](../experiments/dl-flip-effect.md) uses
  `tau = 0.3` as the boundary of the "hard to tell" zone.
  `tau / SE_diff = 0.3 / 0.26 ~ 1.15`,
  corresponding to coverage `2 * Phi(1.15) - 1 ~ 0.75` — i.e.
  `tau = 0.3` is roughly a 75 % "hard to tell" zone, **not** the 90 %
  zone. The doc's choice of `tau` is explicit
  (`tau ~ 1 sigma`) but doesn't carry tight false-positive
  control; treat it as a permissive cutoff, not a 90 %-confidence one.

## Choosing the threshold for the report

Pick coverage based on what false-positive rate is tolerable on
direction calls:

| Use case | Coverage | `epsilon` (raw) | `epsilon` (scaled) |
| -------- | -------- | --------------- | ------------------ |
| diagnostic exploration (cheap sign agreement) | 50 % | 0.18 | 0.09 |
| existing `dl-flip-effect.md` convention | ~75 % | 0.30 | 0.15 |
| **recommended default** | **90 %** | **0.43** | **0.21** |
| stricter | 95 % | 0.51 | 0.26 |
| publication-grade direction claim | 99 % | 0.67 | 0.34 |

The recommendation is **90 %** for `mmp_category_report.py`'s
`--decisive-threshold` default — restrictive enough to drop
noise-driven false positives, generous enough to surface real
direction signal.

## Caveats

- `sigma` here is the **raw measurement noise** floor under replicate
  statistics. It does **not** include systematic per-source assay bias
  (Lokey vs other labs) or peptide-specific variability beyond the
  Gaussian assumption.
- The half-normal estimator `sigma = E[|D|] * sqrt(pi) / 2` is
  consistent and unbiased only if `D` is exactly normal. For small `N`
  the estimate has its own sampling uncertainty (use the chi-squared
  estimator `sigma_hat^2 = (1 / (2N)) * sum(D_i^2)` if you want a
  proper confidence interval on `sigma` itself); for `N >= ~30`
  the half-normal estimator is fine.
- If replicate data is from a single source, `sigma` is that source's
  noise. Cross-source comparisons may need a larger `SE_diff`
  to absorb assay-bias variance — currently we treat all sources as
  having the same `sigma`.
