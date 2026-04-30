# PAMPA pair-difference noise floor

How big a measured PAMPA difference between two cyclic peptides counts as
"real signal" rather than measurement noise? This doc derives the noise
floor from replicate-measurement statistics and converts it into a
decisive threshold for the 3-way direction call used in
[`mmp_category_report.py`](../../scripts/mmp_category_report.py) and the
`P_improve` formula in
[`matched-molecular-pair-validation.md`](matched-molecular-pair-validation.md).

## Setup

Suppose we have a calibration dataset of $N$ peptides, each measured
twice. Let $X_1, X_2$ be the two replicate measurements for one peptide.
Assume both are i.i.d. with the same mean and the same single-measurement
SD $\sigma$:

$$
X_1, X_2 \overset{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)
$$

Inputs to the derivation: the empirical **mean of $|X_1 - X_2|$** across
peptides — call it $E[|D|]$ — derived from the replicate data.

The goal is to convert $E[|D|]$ into a **decisive threshold** $\varepsilon$
for the 3-way classification of a new pair of peptides:

- $\Delta_{\text{pred}} > +\varepsilon$ → peptide $B$ is more permeable
- $\Delta_{\text{pred}} < -\varepsilon$ → peptide $B$ is less permeable
- $|\Delta_{\text{pred}}| \leq \varepsilon$ → "hard to tell" (within noise)

## Step 1 — single-measurement SD from replicate $|D|$

The replicate difference $D = X_1 - X_2$ has

$$
E[D] = 0, \qquad \mathrm{Var}(D) = 2\sigma^2, \qquad \mathrm{SD}(D) = \sigma\sqrt{2}.
$$

$D$ is normal around 0, so $|D|$ follows a half-normal distribution.
Why: for any $y \geq 0$, the event $\{|D| \leq y\}$ equals $\{-y \leq D \leq y\}$,
so by symmetry of $D$ around 0 the density of $|D|$ at $y$ is just *twice*
the density of $D$ at $y$ — folding the negative tail onto the positive.
The scale parameter is preserved (folding doubles density but doesn't rescale),
so $|D|$ is half-normal with the same scale $\mathrm{SD}(D) = \sigma\sqrt{2}$:

$$
f_{|D|}(y) = \frac{2}{\mathrm{SD}(D)\sqrt{2\pi}} \exp\!\left(-\frac{y^2}{2\,\mathrm{SD}(D)^2}\right), \quad y \geq 0.
$$

Mean of a half-normal with scale $s$ is $s\sqrt{2/\pi}$ (direct integration of $y \cdot f$):

$$
E[|D|] = \mathrm{SD}(D) \cdot \sqrt{\tfrac{2}{\pi}}
       = \sigma\sqrt{2} \cdot \sqrt{\tfrac{2}{\pi}}
       = \sigma \cdot \frac{2}{\sqrt{\pi}}
       \approx 1.128\,\sigma.
$$

Solving for $\sigma$:

$$
\boxed{\;\sigma = \frac{E[|D|]}{2 / \sqrt{\pi}} = E[|D|] \cdot \frac{\sqrt{\pi}}{2} \approx 0.886\,E[|D|]\;}
$$

**Interpretation note.** The factor $0.886$ is correct *only if the input
is $E[|D|]$* (the mean absolute pair difference). If the source instead
reports $\mathrm{SD}(D)$ (the std of pair differences), then
$\mathrm{SD}(D) = \sigma\sqrt{2}$ already and no half-normal correction
is needed. Conflating the two double-corrects and underestimates $\sigma$
by ~13%. See the worked example below for which interpretation we use here.

## Step 2 — standard error of the difference of two single measurements

For two new peptides $A, B$ each measured **once**, no averaging:

$$
\boxed{\;\mathrm{SE}_{\text{diff}} = \sqrt{\sigma^2 + \sigma^2} = \sigma\sqrt{2}\;}
$$

$\Delta_{\text{true}} = X_B - X_A$ is normal with mean $\mu_B - \mu_A$
and SD $\mathrm{SE}_{\text{diff}}$. If the *true* permeabilities are equal
($\mu_B = \mu_A$), the observed $\Delta$ is centred at 0 with this SD.

## Step 3 — decisive threshold (3-way direction call)

Setting symmetric thresholds $\pm\varepsilon$ around 0, the
"hard to tell" zone covers

$$
P\bigl(|D| \leq \varepsilon \mid \mu_B = \mu_A\bigr) = 2\Phi\!\left(\tfrac{\varepsilon}{\mathrm{SE}_{\text{diff}}}\right) - 1.
$$

Choose a coverage $1 - \alpha$ (the desired false-positive rate $\alpha$
on direction calls when the truth is zero):

$$
\frac{\varepsilon}{\mathrm{SE}_{\text{diff}}} = \Phi^{-1}\!\left(1 - \tfrac{\alpha}{2}\right)
\;\;\Longrightarrow\;\;
\boxed{\;\varepsilon = z_{1 - \alpha/2} \cdot \mathrm{SE}_{\text{diff}}\;}
$$

This is the **two-sided** $z$-quantile because the 3-way framing tests
both tails simultaneously. Common values, in units of
$\mathrm{SE}_{\text{diff}}$:

| coverage $1-\alpha$ | $z_{1-\alpha/2}$ |
| ------------------- | ---------------- |
| 50 %                | 0.674            |
| 68 % (≈ 1σ)        | 1.000            |
| 80 %                | 1.282            |
| **90 %**            | **1.645**        |
| 95 %                | 1.960            |
| 99 %                | 2.576            |

## Worked example

The Furukawa 2016 SI Table 1 reports an intra-report PAMPA variability of
$0.206 \pm 0.191$ on $N = 21$ peptides (also listed in
[`source-aware-training-and-eval.md`](source-aware-training-and-eval.md)
as the only intra-report estimate available within 4D.csv).

We adopt $0.206$ as $E[|D|]$ (the mean absolute pair difference across
those 21 replicate pairs); the alternative reading — that $0.206$ is the
$\mathrm{SD}$ of the pair differences — would skip the half-normal step
and yield $\sigma_{\text{diff}} = 0.206$ directly (i.e. $\tau_{90} \approx
0.34$ raw / $0.17$ scaled). The choice changes $\tau$ by ~20%; we use
the $E[|D|]$ reading throughout the codebase.

Then:

- Step 1: $\sigma \approx 0.206 \times 0.886 \approx 0.183$ raw.
- Step 2: $\mathrm{SE}_{\text{diff}} \approx 0.183 \times 1.414 \approx 0.259 \approx 0.26$ raw.
- Step 3 at 90 % coverage: $\varepsilon = 1.645 \times 0.26 \approx 0.43$ raw.

So:
- A direction call $|\Delta_{\text{pred}}| > 0.43$ has $< 10\%$ chance
  of arising from noise alone.
- A "hard to tell" call $|\Delta_{\text{pred}}| \leq 0.43$ covers
  $90\%$ of the noise distribution.

Equivalent in scaled $[-1, 1]$ targets: divide by 2 (since
$\mathrm{scaled} = (\mathrm{raw} + 6) / 2$ via
[`MMPLoader._transform_label`](../../src/mmp_loader.py)). At raw = 0.43,
scaled $\approx 0.21$.

## Cross-checks against existing references

- [`matched-molecular-pair-validation.md`](matched-molecular-pair-validation.md)
  defines $P_{\text{improve}} = \Phi(\Delta_{\text{pred}} / 0.26)$. The
  $0.26$ here is exactly $\mathrm{SE}_{\text{diff}}$ from this
  derivation — i.e. it's the SD of the noise on a single pair difference.
  The formula reads: "what's the probability the sign is positive, given
  this $\Delta$ and Gaussian noise of SD 0.26?"
- [`dl-flip-effect.md`](../experiments/dl-flip-effect.md) uses
  $\tau = 0.3$ as the boundary of the "hard to tell" zone.
  $\tau / \mathrm{SE}_{\text{diff}} = 0.3 / 0.26 \approx 1.15$,
  corresponding to coverage $2\Phi(1.15) - 1 \approx 0.75$ — i.e.
  $\tau = 0.3$ is roughly a 75 % "hard to tell" zone, **not** the 90 %
  zone. The doc's choice of $\tau$ is explicit
  ("$\tau \approx 1\sigma$") but doesn't carry tight false-positive
  control; treat it as a permissive cutoff, not a 90 %-confidence one.

## Choosing the threshold for the report

Pick coverage based on what false-positive rate is tolerable on
direction calls:

| Use case | Coverage | $\varepsilon$ (raw) | $\varepsilon$ (scaled) |
| -------- | -------- | ------------------- | ---------------------- |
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

- $\sigma$ here is the **raw measurement noise** floor under replicate
  statistics. It does **not** include systematic per-source assay bias
  (Lokey vs other labs) or peptide-specific variability beyond the
  Gaussian assumption.
- The half-normal estimator $\sigma = E[|D|] \cdot \sqrt{\pi}/2$ is
  consistent and unbiased only if $D$ is exactly normal. For small $N$
  the estimate has its own sampling uncertainty (use the chi-squared
  estimator $\hat\sigma^2 = \tfrac{1}{2N}\sum D_i^2$ if you want a
  proper confidence interval on $\sigma$ itself); for $N \gtrsim 30$
  the half-normal estimator is fine.
- If replicate data is from a single source, $\sigma$ is that source's
  noise. Cross-source comparisons may need a larger $\mathrm{SE}_{\text{diff}}$
  to absorb assay-bias variance — currently we treat all sources as
  having the same $\sigma$.
