# Matched-molecular-pair training design

## Objective

We want an **MMP-aware** model: given two peptides $A$ and $B$, the model predicts how much $B$ improves over $A$ (the pair difference $\Delta$) and reports a calibrated confidence in that direction call.

Concretely, from per-peptide scalar predictions $\hat{y}_i$ we form

$$
\Delta_{\text{pred}} = \hat{y}_B - \hat{y}_A,
\qquad
P_{\text{improve}} = \Phi\!\left(\frac{\Delta_{\text{pred}}}{0.26}\right)
$$

so the chemist's question — *"is B better than A, and how sure are we?"* — has a direct read-out from the model.

To make the model MMP-aware in this sense, three things have to be customized:

1. **Dataloader** — same-source peptides have to land together in every batch, so that pair gradient is available for every source on every step.
2. **Train loss** — pair-difference signal is the primary objective; the absolute value enters as a small anchoring term to remove the offset degeneracy.
3. **Eval** — model selection and reporting both read pairwise metrics (per-source pair MSE, sign agreement, calibration), not bulk MSE.

The remaining sections detail each piece in order.

---

## Dataloader

Pair training uses **peptide batches**, not pair batches. Pairs are formed online from same-source peptides within each batch.

### Notation

Variables used throughout this section:

| Symbol      | Meaning                                                                       |
| ----------- | ----------------------------------------------------------------------------- |
| `s`         | a source — one of {Townsend, Kelly, Furukawa, Wang, Naylor}                   |
| `n_s`       | dataset size of source `s` (e.g. `n_Townsend = 2960`, `n_Wang = 62`)          |
| `k_s`       | per-batch quota for source `s` — how many `s` peptides go into each batch     |
| `k_large`   | common quota for the always-on large sources (T, K, F)                        |
| `k_small`   | quota for the toggling small slot (Wang or Naylor)                            |
| `bs`        | total batch size, equal to `Σ_s k_s`                                          |
| `w_s`       | per-source peptide weight inside `L_pep_mse` (prevalence-weighted absolute term)  |

### Sampling rule

Each batch carries a fixed quota of peptides from each of the 5 sources, with random sampling **within** source:

```
batch = concat(sample(source_s, k_s) for s in {Kelly, Wang, Naylor, Furukawa, Townsend})
```

The per-source quota `k_s` is a hyperparameter (see [`source-aware-training-and-eval.md §5`](source-aware-training-and-eval.md) for the broader motivation).

Why per-source quotas instead of uniform random over all 5,160 peptides:

- Source mix in CycPeptMPDB-4D is 57 % Townsend / 27 % Kelly / 13 % Furukawa / 1 % Wang / 1 % Naylor. A uniform-random batch of 64 yields ≈ 0.75 expected Wang and ≈ 0.67 expected Naylor peptides — Wang/Naylor produce **zero same-source pairs** in most batches, so their pair-loss gradient is structurally zero under uniform sampling.
- Per-source quotas guarantee every source contributes pair gradient, regardless of dataset size.

Quota schedule options (no default chosen yet):
- **Equal**: `k_s = k` for every source — every source contributes the same pair count `C(k, 2)`.
- **Sqrt-proportional**: `k_s ∝ √n_s` — softens Townsend's dominance without zeroing the small sources.
- **Dataset-proportional**: `k_s ∝ n_s` — degenerates to uniform random; only suited for the absolute term.

### Pair scope in the batch

Pair loss runs over **all within-source peptide pairs in the batch**:

$$
P_{\text{batch}} = \{(i, j) : i < j, \; \text{src}[i] = \text{src}[j]\}
$$

Tensor form: build the same-source mask once per batch and aggregate over it.

```python
# src: (B,) long; pred, true: (B,)
delta_pred = pred[:, None] - pred[None, :]    # (B, B)
delta_true = true[:, None] - true[None, :]    # (B, B)
mask = (src[:, None] == src[None, :]) & (torch.arange(B)[:, None] < torch.arange(B)[None, :])
L_pair = ((delta_pred - delta_true) ** 2)[mask].mean()
```

Per-batch pair budget by source: `C(k_s, 2)` per source, total `Σ_s C(k_s, 2)`. With equal `k_s = 8`, every source contributes 28 pairs → 140 pairs per batch, evenly distributed.

### Training pair scope vs MMP evaluation

Training sees **every** within-source within-batch peptide pair, not only Hamming-1 matched-molecular pairs. Across an epoch, this exposes the model to the full combinatorial within-source pair set (≈ 4.4 M Townsend + 0.97 M Kelly + 0.24 M Furukawa + tiny Wang/Naylor pairs).

The 7-category MMP files (`<source>_pairs.pkl`, see [`data-analysis/matched-molecular-pair-data-summary.md`](data-analysis/matched-molecular-pair-data-summary.md)) are a **strict subset** — only Hamming-1 pairs whose differing position can be parsed into the D/L × methyl × residue taxonomy. They are used at evaluation time to report per-category val accuracy, sign agreement, etc., but they are **not** a sampling oracle for training.

Two consequences:

1. The training signal is much richer than MMP analysis suggests — most within-source pairs are *not* Hamming-1, but they still carry a coherent `Δ_pred ≈ Δ_true` regression target.
2. The model has to discover MMP categorical structure from the data; pair loss does not bake it in. The MMP files are descriptive, not prescriptive, for training.

### Same-source mask preserves additive-bias invariance

Pair loss is invariant to a per-source additive offset `b_s` only when both endpoints share the source. Since `P_batch` is restricted to same-source pairs by the mask above, this property holds: an unobserved cross-source assay bias drops out of every term in `L_pair`. (The absolute term `L_pep_mse` is **not** so invariant — see [`source-aware-training-and-eval.md §9`](source-aware-training-and-eval.md) for the irreducible caveat about absolute-scale claims on small sources.)

### Batch-size scaling

Wang and Naylor are too small (62 / 54 peptides) for independent slots — giving each `k = 8` would push their `L_pair` weight to ~12.5 % time-averaged, ~10× their dataset prevalence and a real overfitting risk. Instead they share one **toggling slot**: every batch fills the slot with `k_small` peptides from either Wang or Naylor (50/50 per batch). The other three sources each get an always-on slot of `k_large` peptides.

Holding `k_large : k_small = 2 : 1`:

| Quantity                             | bs = 14    | bs = 28 (default) | bs = 56       |
| ------------------------------------ | ---------- | ----------------- | ------------- |
| `k_large` (T, K, F)                  | 4          | 8                 | 16            |
| `k_small` (toggling slot)            | 2          | 4                 | 8             |
| Pairs / large source                 | C(4,2) = 6 | C(8,2) = 28       | C(16,2) = 120 |
| Pairs from slot (when active)        | C(2,2) = 1 | C(4,2) = 6        | C(8,2) = 28   |
| **Total pairs / batch**              | **19**     | **90**            | **388**       |
| Per-source weight (T / K / F)        | 31.6 %     | 31.1 %            | 30.9 %        |
| Per-source weight (W or N, time-avg) | 2.6 %      | 3.3 %             | 3.6 %         |
| Wang pair-evals / epoch              | ~370       | ~1,110            | ~2,590        |

(Epoch = one Townsend pass; batches per epoch = `2960 / k_large`.)

Two non-linear effects:

1. **Total pair count grows as $\text{bs}^2$.** Halving bs cuts pairs ~5×; doubling grows them ~4×. The `L_pair` gradient is a mean over pairs, so its variance shrinks faster than `1/bs`.
2. **Small-source slot has a floor and a ceiling.**
   - **Floor** (`k_small = 2`): only 1 pair per active batch → small-source pair signal is essentially noise. Skip.
   - **Ceiling** (`k_small = 8`): one active batch covers 76 % of Wang's 37 unique MMP pairs — heavy redundancy across epochs.

Per-source `L_pair` weights stay roughly stable across bs (~3.3 → 2.6 / 3.6 % for W and N) because the ratio `C(k_large, 2) / C(k_small, 2)` is preserved when both scale together.

Practical read:
- `bs = 14` — slot starved. Skip unless VRAM forces it.
- `bs = 28` — default. Wang sees ~16 % of its pair space per active batch.
- `bs = 56` — sharper gradient direction estimate, but Wang's pair space saturates. VRAM in ensemble mode is not yet profiled at this size; OOM-test before committing.

---

## Train loss

### The loss

Multi-task loss combining pair-difference and absolute-value terms:

$$
\mathcal{L} = \underbrace{\frac{1}{|P|}\sum_{(A, B) \in P} \big(\Delta_{\text{pred}} - \Delta_{\text{true}}\big)^2}_{\text{pair loss } \mathcal{L}_{\text{pair}}}
\;+\; \lambda \cdot \underbrace{\frac{\sum_{i} w_i \cdot (\hat{y}_i - y_i)^2}{\sum_{i} w_i}}_{\text{absolute loss } \mathcal{L}_{\text{pep,mse}}}
$$

where:

- $\hat{y}_i = \text{pred}(x_i)$ is the model's predicted PAMPA for peptide $x_i$
- $y_i$ is the ground-truth PAMPA
- $\Delta_{\text{pred}} = \hat{y}_B - \hat{y}_A$, $\Delta_{\text{true}} = y_B - y_A$ for a pair $(A, B)$
- $P$ is the set of training pairs (the same-source within-batch set defined under [Dataloader](#dataloader))
- $i$ ranges over the peptides in the batch
- $w_i$ is the per-peptide weight in $\mathcal{L}_{\text{pep,mse}}$ (see § Per-source weighting in `L_pep_mse` below)
- $\lambda$ is a small scalar — sweep over $\lambda \in \{0.01, 0.05, 0.1\}$ and pick by val

### Why this multi-task design works

1. **Pair term has rich signal but is offset-blind.** Most of the loss reduction comes from learning pair structure, which is what the chemist cares about. Formally, $\mathcal{L}_{\text{pair}}$ has a 1-D null space along a global offset of all predictions — see SI for the proof.
2. **Absolute term has weak signal but anchors the offset.** Even with small $\lambda$, it breaks the null-space degeneracy because nothing else competes in that direction.
3. **No conflict between the two terms.** They optimize orthogonal aspects of the prediction (relative vs. absolute), so multi-task interference is minimal.

### Per-source weighting in `L_pep_mse`

`L_pep_mse` is a **prevalence-weighted** mean over batch peptides: each peptide carries a static weight `w_i = w_{s(i)}` set so that, in expectation across batches, every source's contribution to `L_pep_mse` is proportional to its data prevalence `n_s`.

$$
w_s = \frac{n_s}{\mathbb{E}[k_s \text{ per batch}]}
$$

For the toggling-slot dataloader at `bs = 28`:

| Source   | `n_s` | `E[k_s / batch]` | `w_s` (relative) |
| -------- | ----- | ----------------- | ---------------- |
| Townsend | 2960  | 8                 | 370              |
| Kelly    | 1396  | 8                 | 175              |
| Furukawa |  688  | 8                 |  86              |
| Wang     |   62  | 2                 |  31              |
| Naylor   |   54  | 2                 |  27              |

(Wang and Naylor have `E[k_s] = k_small / 2 = 2` because the toggling slot draws from Wang in only half of all batches and from Naylor in the other half.)

**Why prevalence-weighted, not uniform-mean.** `L_pair` is invariant to a per-source additive offset `b_s` (the same-source mask cancels it — see § Same-source mask preserves additive-bias invariance), but `L_pep_mse` reads `b_s` as a residual it must fit, so it injects assay bias into the global-offset learning. Down-weighting small sources in `L_pep_mse` — where `b_s` is least observable due to small `n_s` and most likely to differ from the trusted Townsend scale — limits that corruption. A uniform-mean `L_pep_mse` under the toggling dataloader would give Wang and Naylor each ~7.1 % time-averaged weight (~6× their data prevalence and ~2× their `L_pair` weight). Prevalence weighting brings them back in line.

**Computed at loader init, not on-the-fly.** `n_s` is fixed by the dataset and `E[k_s / batch]` is fixed by the loader's quota schedule, so `w_s` is known at loader-construction time. Each peptide is tagged with its static weight once; the training step only does a weighted-mean reduction:

```python
# At loader init (per-loader — train, val, test each compute their own):
expected_k = {"Townsend": 8, "Kelly": 8, "Furukawa": 8, "Wang": 2, "Naylor": 2}
w_per_source = {s: n_s[s] / expected_k[s] for s in n_s}
peptide_weights = torch.tensor([w_per_source[src_of(i)] for i in dataset_indices])

# In the training step:
batch_w = peptide_weights[batch_indices]
L_pep_mse = (batch_w * (pred - y).pow(2)).sum() / batch_w.sum()
```

If the quota schedule changes (different `k_small`, different toggle frequency, different sampling for val/test), the loader recomputes `w_per_source` once at construction; the training step is unchanged.

---

## Eval

The training loss above is an optimization target; evaluation uses separate metrics, split by purpose:

- **Val-time** (early stopping + reporting):
  see [`matched-molecular-pair-validation.md`](matched-molecular-pair-validation.md)
  — combined loss for selection; pair MSE, absolute MSE, BCE on the confidence call reported separately.
- **Test-time** (per-source pair MSE, LOSO generalization, per-category sign agreement on the 7-category MMP files):
  see [`source-aware-training-and-eval.md`](source-aware-training-and-eval.md).

---

## Summary

- Goal: predict pair difference $\Delta_{\text{pred}}$ with calibrated confidence (MMP-aware model).
- Three knobs: per-source quota dataloader, multi-task loss $\mathcal{L} = \mathcal{L}_{\text{pair}} + \lambda \mathcal{L}_{\text{pep,mse}}$, pairwise eval (val + test).
- Pair term carries the direction signal; absolute term anchors the global offset (1-D null space).
- Sweep $\lambda \in \{0.01, 0.05, 0.1\}$ and pick by val.

---

## SI: Gradient analysis

We want to show what gradient signal a single peptide's prediction $\hat{y}_k$ receives from the pair loss.

### Set up

Let pair $(A, B)$ contribute the term

$$
\ell_{AB} = \big((\hat{y}_B - \hat{y}_A) - (y_B - y_A)\big)^2
$$

Let $r_{AB} = \Delta_{\text{pred}} - \Delta_{\text{true}} = (\hat{y}_B - \hat{y}_A) - (y_B - y_A)$ denote the **pair residual**.

So $\ell_{AB} = r_{AB}^2$.

### Gradient of one pair w.r.t. one prediction

By the chain rule:

$$
\frac{\partial \ell_{AB}}{\partial \hat{y}_B} = 2 r_{AB} \cdot \frac{\partial r_{AB}}{\partial \hat{y}_B} = 2 r_{AB} \cdot (+1) = +2 r_{AB}
$$

$$
\frac{\partial \ell_{AB}}{\partial \hat{y}_A} = 2 r_{AB} \cdot \frac{\partial r_{AB}}{\partial \hat{y}_A} = 2 r_{AB} \cdot (-1) = -2 r_{AB}
$$

The gradients are **equal and opposite** at the two endpoints of the pair. This is the key property of pair-difference loss: it only ever pushes the *difference* of two predictions, never their absolute level.

### Sum over all pairs containing peptide $k$

Let $P(k) = \{(A, B) \in P : A = k \text{ or } B = k\}$ be the set of pairs that include peptide $k$.

The pair-loss gradient at $\hat{y}_k$ is:

$$
\frac{\partial \mathcal{L}_{\text{pair}}}{\partial \hat{y}_k}
= \frac{1}{|P|} \sum_{(A, B) \in P(k)} \frac{\partial \ell_{AB}}{\partial \hat{y}_k}
$$

Split by whether $k$ is the "A side" or the "B side":

$$
\frac{\partial \mathcal{L}_{\text{pair}}}{\partial \hat{y}_k}
= \frac{2}{|P|} \left[ \sum_{(k, B) \in P} r_{kB} \cdot (-1) \;+\; \sum_{(A, k) \in P} r_{Ak} \cdot (+1) \right]
$$

Equivalently, with $s_{AB} = +1$ when $k$ is the "B" of the pair and $-1$ when $k$ is the "A":

$$
\boxed{\;
\frac{\partial \mathcal{L}_{\text{pair}}}{\partial \hat{y}_k}
= \frac{2}{|P|} \sum_{(A, B) \in P(k)} s_{AB}^{(k)} \cdot r_{AB}
\;}
$$

### Interpretation

Peptide $k$'s prediction gets pushed by a **sum of signed pair residuals** — one term per pair it belongs to. The sign flips depending on whether $k$ is the larger or smaller element of the pair.

Concrete example: peptide $k$ appears in 3 pairs:

| Pair       | Role of $k$ | $\Delta_{\text{pred}}$ | $\Delta_{\text{true}}$ | $r$  | Signed contribution                 |
| ---------- | ----------- | ---------------------- | ---------------------- | ---- | ----------------------------------- |
| $(k, B_1)$ | A side      | 0.5                    | 0.7                    | −0.2 | $-r = +0.2$ (push $\hat{y}_k$ up)   |
| $(k, B_2)$ | A side      | 0.3                    | 0.1                    | +0.2 | $-r = -0.2$ (push $\hat{y}_k$ down) |
| $(A_3, k)$ | B side      | 0.8                    | 0.6                    | +0.2 | $+r = +0.2$ (push $\hat{y}_k$ up)   |

Net gradient $\propto +0.2$. The model adjusts $\hat{y}_k$ based on the *aggregate* of how its pair-differences are off, not from any direct comparison to $y_k$.

### The null space

Note: if a constant $c$ is added to every prediction (so $\hat{y}_i \to \hat{y}_i + c$), every pair residual $r_{AB} = (\hat{y}_B - \hat{y}_A) - (y_B - y_A)$ is **unchanged** — the $c$'s cancel. Therefore $\mathcal{L}_{\text{pair}}$ is invariant to a constant shift, and the gradient w.r.t. $c$ is zero.

This is the formal reason pair loss leaves the global offset unconstrained — it has a 1-dimensional null space along the all-ones direction (or one offset per connected component of the pair graph, e.g., one per source if pairs are within-source only).

### Gradient from the absolute term

By contrast:

$$
\frac{\partial \mathcal{L}_{\text{pep,mse}}}{\partial \hat{y}_k} = \frac{2}{N} (\hat{y}_k - y_k)
$$

This **does** see $y_k$ directly, and a constant shift no longer cancels: the gradient w.r.t. an added constant $c$ is $\frac{2}{N}\sum_k (\hat{y}_k + c - y_k)$, which is zero only when $c$ matches the mean error.

### Total gradient (multi-task)

$$
\frac{\partial \mathcal{L}}{\partial \hat{y}_k}
= \underbrace{\frac{2}{|P|} \sum_{(A,B) \in P(k)} s_{AB}^{(k)} \cdot r_{AB}}_{\text{from pair loss}}
\;+\;
\underbrace{\lambda \cdot \frac{2}{N} (\hat{y}_k - y_k)}_{\text{from absolute loss}}
$$

The first term cares only about pair structure (and would leave the offset free). The second term anchors the absolute value with strength $\lambda$. Together they pin down both the pair-differences (large-signal) and the global offset (weak-signal but unique).

### Worked example

A common intuition: "If B is in the middle, the pulls from (A, B) and (B, C) cancel, so B has zero gradient." This is **wrong**. Let's see why.

#### Setup

True values: $y_A = 1$, $y_B = 0$, $y_C = -1$.
Model predicts: $\hat{y}_A = 1.5$, $\hat{y}_B = 0$, $\hat{y}_C = -0.5$.
Three pairs: $(A, B)$, $(B, C)$, $(A, C)$.

#### Compute residuals

| Pair     | $\Delta_{\text{pred}}$ | $\Delta_{\text{true}}$ | Residual $r$ |
| -------- | ---------------------- | ---------------------- | ------------ |
| $(A, B)$ | $0 - 1.5 = -1.5$       | $0 - 1 = -1$           | $-0.5$       |
| $(B, C)$ | $-0.5 - 0 = -0.5$      | $-1 - 0 = -1$          | $+0.5$       |
| $(A, C)$ | $-0.5 - 1.5 = -2$      | $-1 - 1 = -2$          | $0$          |

#### Gradient at $\hat{y}_B$

B appears in two pairs:

- In $(A, B)$, B is the "B side" → sign $+1$, contribution $+r_{AB} = -0.5$
- In $(B, C)$, B is the "A side" → sign $-1$, contribution $-r_{BC} = -0.5$

Net (up to the $2/|P|$ factor): $-0.5 + (-0.5) = -1.0$.

**B's gradient is not zero — it's negative.** Negative gradient under gradient descent ($\hat{y}_B \leftarrow \hat{y}_B - \eta \cdot \text{grad}$) raises $\hat{y}_B$.

#### Why no cancellation

Both pairs are wrong in a way that points the same direction. Physically:

- Pair $(A, B)$: predicted gap $\hat{y}_B - \hat{y}_A = -1.5$, true gap $-1$. Predicted is too negative — to make it less negative, raise $\hat{y}_B$ or lower $\hat{y}_A$.
- Pair $(B, C)$: predicted gap $\hat{y}_B - \hat{y}_C = 0.5$, true gap $1$. Predicted is too small — to enlarge it, raise $\hat{y}_B$ or lower $\hat{y}_C$.

Both pairs say "raise B." The signed sum $-1.0$ confirms this under the gradient-descent sign convention.

#### When does B's gradient vanish?

Only when all residuals involving B are zero. Try $\hat{y}_A = 1.1, \hat{y}_B = 0.1, \hat{y}_C = -0.9$:

- $r_{AB} = (0.1 - 1.1) - (-1) = 0$
- $r_{BC} = (-0.9 - 0.1) - (-1) = 0$
- B's gradient: $0$.

All three predictions are off by the same constant ($+0.1$). This is the null space: a uniform offset preserves all pair-differences, so all pair-loss gradients vanish. Pair loss alone cannot detect or correct it — that's the absolute term's job.

#### Takeaway

B's gradient does not vanish just because B is "in the middle" of an ordering. It vanishes only when the model already predicts every pair-difference involving B correctly — which (combined with similar conditions for A and C) means the prediction vector is correct **up to a global offset**. The absolute term in the multi-task loss removes that final degree of freedom.
