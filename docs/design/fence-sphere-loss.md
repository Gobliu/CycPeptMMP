# Fence-Sphere Loss for Biased Permeability Regression

Session date: 2026-04-22. Design exploration of a Fence-GAN-inspired geometric loss for cyclic peptide PAMPA prediction, as an alternative to the pairwise ranking approach in `ranking-aware-loss.md`.

---

## 1. Problem framing

See `ranking-aware-loss.md` for the baseline motivation (mean-collapse under L1, ranking-not-magnitude is the deployment decision, 4D backbones tie-or-lose to 2D DMPNN at 5k peptides with residual correlation 0.77). Two new angles brought in this session:

- **Fence-GAN's boundary-targeting loss** as a mechanism for counteracting mean-collapse in regression.
- **Selection bias in the training dataset**: the 5k CycPeptMPDB peptides are lab-selected (synthesized because permeability was suspected); real chemical space is dominated by impermeable peptides. Plain L1 learns the biased marginal and will over-predict permeability on novel inputs at deployment.

---

## 2. Fence-GAN, briefly

Ngo et al. (2019). Two loss modifications to the generator:

1. **Encirclement (`L_enc`)**: target `D(G(z)) = alpha in (0, 1)`, not 1. Generated samples sit *on* the decision boundary rather than inside the real distribution.
2. **Dispersion (`L_disp`)**: penalize generated samples clustering (e.g., `1 / mean_i ||G(z_i) - mu_G||^2`). Prevents collapse to a single boundary point.

Result: `D` trained against boundary-hugging fakes becomes a boundary-calibrated density score; low `D(x)` = anomaly.

---

## 3. Adaptation: sphere in output-vector space

### 3.1 Geometry

Model head outputs `v in R^d`. `||v||` carries the prediction signal; direction is a design choice (see 4.2). Fence = unit sphere in R^d.

- PAMPA ~ -5.5 -> `||v|| ~ 1` (on the fence)
- More permeable -> smaller `||v||` (bounded interior)
- More impermeable -> larger `||v||` (unbounded exterior)

This is a **geometric inversion of Fence-GAN**: the fence sits at the *dense peak* of the label distribution, not at the sparse boundary of a data manifold. The sphere partitions output space asymmetrically — bounded interior volume matches the rare permeable class; unbounded exterior volume matches the abundant impermeable class.

### 3.2 Selection-bias argument

At random init, a Gaussian-weighted MLP in R^d produces `||v||` concentrated around `sqrt(d)` (~ 2.8 for d=8, ~ 4 for d=16). The untrained default is therefore well outside the unit sphere -> defaults to impermeable -> matches the true prior on novel chemistry.

This injects the correct deployment prior as an **inductive bias**, without the overhead of importance-weighted domain adaptation (no selection probabilities needed, no unlabeled target samples needed). It is a *soft* bias — can be overwritten by training; operational strength must be verified empirically.

### 3.3 Loss: 3-bucket form

```
L(v, y) =
    1{y ∈ positive} · ReLU(||v|| − 1)     # want ||v|| ≤ 1
  + 1{y ∈ fence}    · (||v|| − 1)²         # want ||v|| = 1
  + 1{y ∈ negative} · ReLU(1 − ||v||)     # want ||v|| ≥ 1
```

Two one-sided ReLU hinges for the tails + one L2 pin for the middle. `O(B)` per batch, no pair sampling, no stratified sampler required.

Natural bucket edges (commit deliberately — the split drives loss dynamics):

| Bucket   | Label edge    | Count | Share |
| -------- | ------------- | ----: | ----: |
| Positive | `y > -5`      |  ~304 |    6% |
| Fence    | `-6 <= y <= -5` | ~3078 |   60% |
| Negative | `y < -6`      | ~1778 |   34% |

(counts from `data/pampa_bin_counts_bw0p5.pt`, ~5160 peptides total)

---

## 4. Concerns to pressure-test

### 4.1 Within-bucket ranking gradient is zero

A PAMPA = -4 peptide and a PAMPA = -5 peptide both just need `||v|| < 1` and get identical zero loss once inside. Deployment's top-K question is erased inside each bucket.

**Fix**: add a small `alpha * |f(||v||) - y|` term everywhere for intra-bucket magnitude, with `alpha` small enough that ReLU/L2 still dominate bucket decisions. Candidate `f(r) = -5.5 - beta * log(r)` (log matches PAMPA's physical log-scale; Papp ∝ 10^PAMPA).

### 4.2 Direction is unsupervised slack

The loss only reads `||v||`. Direction is free -> likely collapses to a single ray (vector = scalar in disguise) or stays noise (capacity wasted). For the vector architecture to earn its keep, direction needs a job. Candidates in order of pipeline-naturalness:

- **Conformer-ensemble aggregation**: each conformer produces `v_k`; final `v = sum v_k`. Direction encodes which conformers agree; norm encodes the committed prediction. Direction variance -> aleatoric uncertainty for free.
- **Peptide embedding for retrieval**: direction = learned embedding, norm = regression value.
- **MC-dropout / deep-ensemble uncertainty**: direction spread across samples = epistemic uncertainty.

### 4.3 Fence L2 compresses the middle

Pulling ~60% of samples to exactly `||v|| = 1` erases intra-fence differentiation. Use a dead-zone L2 if within-middle ranking matters at all: `max(0, (||v|| - 1)^2 - delta^2)` lets fence samples drift over `[1 - delta, 1 + delta]`.

### 4.4 Init norm is far from 1

At init, `||v|| ~ sqrt(d) ~ 3–4`. Fence samples must be pulled from ~3–4 down to 1; positives from ~3–4 to `< 1`. Large gradient flow in the first few epochs. Standard MLP last layers can handle this but worth logging the `||v||` trajectory during early training.

### 4.5 Selection-bias prior is implicit

"Outside defaults to impermeable" is strong at init but may be overwritten by training. To make the claim **operational** rather than implicit, add an explicit prior-matching term:

```
L_prior = KL( empirical ||v|| over unlabeled | target impermeable-heavy prior )
```

using an unlabeled peptide set (ChEMBL subset). Semi-supervised; makes the distribution-bridging claim falsifiable.

---

## 5. Comparison to pairwise ranking (`ranking-aware-loss.md`)

|                      | Pairwise ranking                                  | Fence-sphere                                   |
| -------------------- | ------------------------------------------------- | ---------------------------------------------- |
| Complexity           | `O(B^2)` pairs                                     | `O(B)` per sample                              |
| Batch sampler        | Quartile-stratified required                      | None                                           |
| Signal               | Full within-batch ordering                        | 3-bucket classification at sphere              |
| Reference            | Other samples in batch                            | Fixed sphere radius (1)                        |
| Intra-bucket ranking | Preserved                                         | Lost (unless L1 top-up added)                  |
| Selection-bias prior | Not addressed                                     | Implicit via R^d init geometry                 |
| Novelty              | Pairwise ranking well-established in molecular ML | Selection-bias geometry is new for this domain |

---

## 6. Literature anchors

- **Fence-GAN**: Ngo et al. (2019). `arXiv:1802.10560`.
- **Deep SVDD**: Ruff et al. (2018). *ICML*. One-class classification via hypersphere enclosure. Fence-sphere is *regression-extended* Deep SVDD — worth a lit scan for direct prior art before claiming novelty.
- **Energy-based models**: `||v||` as an energy; low for rare class, high for common.
- **Hyperbolic / Poincaré embeddings**: bounded-interior geometry for asymmetric semantic content.
- **RankRefine** (NeurIPS 2025, in `ranking-aware-loss.md`): inference-time ranking fusion. Orthogonal; could stack with Fence-sphere.

---

## 7. Strategic assessment

### Clearly fixed
- Mean-collapse under L1
- Ranking-vs-magnitude framing for deployment
- **Selection-bias prior via geometry** — most novel piece of the proposal

### Unclear
Whether the loss closes the 2D/4D gap. With DMPNN<->PaiNN residual correlation 0.77, the fence loss changes how the *head* writes the output, not what the *backbone* extracts.

Two defensible predictions:

- **Optimistic**: if MD gives categorical permeability signal (e.g., floppiness -> tail class) that L1 averages away but a bucket loss preserves, 4D differentially benefits. The aux-classical RF tail AUC 0.76 hints this is plausible.
- **Pessimistic**: if 2D features are already sufficient for the 3-bucket decision, both models converge and the gap persists.

Empirical question, not resolvable from armchair.

### Reframing warning

If Fence-sphere wins, the paper's natural center of gravity shifts from "MD helps cyclic peptide permeability" to "ranking-aware geometric loss for biased molecular property datasets." Different contribution, different venue. Decide before committing months of work.

---

## 8. Recommended action plan

### Step 1 — Scalar prototype (~1 week)

- Implement signed-scalar 3-bucket loss (`d = 1`, same 3 terms) as a training option in `src/networks/cycloformer_training.py`.
- Bucket edges: `{y > -5, -6 <= y <= -5, y < -6}`.
- Train DMPNN + one 4D backbone (PaiNN) on split 0.

### Step 2 — Decision criteria

| Result                                   | Action                                                                       |
| ---------------------------------------- | ---------------------------------------------------------------------------- |
| Fence beats L1 on Spearman / Precision@K | Approach has general merit -> continue                                        |
| Fence helps 4D *more* than 2D            | Helps the scientific claim -> escalate                                        |
| Neither                                  | Pivot. Consider pairwise ranking, tail-focused evaluation, or scaffold split |

Judge on **ranking metrics, not MAE**. MAE is expected to degrade under a classification-flavored loss; ranking is what should improve.

### Step 3 — Vector + direction job (only if Step 2 passes)

- Upgrade to `v in R^d`, d = 8 or 16.
- Commit to a direction job — **conformer-ensemble aggregation** is the natural choice given the N-conformer pipeline.
- Add L1 top-up for intra-bucket ranking (concern 4.1).

### Step 4 — Selection-bias prior test (separate)

- Train on labeled dataset (Step 1 or 3 model).
- Probe `||v||` distribution on held-out novel chemistry (unlabeled ChEMBL subset).
- Verify novel peptides skew outside the sphere as predicted.

### Orthogonal attacks on the 2D/4D gap (pursue regardless)

- Tail-specific evaluation: is 4D better for PAMPA <= -7.5?
- Scaffold split: 4D OOD behavior?
- Large-scale 4D pretraining on synthetic conformer caches (PubChem / GEOM).

These diagnose whether MD info is present-but-crowded-out (loss problem) vs. absent at 5k scale (data / backbone problem) — a different question than what loss redesign can answer.

---

## 9. Open questions

- Bucket edges: `[-6, -5]` is most natural, but does a narrower fence `[-5.75, -5.25]` separate the peak better?
- Log vs linear `f(||v||)`: log matches PAMPA physics, linear is simpler. Empirical choice.
- Is the selection-bias prior testable without a real unlabeled chemistry distribution? Does a ChEMBL subset count as "true chemistry" or just another biased sample?
- Does the init prior survive training, or is it washed out in the first few epochs? Needs `||v||`-trajectory logging.
