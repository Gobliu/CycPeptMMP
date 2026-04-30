# Ranking-Aware Loss Design for Permeability Prediction

Session date: 2026-04-22. Design doc for moving off plain L1 toward an objective that matches the deployment decision (ranking, not calibrated regression).

---

## 1. The problem we aim to solve

The scientific claim of the project is that **molecular dynamics information helps cyclic peptide permeability prediction**. Status so far:

- End-to-end 4D backbones (PaiNN, EGNN, GemNet, CPMP) do not beat a 2D DMPNN baseline on PAMPA MAE (split 0: 0.186–0.205 vs 0.162). Gap survives pretraining, BN ablation, transformer-depth changes, late fusion, censored loss, and scheduler sweeps.
- DMPNN <-> PaiNN residual correlation is 0.77: models see the same signal. Late fusion only buys 0.6% MAE.
- At this data scale (~5k peptides), the gap looks structural.

### Why plain L1 / MAE is the wrong training objective

- Normalized-PAMPA has a concentrated middle plus two clamped tails (~9% at clamp-low, ~6% at clamp-high).
- Under L1, predicting near the distribution mean is an unreasonably strong baseline; the model hedges toward the interior to minimize average error — i.e. regression-to-the-mean.
- That prediction style is useless for deployment: the actual question is **"which peptide should I synthesize next?"**, which is a **ranking** decision, not a magnitude decision.
- Real chemical space is far more impermeable-skewed than CycPeptMPDB-4D. Absolute MAE on the benchmark test set is not a faithful proxy for deployment performance.

### Empirical evidence from the DMPNN baseline

The arguments above are conceptual. To confirm they manifest on CycPeptMPDB-4D, we ran four diagnostics on the DMPNN 2D baseline across all 10 random splits (5,160 test predictions; 3,330 unique peptides after per-peptide fold averaging). Scripts live under [`scripts/model_performance_analysis/regression_diagnostics/`](../../scripts/model_performance_analysis/regression_diagnostics/); numerical summaries in [`docs/experiments/regression-diagnostics-dmpnn-baseline/`](../experiments/regression-diagnostics-dmpnn-baseline/).

**Variance compression and residual bias** ([`mean_collapse.py`](../../scripts/model_performance_analysis/regression_diagnostics/mean_collapse.py); n = 5,160 raw predictions). The predicted PAMPA distribution is compressed: **Var(y_hat)/Var(y) = 0.51**. The residual-vs-target OLS slope is **+0.50**, meaning for every unit increase in true PAMPA the residual (y_true - y_pred) climbs by half a unit — the model systematically under-corrects away from the mean in both directions. This is the anti-mean-collapse axiom made concrete.

![variance compression](../../figures/dmpnn-baseline_pampa_hist_overlay.png)

![residual vs target](../../figures/dmpnn-baseline_residual_vs_target.png)

**Error concentrates at the tails, with consistent direction** ([`tail_errors.py`](../../scripts/model_performance_analysis/regression_diagnostics/tail_errors.py); n = 3,330). Binning by true PAMPA at width 0.5:

| Bin        |    n |       MAE | Mean signed error |
| ---------- | ---: | --------: | ----------------: |
| [-8, -7.5) |  214 |     1.334 |        **-1.281** |
| [-7.5, -7) |   86 |     0.556 |            -0.490 |
| [-7, -6.5) |  277 |     0.491 |            -0.381 |
| [-6.5, -6) |  578 |     0.316 |            -0.169 |
| [-6, -5.5) |  989 | **0.229** |            +0.002 |
| [-5.5, -5) |  993 |     0.258 |            +0.203 |
| [-5, -4.5) |  185 |     0.284 |            +0.270 |
| [-4.5, -4] |    8 |     1.342 |        **+1.342** |

MAE is 6x higher in the extreme bins than in the bulk. Mean signed error sweeps monotonically from **-1.28** (over-predicts permeability at the impermeable tail) to **+1.34** (under-predicts permeability at the permeable tail), crossing zero right in the bulk. The permeable tail — exactly where the deployment decision lives — is where both the magnitude and the direction of error are worst.

![tail errors](../../figures/dmpnn-baseline_tail_errors.png)

**Aggregate rank metrics look fine; small-K ranking is catastrophic** ([`ranking_metrics.py`](../../scripts/model_performance_analysis/regression_diagnostics/ranking_metrics.py); n = 3,330). Spearman rho = 0.74 and Kendall tau = 0.56 are respectable. But the deployment question — "which K peptides do I synthesize next?" — at small K:

|    K | Precision@K | Random (= K/n) | Lift |
| ---: | ----------: | -------------: | ---: |
|    5 |   **0.000** |          0.002 |   0x |
|   10 |       0.200 |          0.003 |  67x |
|   20 |       0.250 |          0.006 |  42x |
|   50 |       0.420 |          0.015 |  28x |
|  100 |       0.460 |          0.030 |  15x |

Of the 5 predicted-best peptides, **zero** are in the true top 5. Enrichment Factor at top 5% is 10x — a number that sounds great in aggregate — yet the first few candidates a chemist would actually pull off the shelf are not the right ones. A global scalar like rho does not specially weight small-K mistakes; that is where a pairwise objective earns its keep.

![precision at K](../../figures/dmpnn-baseline_precision_at_k.png)

![rank scatter](../../figures/dmpnn-baseline_rank_scatter.png)

**The failure is not "the model is trivial"** ([`baseline_comparison.py`](../../scripts/model_performance_analysis/regression_diagnostics/baseline_comparison.py); n = 3,330). The same 10-fold CV, four predictors:

| Baseline          |      MAE |       R^2 | Spearman rho | Var(y_hat)/Var(y) |
| ----------------- | -------: | -------: | ---------: | ------------: |
| DMPNN (model)     | **0.36** | **0.51** |   **0.74** |          0.52 |
| predict-mean      |     0.59 |     0.00 |      -0.02 |          0.00 |
| predict-median    |     0.57 |     0.00 |      -0.02 |          0.00 |
| cLogP + MW linreg |     0.57 |     0.02 |       0.29 |          0.02 |

DMPNN outperforms every trivial baseline on every metric — the representation is learning a real signal, and the MAE / R^2 / rho comparison is doing its discriminative job here. The problem is not that metrics fail to distinguish a useful model from a trivial one; it is that a useful model under plain L1 still leaves P@5 = 0 on the table. The *objective* is what needs to change, not the backbone.

![baseline comparison](../../figures/dmpnn-baseline_baseline_comparison.png)

**AUC-ROC is flat; AUPRC crashes as the threshold tightens** ([`auprc_thresholds.py`](../../scripts/model_performance_analysis/regression_diagnostics/auprc_thresholds.py); n = 3,330). Treating the continuous prediction as a ranking score and scoring the binary "is this peptide permeable?" decision at three label thresholds:

| Label threshold                       | Positive rate |     AUPRC | AUC-ROC |
| ------------------------------------- | ------------: | --------: | ------: |
| PAMPA > -6   (lax: "not impermeable") |           65% |     0.921 |   0.871 |
| PAMPA > -5.5 (chemist-relevant)       |           35% | **0.780** |   0.864 |
| PAMPA > -5   (deployment tail)        |            5% | **0.492** |   0.904 |

AUC-ROC stays in a tight band (0.86–0.90) across the ladder — by that metric the model looks uniformly strong. AUPRC tells the real story: as the positive set tightens toward the peptides a chemist would actually pull off the shelf, precision at matched recall collapses. This is the classification view of the same P@5 = 0 failure, and it's why AUC-ROC should not be the headline number for this task.

![AUPRC thresholds](../../figures/dmpnn-baseline_auprc_thresholds.png)

**Summary.** Each diagnostic isolates a failure mode that plain L1 cannot fix on its own, and each points at a specific lever in §3:

- Variance compression + residual slope +0.50 -> a pairwise term with a non-zero margin is needed to push predictions apart.
- Tail MAE dominates bulk MAE by 6x -> tempered inverse-frequency reweighting on L1 is a natural orthogonal stack.
- P@5 = 0 alongside rho = 0.74 -> global rank correlation does not supervise the small-K decision; pairwise loss does, and cross-quartile batch sampling gives it enough informative pairs spanning the range.
- AUPRC drops from 0.92 -> 0.49 as the threshold tightens while AUC-ROC stays flat -> AUC-ROC is a poor proxy for deployment quality on this task; AUPRC at the chemist-relevant threshold (-5.5) is the right headline classification metric.
- The model beats trivial baselines on every standard metric -> we are not replacing the backbone; we are realigning the objective with the deployment decision.

### What the training objective should encourage

1. Don't collapse to the mean.
2. Get the tails right — especially the permeable tail (PAMPA > -5.5, the chemist-validated "meaningfully permeable" threshold).
3. Rank candidate peptides correctly — the ordering is what the downstream decision consumes.

### Metric vs loss — both need to change

An evaluation panel (tail-MAE, Spearman rho, AUPRC at threshold, Precision@K) diagnoses mean-collapse but does not fix it. The loss actually shapes weights during training; the panel only measures the outcome. Both should be reworked together.

**Proposed evaluation panel** (every model judged on the same panel; demote global MAE from primary to sanity check):

| Tier         | Decision                                        | Metric                                                                              |
| ------------ | ----------------------------------------------- | ----------------------------------------------------------------------------------- |
| **Primary**  | Which peptide do I synthesize next?             | **P@5, P@10, P@20**                                                                 |
| **Primary**  | Are my top picks really permeable?              | **AUPRC at PAMPA > -5.5** (chemist-validated: 36% positive)                         |
| **Primary**  | How much lift over random?                      | **Enrichment Factor at top 5%**                                                     |
| Secondary    | Are tail extremes also found?                   | AUPRC at PAMPA > -5 (6% positive, stress test)                                      |
| Secondary    | Does the model handle the tails magnitude-wise? | MAE split by target bin; tail MAE on PAMPA >= -5.5                                   |
| Secondary    | How good is the overall ranking?                | Spearman rho                                                                          |
| Sanity check | Does the model beat trivial baselines?          | MAE / rho vs "predict mean" and "cLogP + MW regression"                               |
| **Demote**   | Global magnitude accuracy                       | MAE, RMSE, R^2 (average over the bulk; hide tail failures)                           |
| **Avoid**    | —                                               | AUC-ROC at any threshold, AUPRC at PAMPA > -6 (both too lax to catch tail failures) |

---

## 2. Two complementary tracks

Training-time and inference-time fixes address different parts of the same problem. Pursue training-time first; inference-time only after the first track is in place.

---

## 3. Track 1 — Training-time: hybrid L1 + pairwise ranking

### Loss

```
L_total = L1(y, ŷ) + λ · mean_{(i,j): y_i > y_j} max(0, margin − (ŷ_i − ŷ_j))
```

- L1 term anchors predictions to correct magnitudes; ranking term counters mean-collapse via ordering pressure (margin forces value spread).
- Hinge-style pairwise margin loss (RankNet family, Burges 2005).
- Hyperparameters: `lambda in [0.1, 1.0]`, `margin ~ 0.1` in normalized-PAMPA units.
- Implementation: in-batch pair sampling, ~20 lines. Drop into `src/networks/cycloformer_training.py` alongside existing L1 path.

### Decomposition of responsibilities

| Piece                                    | Job                                                                |
| ---------------------------------------- | ------------------------------------------------------------------ |
| Ranking loss                             | Counter mean-collapse via ordering pressure + margin-driven spread |
| L1 loss                                  | Anchor predictions to correct magnitudes                           |
| Quartile-stratified sampling (see below) | Give the ranking loss informative cross-quartile pairs             |

Each piece has exactly one job. The sampling strategy is *not* reshaping the L1 training distribution — the ranking term already does the anti-mean-collapse work. This separation keeps the paper story clean: we don't have to argue about rebalancing, calibration mismatch, or effective distribution — only about gradient quality for the ranking term.

### Batch composition: quartile-stratified sampling

The pairwise ranking term needs pairs with meaningful value separation to produce gradients. Under natural random sampling with PAMPA's concentrated distribution (60% of peptides sit in two adjacent 0.5-wide bins), most in-batch pairs have `y_i ~ y_j` -> near-zero ranking gradient. Fix this by ensuring every batch covers the full PAMPA range.

**Scheme**: compute training-set quartile edges once at training start; draw `bs/4` samples from each quartile per batch.

Quartile edges computed from the training-set PAMPA counts (see `data/pampa_bin_counts_bw0p5.pt`, ~4128 train peptides):

| Quartile        | PAMPA range    | Count |
| --------------- | -------------- | ----: |
| Q1 (bottom 25%) | <= -6.28        | ~1032 |
| Q2              | (-6.28, -5.74] | ~1032 |
| Q3              | (-5.74, -5.32] | ~1032 |
| Q4 (top 25%)    | > -5.32        | ~1032 |

At bs=8 with 2 per quartile, 516 batches/epoch:

- Each peptide seen ~1x per epoch. Same per-peptide frequency as natural random sampling — no memorization, no effective-distribution shift.
- C(8,2) = 28 in-batch pairs; **24 of them are cross-quartile** (86%), producing informative ranking gradients. Compare to random bs=8, where most pairs cluster near the distribution peak and contribute near-zero gradient.

### Why NOT value-binned stratification

The full PAMPA distribution (bandwidth 0.5, raw PAMPA) from `pampa_bin_counts_bw0p5.pt`:

| Bin            |    Count |
| -------------- | -------: |
| [-8, -7.5)     |      336 |
| [-7.5, -7)     |      140 |
| [-7, -6.5)     |      405 |
| [-6.5, -6)     |      897 |
| **[-6, -5.5)** | **1546** |
| **[-5.5, -5)** | **1532** |
| [-5, -4.5)     |      287 |
| **[-4.5, -4]** |   **17** |

Largest/smallest = 1546/17 = 91x. "1 sample per bin x 8 bins" at bs=8 would force the 17-peptide bin to be drawn ~30x per peptide per epoch — straight into memorization. The permeable tail that matters most for deployment would be the first thing the model overfits.

Quartile stratification avoids this entirely (min bucket = 1032 peptides, no memorization risk).

### Practical notes

- **Margin sensitivity**. Too small -> trivially satisfied. Too large -> dominates calibration. Sweep.
- **Clamped samples**. Pairs where both `y_i` and `y_j` sit at the same clamp value contribute no ranking signal; exclude from the ranking-loss sum. Clamp-vs-interior pairs are still valid.
- **Loss stability at early epochs**. The ranking term can dominate before L1 calibrates magnitudes; consider lambda-warmup (linear ramp over first 10–20 epochs).
- **Fallback if tail-MAE stays bad**. Quartile sampling doesn't upweight tails. If tail MAE stays poor after Track 1 lands, stack tempered inverse-frequency weighting (`w_i ∝ count(bin(y_i))^(-alpha)`, alpha ~ 0.5) on the L1 term only — keep the ranking-loss sampling untouched. This is the orthogonal lever for magnitude compression in the extreme tail.

### Literature placement

No existing cyclic-peptide-permeability paper trains with a ranking objective:

- **CycPeptMP** (*Briefings in Bioinformatics* 2024): MSE + auxiliary MSEs at atom/monomer/peptide levels.
- **CPMP** (*Frontiers in Bioinformatics* 2025, MAT-based): plain MSE.
- **MultiCycPermea** (*BMC Biology* 2025): triplet loss — but for cross-modal image/sequence *alignment*, not property ranking.
- **CyclePermea** (IEEE 2024): multi-loss fusion with auxiliary losses, no ranking term.

Pairwise ranking losses are established in broader molecular ML:

- Pairwise Neural Networks for Ranking Molecular Structures Based on Properties. *ACS Omega* 2017 (Siamese + pairwise classification).
- Pairwise Difference Regression (PADRE). *JCIM* 2021 (meta-algorithm predicting pairwise differences).
- "Ranking over Regression for Bayesian Optimization and Molecule Selection." arXiv:2410.09290, 2024. Uses the **pure** pairwise margin loss above (no L1), applied to LogP, QED, ChEMBL Kᵢ/EC₅₀. Argues ranking > regression on rough landscapes with activity cliffs.

### Paper-framing

> Prior cyclic peptide permeability models (CycPeptMP, CPMP, MultiCycPermea, CyclePermea) optimize MSE-based objectives. Pairwise ranking losses have been applied to general molecular property prediction but not, to our knowledge, to membrane permeability specifically. A **hybrid** L1 + ranking formulation (versus the pure-ranking formulation of arXiv:2410.09290) preserves absolute-value calibration while directly supervising the ranking decision the downstream user actually makes.

### Fallback / stacking options

If quartile sampling + hybrid loss still leaves tail-MAE (PAMPA <= -7.5 or PAMPA >= -4.5) too high — i.e. ordering is correct but magnitudes on the extreme tail are compressed — these are orthogonal levers on the **L1 term only**, keeping the ranking-loss sampling untouched:

- **Tempered inverse-frequency weighting** on L1. Per-sample weight `w_i ∝ count(bin(y_i))^(-alpha)` with `alpha in [0.3, 0.7]`. Softer than LDS, one knob. `alpha = 0` -> plain L1, `alpha = 1` -> full uniform-over-bins (don't). Reference: LDS/FDS, Yang et al. *ICML* 2021.
- **Focal L1**: `|y - y_hat|^(1+gamma)`, `gamma in [0.3, 0.7]`. One-liner, no density estimator. Implicit tail emphasis via large-error upweighting. Keep as a sanity ablation.

Risk for both: amplifies label noise at the clamps. The WuXi comparison flagged 5556 / 1820 / 5557 as likely-wrong PAMPA = -8 readings — filter before reweighting.

---

## 4. Track 2 — Inference-time: RankRefine

**RankRefine** (Wijaya, Sun, Guo, Seidel, Matusik, Babaei. *NeurIPS 2025*. arXiv:2508.16495). Post-hoc inference-time method — no retraining, no loss change.

### Algorithm

For each test molecule `x₀`:

1. Regressor returns `y_hat_reg, sigma^2_reg`.
2. Pick `k ~ 20` reference molecules from training set. A ranker (LLM, expert, or another trained model) compares `x₀` against each reference, producing binary "higher / lower" verdicts.
3. Fit Bradley-Terry over the k comparisons -> `y_hat_rank, sigma^2_rank` (Bradley-Terry log-likelihood curvature gives the variance).
4. Fuse via inverse-variance weighting (minimum-variance unbiased):
   ```
   ŷ* = σ²_post · (ŷ_reg / σ²_reg + ŷ_rank / σ²_rank)
   σ²_post = 1 / (1/σ²_reg + 1/σ²_rank)
   ```

### Why it's relevant here

- Paper's molecular benchmark includes **Caco-2** (cell permeability) among 9 datasets — directly adjacent to our task.
- Reported **~10% MAE reduction** with only k=20 LLM-based comparisons (ChatGPT-4o on SMILES, no finetuning). Works even at ranker accuracy ~ 0.55.
- Natural fit for our 2D/4D story: **use DMPNN as the ranker, CycloFormer (4D) as the regressor**. Mathematically cleaner than the earlier late-fusion experiment (0.6% MAE gain) because it weights by uncertainty, not a fitted linear combination.

### Concrete pipeline we could run

```
Train: CycloFormer (4D) with hybrid L1 + pairwise ranking → CF_4D
       DMPNN (2D) with plain L1                            → DMPNN_2D

Inference on peptide x₀:
  ŷ_reg ← CF_4D(x₀) with ensemble / MC-dropout uncertainty
  for i in 20 references sampled from training set:
      ranking_i ← DMPNN_2D(x₀) vs DMPNN_2D(reference_i)
  ŷ_rank ← Bradley-Terry fit over the 20 comparisons
  ŷ_final ← inverse-variance fuse(ŷ_reg, ŷ_rank)
```

### Caveats for our setup

1. **Low-data regime in paper.** Paper experiments use 50 training samples. We have 5,160 — base regressor already more confident, so the external ranking signal has less room to add. Expect gains smaller than 10%.
2. **Base regressor in paper was Random Forest** (uncertainty for free). Our GNNs don't emit calibrated uncertainty. Need to add one of: deep ensemble, MC-dropout, heteroscedastic output head, or conformal prediction. ~1–2 weeks of engineering.
3. **Gaussian-error assumption** is probably violated by PAMPA's clamped tails and bimodal-ish distribution.
4. **NeurIPS 2025** paper — no independent replications yet. Treat as promising direction, not established technique.
5. **Ranker quality**. Paper used LLM on SMILES — plausible for properties the LLM has seen in training corpora (LogP, Caco-2). For cyclic peptide PAMPA, an LLM ranker is probably weak; our own DMPNN (AUC ~0.74 on ordering) is a better candidate ranker.

### Code

Reference implementation: `github.com/ktirta/regref`.

---

## 5. Recommended order of attack

1. **Track 1 alone first.** Hybrid L1 + pairwise ranking loss + quartile-stratified batches. ~20 lines in `cycloformer_training.py` + a sampler in `mol_loader.py`. Cheapest change, aligns with the scientific claim. Evaluate on the 4-metric panel to see whether Spearman rho / Precision@K improves even if global MAE stays tied.
2. If tail-MAE is still bad (ordering good, magnitude compressed), **stack tempered inverse-frequency weighting on the L1 term** on top. Keep ranking-loss sampling untouched — the two levers are orthogonal.
3. Only pursue **Track 2 (RankRefine)** after Track 1 has landed. Pay the calibrated-uncertainty engineering cost only if Track 1 gains justify it.
4. Consider a **scaffold split** or **size-stratified split** for OOD evaluation — the random splits don't honestly test deployment generalization.

---

## 6. Open questions

- Does the hybrid loss close the 2D/4D gap on *ranking* metrics (Spearman rho, Precision@K), even if MAE stays tied? This is the cheapest way to revive the "dynamics info helps" story.
- If Track 1 helps, does it help more on the **impermeable tail** (PAMPA <= -7.5) specifically, where dynamics features already show signal (aux-classical RF AUC 0.76)?
- Is an LLM-based ranker useful for cyclic peptide PAMPA, or does it lack domain knowledge? Worth a zero-training probe before building the RankRefine pipeline.

---

## 7. References

- Burges et al. (2005). Learning to Rank using Gradient Descent. *ICML*. (RankNet — origin of the pairwise margin formulation.)
- Pairwise Neural Networks for Ranking Molecular Structures Based on Properties. *ACS Omega* 2017. `doi:10.1021/acsomega.6c00717`
- Pairwise Difference Regression (PADRE). *JCIM* 2021. `doi:10.1021/acs.jcim.1c00670`
- Yang et al. (2021). Delving into Deep Imbalanced Regression (LDS + FDS). *ICML*.
- Ranking over Regression for Bayesian Optimization and Molecule Selection. arXiv:2410.09290, 2024.
- Wijaya, Sun, Guo, Seidel, Matusik, Babaei (2025). Post Hoc Regression Refinement via Pairwise Rankings (RankRefine). *NeurIPS 2025*. arXiv:2508.16495. Code: `github.com/ktirta/regref`.
- CycPeptMP. *Briefings in Bioinformatics* 2024.
- CPMP (Molecular Attention Transformer for cyclic peptide permeability). *Frontiers in Bioinformatics* 2025.
- MultiCycPermea. *BMC Biology* 2025.
- CyclePermea: Membrane Permeability Prediction of Cyclic Peptides with a Multi-Loss Fusion Network. IEEE 2024.
