# Why Figure 3 averages the five backbones within a split

**Question.** Figure 3's significance stars come from a paired Wilcoxon signed-rank test on
10 values — the five backbones averaged within each split. Why not test all 50 backbone ×
split cells instead, which would be a much larger sample?

**Answer.** The 50 cells are not 50 independent observations. They cluster, and which way
they cluster changes with library size. Averaging over backbones removes one clustering
dimension by construction and leaves the 10 splits, which are genuinely independent random
partitions.

All numbers below are `R2_test`, in `log P_app` units, measured 2026-10-05. Reproduction
script at the end.

---

## 1. What pooling does to the verdict

`n = 10` is the backbone-averaged test Figure 3 uses. `n = 50` treats every backbone × split
cell as an independent observation.

| source | N | p at n=10 | p at n=50 | ICC | effective n |
|---|---|---|---|---|---|
| Taechalert. | 50 | 0.193 | **0.0078** | 0.36 | 20.4 |
| Naylor | 54 | 0.0039 | 0.0013 | 0.25 | 25.2 |
| Wang | 62 | 1.000 | 0.759 | 0.39 | 19.5 |
| Faris | 234 | 0.0039 | 0.000016 | 0.20 | 28.1 |
| Furukawa | 670 | 0.037 | 0.0094 | 0.22 | 26.8 |
| Kelly | 1.4k | 0.027 | 0.026 | 0.09 | 36.3 |
| Townsend | 3.0k | 0.0020 | <10⁻⁶ | 0.12 | 33.7 |

The effective sample size, `50 / (1 + (k-1)·ICC)`, is **20 to 36 — never 50**.

Taechalert. is the case that matters: not significant at the split level, p = 0.0078 pooled.
Its gain is +0.044 with a standard error of 0.024 over splits, on 174 test pairs per split.
Nothing about adding backbones makes that evidence stronger; pooling just counts five
correlated numbers as five independent ones.

## 2. Where the dependence comes from

A split fixes which peptides are in test. Every backbone then predicts the same test
peptides, so a split that is hard is hard for all five. Naylor, single-mode MAE per split:

```
split  Chemprop  GIN-VN  AttentiveFP  GraphGPS    PNA
  2       0.420   0.298        0.338     0.361  0.330   <- hard for everyone
  5       0.192   0.147        0.250     0.239  0.219   <- easy for everyone
```

**But pairing already cancels most of this**, because a hard split hurts single and pair mode
alike and the difference subtracts it out:

| source | r of raw MAE | r of the single−pair difference |
|---|---|---|
| Taechalert. | +0.22 | +0.28 |
| Naylor | +0.27 | +0.15 |
| Wang | +0.33 | +0.32 |
| Faris | +0.58 | **+0.04** |
| Furukawa | +0.05 | +0.05 |
| Kelly | +0.41 | **−0.10** |
| Townsend | +0.65 | **+0.12** |

So on Faris, Kelly and Townsend the split clustering is nearly gone from the quantity the
test actually uses. **On those sources, clustering alone would not be a strong objection to
pooling.** The residual dependence sits on Taechalert., Wang and Naylor — the three smallest
libraries, and the three where pooling changes the answer.

## 3. Split effect versus backbone effect

Two-way decomposition of the 50 cells, share of total sum of squares.

Raw single-mode MAE:

| source | split | backbone | residual |
|---|---|---|---|
| Taechalert. | 31% | 18% | 51% |
| Naylor | 35% | 12% | 53% |
| Wang | 45% | 4% | 51% |
| Faris | 35% | 44% | 21% |
| Furukawa | 14% | 47% | 39% |
| Kelly | 23% | 57% | 19% |
| Townsend | 49% | 32% | 20% |

Single − pair difference, which is what the test uses:

| source | N | split | backbone | residual |
|---|---|---|---|---|
| Taechalert. | 50 | **39%** | 4% | 58% |
| Naylor | 54 | **27%** | 4% | 69% |
| Wang | 62 | **42%** | 10% | 48% |
| Faris | 234 | **21%** | 2% | 76% |
| Furukawa | 670 | 24% | 21% | 55% |
| Kelly | 1.4k | 10% | **32%** | 58% |
| Townsend | 3.0k | 13% | **54%** | 33% |

On the four smallest sources the split effect is 4 to 10 times the backbone effect. On Kelly
and Townsend it reverses — backbone dominates, which is the AttentiveFP observation already
in the Discussion.

**This does not rescue pooling; it changes why it fails.** Small sources cluster by split.
Large sources cluster by backbone — the 10 cells from AttentiveFP share an AttentiveFP
offset. The cells are non-independent at both ends of the size range, for opposite reasons.

Averaging over backbones is robust to which one dominates: after averaging there is no
backbone dimension left to correlate, and the remaining unit is the split.

## 4. Two further reasons, independent of the statistics

- **Table 2 already tests each backbone separately at n = 10.** If Figure 3 used n = 50 on
  the same data, its stars and the table's bold would disagree with no way to reconcile them.
- **Backbones are a robustness dimension, not a sample.** Five architectures are there to
  show the comparison holds regardless of encoder, and the paper does not rank them. Pooling
  treats them as draws from a population of architectures; they are five that we picked.

## 5. How to claim "Pair mode is better across 5 backbones and 10 splits"

If the intended claim is: *"Pair mode is better than single mode, across 5 backbones and 10 splits"*, how can this be stated and defended without running into pseudoreplication objections?

### Why 5 backbones matter if n is still 10 (Multi-rater consensus)
Five distinct architectures (D-MPNN, GIN-VN, AttentiveFP, GraphGPS, PNA) are not repeated technical runs with the same tool; they have distinct mathematical formulations and inductive biases.
- The accurate analogy is **10 patients (splits) evaluated by 5 specialist doctors (backbones)**.
- If all 5 doctors independently arrive at the same diagnosis, that is strong multi-evaluator consensus.
- However, because all 5 doctors evaluate the **exact same 10 patients**, the clinical sample size generalizing to the broader population is still $N = 10$, not $N = 50$.

### The effect size already uses all 50 points
Mathematically, the mean advantage across all 50 cells is identical to the mean of the 10 split averages:
$$\frac{1}{50}\sum_{s=1}^{10}\sum_{b=1}^5 \Delta_{s,b} \equiv \frac{1}{10}\sum_{s=1}^{10} \left( \frac{1}{5}\sum_{b=1}^5 \Delta_{s,b} \right)$$
The reported magnitude of improvement already weights all 50 runs equally. The only distinction is how uncertainty and $p$-values are computed.

### Recommended 3-tier presentation for manuscripts
1. **Empirical win rate across all 50 cells (Descriptive):** State the fraction of the 50 runs where pair mode beat single mode (e.g., $K/50$ cases). This directly shows the consistency across the entire benchmark matrix.
2. **Split generalization ($n = 10$, Wilcoxon):** Prove that the architecture-averaged advantage is statistically significant across the 10 chemical partitions ($p < 0.01$). This tests generalization to unseen molecules.
3. **Architecture invariance (Table 2):** Point to Table 2, showing that individual backbones independently achieve significant gains across the splits.

### Legitimate test on all 50 cells: Linear Mixed-Effects Model (LMM)
If a reviewer demands a single formal hypothesis test calculated over all 50 observations rather than split averages, the accepted approach is a linear mixed-effects model rather than a pooled Wilcoxon test:
$$\Delta\text{MAE}_{s,b} = \beta_0 + \alpha_b \ (\text{Backbone}_b) + u_s \ (\text{Split}_s) + \epsilon_{s,b}, \quad u_s \sim \mathcal{N}(0, \sigma^2_{\text{split}})$$
- $\beta_0$ tests the overall pair-mode effect across all 50 observations.
- $u_s$ accounts for the shared split variance without artificially inflating degrees of freedom.

### Template manuscript phrasing
> *"Across 5 diverse GNN backbones and 10 independent splits (50 evaluations total), pair mode consistently outperformed single mode, reducing test error in [K]/50 runs (Figure 3; p = [p_val], paired Wilcoxon test on split averages). This benefit held across all five backbone architectures independently (Table 2), demonstrating that the performance gain from pairwise MMP formulation is architecture-invariant."*

---

## What would change this conclusion

Stated plainly, because the case above is not airtight:

1. **The decisive test has not been run.** Sign-flipping whole splits under the null and
   measuring how often the n = 50 test rejects at p < 0.05 would give the pooled test's
   actual false-positive rate. If it came back at or below 5%, section 1 is wrong. Everything
   above is indirect evidence (correlation, ICC, variance shares), not a measured error rate.
2. **n = 10 is conservative.** The effective n is 20–36, so the current test costs real power.
   In the R3 Small sources row, GIN-VN and GraphGPS sit at p = 0.0645 — plausibly real effects
   this test cannot resolve. A mixed model with split as a random effect and backbone as fixed
   would recover that power legitimately. One has not been fitted.
3. **Measured on `R2_test` only.** R3 has fewer test pairs and Wang is missing from 5 of 10
   splits; the decomposition there may not look the same.
4. **The ICC is a one-way estimate** from between- and within-split variance, not from a
   fitted variance-components model, and it is computed on 10 splits, so it is itself noisy.
5. **For Faris, Kelly and Townsend the difference correlations are ≈ 0.** On those sources the
   clustering argument is weak and the objection rests on section 3's backbone effect instead.

## Reproduction

```python
import sys; sys.path.insert(0, "scripts/figures")
import matplotlib; matplotlib.use("Agg")
import plot_fig3_cos1000 as pf
import numpy as np, scipy.stats as st

df = pf.load_data("R2_test")
bb = [b for b, *_ in pf._BACKBONE_INFO]

def cells(sub, col):
    return np.array([[sub[(sub.backbone == b) & (sub.split == s)][col].mean() * 2
                      for b in bb] for s in sorted(sub.split.unique())])

for src, lbl, *_ in pf._SOURCES:
    sub = df[df.source == src]
    M = cells(sub, "mae_single") - cells(sub, "mae_pair")
    M = M[~np.isnan(M).any(axis=1)]
    between, within = M.mean(axis=1).var(ddof=1), M.var(ddof=1, axis=1).mean()
    icc = between / (between + within)
    print(f"{lbl:<14} n=10 p {st.wilcoxon(M.mean(axis=1))[1]:.4f}   "
          f"n=50 p {st.wilcoxon(M.ravel())[1]:.6f}   "
          f"ICC {icc:.2f}   eff n {M.size / (1 + (M.shape[1] - 1) * icc):.1f}")
```

The averaging itself is `source_stats()` in `scripts/figures/plot_fig3_cos1000.py`:
`by_split = sub.groupby("split")[["mae_single", "mae_pair"]].mean() * 2.0`, then
`stats.wilcoxon(by_split["mae_single"] - by_split["mae_pair"])`.

To compute the win rate across all 50 cells and fit the mixed-effects model (LMM):
```python
import statsmodels.formula.api as smf

for src, lbl, *_ in pf._SOURCES:
    sub = df[df.source == src].copy()
    sub["delta_mae"] = (sub["mae_single"] - sub["mae_pair"]) * 2.0
    valid = sub.dropna(subset=["delta_mae"])
    win_rate = (valid["delta_mae"] > 0).mean() * 100
    
    # Linear Mixed-Effects Model with random intercept for split
    lmm = smf.mixedlm("delta_mae ~ C(backbone)", valid, groups=valid["split"]).fit()
    print(f"{lbl:<14} Win rate: {win_rate:5.1f}% | LMM Intercept p: {lmm.pvalues['Intercept']:.4e}")
```

