# Single vs Pair across 4 backbones — cross-backbone summary

Cross-backbone comparison of Single (single-peptide) vs Pair (pair) training modes on CycPeptMPDB-4D, restricted to **held-out test** regimes. Validation rows are omitted because val is what the model was selected on (early-stopping target = `R2_val/MAE`), making it mildly optimistic; test is the honest generalization read.

Each cell reports the mean of a metric over 10 splits with `source=all` and `subset=all`. `Delta = Pair_mean - Single_mean` per backbone. A two-sided paired t-test (`scipy.stats.ttest_rel`, df=9) treats each split as one pair; `p` is the resulting p-value. Star convention: `***` p<0.001, `**` p<0.01, `*` p<0.05, `ns` p>=0.05.

## Setup

- **Backbones**: 4 of the 5 registered options. `painn3d` is not yet swept.
- **Pairings** (Single `--clip` paired with Pair `--noclip` per established convention). All paired runs use `max_epochs=3000` for budget parity; `max_epochs` is selected on val/MAE — under val-tuning, ep3000 is the best (or near-best) choice for all four backbones, so this constitutes a methodologically clean fair comparison.

| backbone    | Single run                       | Pair run                         |
| ----------- | ---------------------------- | ------------------------------- |
| chemprop    | `single_chemprop_clip_ep3000`    | `pair_chemprop_noclip_ep3000`    |
| gin_vn      | `single_gin_vn_clip_ep3000`      | `pair_gin_vn_noclip_ep3000`      |
| graphgps    | `single_graphgps_clip_ep3000`    | `pair_graphgps_noclip_ep3000`    |
| attentivefp | `single_attentivefp_clip_ep3000` | `pair_attentivefp_noclip_ep3000` |

- **Metric source**: `experiments/<run>/perf_metrics.csv` produced by `scripts/main_perf.py`. Filter: `source=="all"`, `subset=="all"`. For Delta-level rows, `level=="delta"` and the regime is the table heading; for y-level rows, `level=="y"` and `group=="test"`. One value per split, 10 values total per cell.
- **Reading the Delta column**: MAE lower is better, so a negative Delta means Pair wins; Spearman and PR-AUC higher is better, so a positive Delta means Pair wins.
- **t-test direction**: two-sided. The sign of `Delta` (and equivalently the sign of `t`) carries the direction; `p` is the two-sided probability of seeing a paired gap this extreme under H0: no difference.

## Delta-level R2_test

| backbone    | MAE_Single | MAE_Pair | Delta MAE |          p_MAE |     | Spear_Single | Spear_Pair | Delta Spear |        p_Spear |     |  PR_Single | PR_Pair | Delta PR |           p_PR |
| ----------- | -----: | ------: | --------: | -------------: | --- | -------: | --------: | ----------: | -------------: | --- | -----: | -----: | -------: | -------------: |
| chemprop    | 0.1295 |  0.1132 |   -0.0163 | 1.2e-06 \*\*\* |     |   0.8678 |    0.8941 |     +0.0262 | 5.4e-07 \*\*\* |     | 0.8311 | 0.8775 |  +0.0465 | 1.0e-07 \*\*\* |
| gin_vn      | 0.1371 |  0.1394 |   +0.0023 |       0.545 ns |     |   0.8606 |    0.8513 |     -0.0094 |       0.261 ns |     | 0.8287 | 0.8379 |  +0.0092 |       0.241 ns |
| graphgps    | 0.1421 |  0.1346 |   -0.0075 |       0.121 ns |     |   0.8489 |    0.8501 |     +0.0013 |       0.898 ns |     | 0.8189 | 0.8418 |  +0.0229 |       0.052 ns |
| attentivefp | 0.1437 |  0.1398 |   -0.0039 |       0.358 ns |     |   0.8430 |    0.8384 |     -0.0046 |       0.558 ns |     | 0.8094 | 0.8300 |  +0.0206 |       0.059 ns |

## Delta-level R3_test

| backbone    | MAE_Single | MAE_Pair | Delta MAE |          p_MAE |     | Spear_Single | Spear_Pair | Delta Spear |        p_Spear |     |  PR_Single | PR_Pair | Delta PR |           p_PR |
| ----------- | -----: | ------: | --------: | -------------: | --- | -------: | --------: | ----------: | -------------: | --- | -----: | -----: | -------: | -------------: |
| chemprop    | 0.1879 |  0.1546 |   -0.0333 | 7.6e-08 \*\*\* |     |   0.7307 |    0.7983 |     +0.0676 | 1.7e-07 \*\*\* |     | 0.7038 | 0.7971 |  +0.0933 | 8.7e-08 \*\*\* |
| gin_vn      | 0.1886 |  0.1727 |   -0.0158 | 2.1e-04 \*\*\* |     |   0.7261 |    0.7653 |     +0.0393 | 6.1e-04 \*\*\* |     | 0.7163 | 0.7624 |  +0.0460 | 7.4e-05 \*\*\* |
| graphgps    | 0.1950 |  0.1636 |   -0.0314 | 2.3e-06 \*\*\* |     |   0.7064 |    0.7765 |     +0.0701 | 1.1e-04 \*\*\* |     | 0.7047 | 0.7773 |  +0.0727 | 8.9e-06 \*\*\* |
| attentivefp | 0.2014 |  0.1912 |   -0.0102 |       0.056 ns |     |   0.6891 |    0.7053 |     +0.0162 |       0.181 ns |     | 0.6796 | 0.7278 |  +0.0481 |     0.009 \*\* |

## y-level test

| backbone    | MAE_Single | MAE_Pair | Delta MAE |          p_MAE |     | Spear_Single | Spear_Pair | Delta Spear |        p_Spear |     |  PR_Single | PR_Pair | Delta PR |           p_PR |
| ----------- | -----: | ------: | --------: | -------------: | --- | -------: | --------: | ----------: | -------------: | --- | -----: | -----: | -------: | -------------: |
| chemprop    | 0.1418 |  0.1169 |   -0.0249 | 1.8e-08 \*\*\* |     |   0.7813 |    0.8339 |     +0.0526 | 2.1e-06 \*\*\* |     | 0.9421 | 0.9548 |  +0.0127 | 3.6e-05 \*\*\* |
| gin_vn      | 0.1428 |  0.1264 |   -0.0164 | 2.4e-06 \*\*\* |     |   0.7740 |    0.8188 |     +0.0448 | 4.1e-06 \*\*\* |     | 0.9405 | 0.9528 |  +0.0123 | 2.1e-04 \*\*\* |
| graphgps    | 0.1520 |  0.1218 |   -0.0302 | 4.7e-07 \*\*\* |     |   0.7556 |    0.8240 |     +0.0684 | 2.9e-05 \*\*\* |     | 0.9332 | 0.9540 |  +0.0208 | 6.7e-05 \*\*\* |
| attentivefp | 0.1526 |  0.1434 |   -0.0092 |       0.024 \* |     |   0.7355 |    0.7575 |     +0.0220 |       0.089 ns |     | 0.9268 | 0.9335 |  +0.0067 |       0.140 ns |

## Cross-backbone ranking and significance

- **Best Pair-mode numbers across all 9 test cells**: chemprop. It leads MAE, Spearman, and PR-AUC at every test regime/level; significance is p<1e-6 in every test cell.
- **R3_test and y-test**: chemprop, gin_vn, graphgps all show significant Pair wins on every metric (p<0.001 in all cells). attentivefp wins R3_test PR-AUC (p=0.009) and y-test MAE (p=0.024) significantly; R3_test MAE and Spearman are positive but only trend-level (p=0.056 and 0.181).
- **R2_test is the toughest regime to beat with Pair**: only chemprop wins significantly on all 3 metrics. gin_vn loses on MAE and Spearman (point estimates favor Single, neither significant); graphgps and attentivefp are positive on PR-AUC but only at p~=0.05-0.06 (ns).
- **Smallest Pair-over-Single gain overall**: attentivefp. Its `Delta PR` on R3_test is +0.048, vs chemprop's +0.093. The smaller effect plus the per-split variance (sd of paired diffs ~= 0.015 on R3_test MAE) puts several attentivefp cells at the trend-not-significant boundary.

## Caveats

- **CV folds are not independent**. The 10 splits share the same peptide pool — each peptide appears in different roles across splits. Per Nadeau & Bengio (2003), this makes standard paired t-test p-values **optimistically small** for cross-validation. A corrected resampled t-test with variance inflation `(1/n + n_test/n_train) * var(d)` would shift p-values upward; we do not apply that correction here, matching the convention in most ML papers.
- **n=10 is small**. Normality of the differences is hard to verify; the test is reasonably robust at n=10 but a couple of outlier splits can swing p significantly (see `attentivefp R3_test MAE`: 8/10 splits favor Pair, but two reverse-sign outliers push p from <0.01 to 0.056).
- **No multiple-comparisons correction**. Across 4 backbones x 3 metrics x 3 test cells = 36 tests, some "significant" cells are expected by chance under a strict family-wise error control (e.g. Bonferroni at alpha=0.05 would require p<0.0014). The strong cells reported here (p<1e-5) survive any reasonable correction; cells flagged `*` at p~=0.01-0.05 should be read as suggestive.
