# DMPNN-MAE baseline: MMP category report

Per-category accuracy of the MAE-loss DMPNN (chemprop 2.x) on the curated 7-category MMP set, evaluated on fold-averaged test predictions across all 10 stratified splits.

- Predictions: [`experiments/dmpnn/dmpnn_chemprop_splits_predictions.csv`](../../experiments/dmpnn/dmpnn_chemprop_splits_predictions.csv) — 5,160 raw rows -> 3,348 unique peptides after fold-averaging (1.54 folds/peptide).
- Pair files: `<source>_pairs.pkl` from CycPeptMPDB-4D (see [`docs/design/data-analysis/matched-molecular-pair-data-summary.md`](../design/data-analysis/matched-molecular-pair-data-summary.md)).
- Output table: [`regression-diagnostics-dmpnn-baseline/dmpnn-baseline_mmp_categories.csv`](regression-diagnostics-dmpnn-baseline/dmpnn-baseline_mmp_categories.csv).
- Script: [`scripts/model_performance_analysis/mmp_category_report_from_csv.py`](../../scripts/model_performance_analysis/mmp_category_report_from_csv.py).

## Metric definitions

For each pair `(i, j)` with both peptides in the eval set:

    delta_pred = pred(i) - pred(j)         (raw PAMPA, inverse-transformed from MolLoader scale)
    delta_true = pampa_diff (i.e. pampa_i - pampa_j, clipped to [-8, -4]; from the pair file)

- `n_pairs` — curated pairs with both endpoints predicted.
- `n_ties` — pairs with `|delta_pred| <= 0.43` raw PAMPA. The 0.43 threshold is the 90 % two-sided coverage band of a single pair-difference under measurement noise (`SE_diff = 0.26`); see [`noise-floor-derivation.md`](../design/noise-floor-derivation.md).
- `pair_mse` — `mean( (delta_pred - delta_true)^2 )` over all pairs (ties included), raw PAMPA.
- `sign_agreement` — `mean( sign(delta_pred) == sign(delta_true) )` over **non-tied** pairs only. NaN means every pair was a tie.
- `bce` — `-mean[ z * log(P_improve) + (1-z) * log(1 - P_improve) ]` where `P_improve = Phi(delta_pred / 0.26)` and `z = 1 if delta_true > 0 else 0`.

## Summary (ALL-source rollup)

| `n_changes` | category                                      | `n_pairs` | `n_ties` | `pair_mse` | `sign_agreement` | `bce`  |
| ----------: | --------------------------------------------- | --------: | -------: | ---------: | ---------------: | -----: |
|           1 | D/L flip                                      |     3,055 |    3,052 |      1.329 |            0.333 |  0.750 |
|           1 | methylation                                   |     1,790 |    1,127 |      1.552 |            0.836 |  0.705 |
|           1 | residue substitution                          |     3,210 |    1,676 |      0.854 |        **0.966** |  0.388 |
|           2 | D/L flip + methylation                        |     1,734 |    1,109 |      1.442 |            0.853 |  0.674 |
|           2 | D/L flip + residue substitution               |       852 |      624 |      1.445 |            0.882 |  0.627 |
|           2 | methylation + residue substitution            |       741 |      624 |      1.637 |            0.880 |  0.536 |
|           3 | D/L flip + methylation + residue substitution |       753 |      639 |      1.432 |            0.868 |  0.615 |

`sign_agreement` for D/L-flip-only is computed on just **3 non-tied pairs out of 3,055** — effectively undefined.

## Headline findings

**The model is blind to pure D/L flips.** For 1-change D/L-flip pairs, `n_ties / n_pairs = 3,052 / 3,055 = 99.9 %`. The DMPNN predicts the same value for D and L stereo-pairs to within the noise floor. This is the textbook anti-MMP failure mode: the regression head collapses near-identical input graphs to near-identical predictions, losing the per-position effect that chemists care most about. (See [`docs/experiments/dl-flip-effect.md`](dl-flip-effect.md) for the ground-truth D/L effect distribution: bucket sizes are 24% positive / 50% hard / 26% negative at `tau = 0.3`, so the model's "always tie" answer is wrong about half the time even before considering magnitude.)

**Pure residue substitution is the easy case.** 0.97 sign agreement on 1,534 decisive predictions, MSE 0.85 raw PAMPA. When the residue identity changes, the molecular graph changes meaningfully and the model picks up the direction reliably.

**Methylation-only is in between.** 0.84 sign agreement on 663 decisive predictions; 63 % of pairs are still ties. Methylation changes the graph more than a stereo flip but less than a residue swap, and the model's decisiveness tracks that ordering.

**Mixed-aspect pairs all behave like residue-substitution pairs.** Whenever a pair includes a residue change (n_changes = 2 or 3), `sign_agreement` lands at 0.85-0.88 on the decisive subset. The residue component dominates the `delta_pred` signal regardless of whether D/L or methyl also flipped at the same position.

**`pair_mse` is dominated by Townsend.** Townsend supplies 63 % of the MMP pair budget and contributes the largest per-pair MSE in most categories (1.5-2.1 raw PAMPA). Furukawa and Kelly contribute the better-behaved per-pair errors. See the per-source rows in the CSV.

## Implication for ranking-aware loss

This report is direct evidence for the motivation in [`docs/design/ranking-aware-loss.md`](../design/ranking-aware-loss.md) and [`docs/design/matched-molecular-pair-design.md`](../design/matched-molecular-pair-design.md). The MAE-loss DMPNN already does well on residue substitution; the addressable gap is D/L flip and (to a lesser extent) methylation. A pair-aware training signal that explicitly supervises `delta_pred` on Hamming-1 pairs is the natural next step — that is what the MMP loss is designed to do.

## Reproduce

    python scripts/model_performance_analysis/mmp_category_report_from_csv.py

Constants under `if __name__ == "__main__":` — predictions CSV, pair directory, output CSV path, and the 0.43 decisive threshold.
